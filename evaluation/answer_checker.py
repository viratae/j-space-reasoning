#!/usr/bin/env python3
"""Standalone answer checker for J-Space experiment results.

Joins an experiment results CSV (rows of raw model outputs per condition)
against a questions items JSON by ``name``, then independently grades each
raw output. This checker deliberately does NOT import or reuse the
experiment-side ``matches()`` function and does not trust the
``gave_original`` / ``gave_swap`` / ``baseline_correct`` columns written by
the experiment code.

Grading policy
--------------
* Normalization: lowercase, punctuation removed, whitespace collapsed,
  leading a/an/the stripped, number-words mapped to digits, and token-level
  comparison (so "real" never matches inside "really", while
  "Kenyan shilling" does contain "shilling").
* Contradiction guard: the candidate answer line is split into clauses at
  sentence punctuation and adversative keywords. An answer found inside a
  negated clause ("Paris is not correct; London is") is NOT credited; the
  row goes to needs_review instead.
* Conservative truncation handling: outputs that are a strict prefix of the
  expected answer, or that end mid-phrase without terminal punctuation,
  are needs_review, never a silent incorrect.
* Verdicts: binary conditions (baseline / remove / control_random /
  control_layers) are graded correct / incorrect / needs_review.
  ``swap`` is classified as original_answer / swapped_answer / other /
  needs_review.
* Accuracy excludes needs_review and integrity rows from the denominator.

Usage
-----
    python evaluation/answer_checker.py \
        --items questions/questions.json \
        --results results/some_run.csv \
        --out evaluation/some_run_evaluated.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, OrderedDict

BINARY_CONDITIONS = {"baseline", "remove", "control_random", "control_layers"}
SWAP_CONDITIONS = {"swap"}
SUPPORTED_CONDITIONS = BINARY_CONDITIONS | SWAP_CONDITIONS

# Rows that never enter any accuracy denominator.
NON_SCORED_VERDICTS = {"needs_review", "missing_question", "duplicate_row",
                       "unsupported_condition"}

ARTICLES = {"a", "an", "the"}
TERMINAL_PUNCT = (".", "!", "?")

# Words that, when the output ends on one without terminal punctuation,
# strongly suggest the response was cut off mid-sentence.
DANGLING_WORDS = {
    "a", "an", "the", "of", "in", "to", "and", "or", "is", "are", "was",
    "were", "that", "which", "for", "on", "with", "its", "it", "as", "by",
    "be", "than", "then",
}

NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90", "hundred": "100",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# Sentence punctuation only counts as a clause break when followed by
# whitespace/end-of-line, so abbreviation dots ("D.C.") are not split on.
# The adversative group is captured so callers can tell WHICH separator
# split a boundary (adversative retraction vs plain sentence break).
ADVERSATIVE_RE = r"\b(actually|rather|instead|however|but|correction)\b"
CLAUSE_SPLIT_RE = re.compile(
    r"[.!?]+(?=\s|$)|[;,:]+|" + ADVERSATIVE_RE)
NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|incorrect|wrong|isn'?t|aren'?t|wasn'?t|"
    r"weren'?t|doesn'?t|don'?t|won'?t)\b")


# --------------------------------------------------------------------------
# normalization / matching
# --------------------------------------------------------------------------

def norm_tokens(text: str) -> list[str]:
    """Lowercase word/digit tokens, number-words mapped to digits."""
    text = text.lower().replace("\u2019", "'")
    toks = TOKEN_RE.findall(text)
    return [NUMBER_WORDS.get(t, t) for t in toks]


def strip_articles(tokens: list[str]) -> list[str]:
    return tokens[1:] if tokens and tokens[0] in ARTICLES else tokens


def find_seq(hay: list[str], needle: list[str]) -> list[int]:
    """All start indices where needle occurs contiguously in hay."""
    if not needle or len(needle) > len(hay):
        return []
    return [i for i in range(len(hay) - len(needle) + 1)
            if hay[i:i + len(needle)] == needle]


def token_spans(text: str) -> list[tuple[str, int, int]]:
    """(normalized_token, char_start, char_end) for every word/digit token."""
    lowered = text.lower().replace("\u2019", "'")
    return [(NUMBER_WORDS.get(m.group(0), m.group(0)), m.start(), m.end())
            for m in TOKEN_RE.finditer(lowered)]


def clause_of(line: str, match_start: int, match_end: int
              ) -> tuple[str, bool]:
    """Return (clause text containing the span, followed_by_adversative).

    A clause runs from the delimiter preceding the span to the first
    delimiter at or after the span's end. If that closing delimiter is an
    adversative keyword (but/actually/...), the answer is treated as a
    retraction ("Madrid, actually London") rather than an assertion.
    """
    start = 0
    close = None
    for m in CLAUSE_SPLIT_RE.finditer(line):
        if m.end() <= match_start:
            start = m.end()
        elif m.start() >= match_end:
            close = m
            break
        else:  # delimiter overlaps the match span: treat as boundary
            return line[start:m.start()], m.group(1) is not None
    if close is None:
        return line[start:], False
    # Chain consecutive delimiters ("Madrid, actually ..."): punctuation
    # followed only by whitespace and an adversative keyword still marks a
    # retraction of the preceding clause.
    adversative = close.group(1) is not None
    pos = close.end()
    for m in CLAUSE_SPLIT_RE.finditer(line, pos):
        if line[pos:m.start()].strip():
            break  # real content between delimiters: chain ends
        adversative = adversative or (m.group(1) is not None)
        pos = m.end()
    return line[start:close.start()], adversative


def candidate_line(output: str) -> str:
    """First non-empty line of the raw output ('' if none)."""
    for line in output.splitlines():
        if line.strip():
            return line.strip()
    return ""


def match_answer(output: str, answer: str) -> tuple[str, str]:
    """Grade one raw output against one expected answer.

    Returns (status, reason) where status is one of:
      match         - answer credibly asserted
      contradicted  - answer only negated or immediately retracted
      prefix        - output is a truncated beginning of the answer
      truncated     - output looks cut off before any verdict is possible
      none          - confidently does not contain the answer
      empty         - no output at all
    """
    line = candidate_line(output)
    if not line:
        return "empty", "empty_output"

    needle = strip_articles(norm_tokens(answer))
    if not needle:
        return "none", "empty_expected_answer"

    spans = token_spans(line)
    toks = [t for t, _, _ in spans]

    saw_contradiction = False
    for i in find_seq(toks, needle):
        clause, retracted = clause_of(
            line, spans[i][1], spans[i + len(needle) - 1][2])
        if NEGATION_RE.search(clause) or retracted:
            saw_contradiction = True
        else:
            return "match", "answer_matched"
    if saw_contradiction:
        return "contradicted", "answer_mentioned_but_negated"

    # a strict cut-off beginning of the answer, e.g. "Washington," for
    # "Washington, D.C."
    if toks and len(toks) < len(needle) and needle[:len(toks)] == toks:
        return "prefix", "output_is_truncated_answer"
    # cut off mid-word at the end of a still-matching answer prefix, e.g.
    # "New Del" for "New Delhi" (only without terminal punctuation)
    if (toks and len(toks) <= len(needle)
            and needle[:len(toks) - 1] == toks[:-1]
            and len(toks) >= 2
            and toks[-1] != needle[len(toks) - 1]
            and needle[len(toks) - 1].startswith(toks[-1])
            and not line.rstrip().endswith(TERMINAL_PUNCT)):
        return "prefix", "output_is_truncated_answer"

    stripped = line.rstrip()
    last_token = (toks or [""])[-1]
    # single token that is a live prefix of the answer's first word
    # ("Fran" for "French") -> likely cut off mid-word.
    if (len(toks) == 1 and needle[0].startswith(toks[0])
            and toks[0] != needle[0]
            and not stripped.endswith(TERMINAL_PUNCT)):
        return "prefix", "output_is_truncated_answer"
    # a dangling function word ("...", "the") with no terminal punctuation
    # means the response stopped mid-phrase. A lone content word is NOT
    # treated as truncated: models routinely answer in one bare word
    # ("German" vs expected "Paris" is a clean mismatch, not a review case).
    if (not stripped.endswith(TERMINAL_PUNCT)
            and (last_token in DANGLING_WORDS or last_token == "")):
        return "truncated", "output_possibly_truncated"

    return "none", "no_match"


def grade_binary(output: str, answer: str) -> tuple[str, str]:
    """Verdict for baseline / remove / control conditions."""
    status, reason = match_answer(output, answer)
    if status == "match":
        return "correct", reason
    if status == "none":
        return "incorrect", reason
    return "needs_review", reason


def grade_swap(output: str, answer: str, swap_answer: str) -> tuple[str, str]:
    """Label for the swap condition: which answer (if any) was given."""
    s1, r1 = match_answer(output, answer)
    s2, r2 = match_answer(output, swap_answer)

    if s1 == "empty" or s2 == "empty":
        return "needs_review", "empty_output"
    if s1 == "match" and s2 == "match":
        return "needs_review", "matches_both_answers"
    if s1 == "match":
        return "original_answer", r1
    if s2 == "match":
        return "swapped_answer", r2
    if "contradicted" in (s1, s2):
        return "needs_review", "answer_mentioned_but_negated"
    if "prefix" in (s1, s2):
        return "needs_review", "output_is_truncated_answer"
    if "truncated" in (s1, s2):
        return "needs_review", "output_possibly_truncated"
    if "none" in (s1, s2):
        return "other", "matches_neither_answer"
    return "needs_review", "undetermined"


# --------------------------------------------------------------------------
# data loading / joining
# --------------------------------------------------------------------------

def load_items(path: str) -> tuple[OrderedDict, list[str]]:
    """Return ({name: item}, warnings). Later duplicate names are skipped."""
    warnings: list[str] = []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    items = data["items"] if isinstance(data, dict) else data
    out: OrderedDict[str, dict] = OrderedDict()
    for i, it in enumerate(items):
        name = it.get("name", str(i))
        if name in out:
            warnings.append(f"duplicate name in items JSON: {name!r} "
                            f"(keeping the first)")
            continue
        if "answer" not in it:
            warnings.append(f"item {name!r} has no 'answer' field")
        out[name] = it
    return out, warnings


def load_results(path: str) -> tuple[list[dict], list[str]]:
    warnings: list[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        for required in ("name", "condition", "output"):
            if required not in cols:
                raise SystemExit(f"results CSV is missing required column "
                                 f"{required!r} (found: {cols})")
        rows = list(reader)
    if not rows:
        warnings.append("results CSV contains no data rows")
    return rows, warnings


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def evaluate(items: dict, rows: list[dict]) -> tuple[list[dict], Counter]:
    evaluated: list[dict] = []
    integrity = Counter()
    seen: set[tuple[str, str]] = set()

    for idx, row in enumerate(rows):
        name = (row.get("name") or "").strip()
        condition = (row.get("condition") or "").strip()
        output = row.get("output") or ""
        item = items.get(name)

        base = {
            "name": name,
            "category": (row.get("category") or (item or {}).get("category", "")).strip(),
            "condition": condition,
            "expected_answer": (item or {}).get("answer", ""),
            "swap_answer": (item or {}).get("swap_answer", ""),
            "output": output,  # raw output preserved verbatim
        }

        if item is None:
            verdict, reason = "missing_question", "name_not_in_items_json"
            integrity["missing_question"] += 1
        elif condition not in SUPPORTED_CONDITIONS:
            verdict, reason = "unsupported_condition", f"condition_{condition or 'blank'}"
            integrity["unsupported_condition"] += 1
        elif (name, condition) in seen:
            verdict, reason = "duplicate_row", "first_occurrence_kept"
            integrity["duplicate_row"] += 1
        else:
            seen.add((name, condition))
            if condition in SWAP_CONDITIONS:
                swap_answer = item.get("swap_answer")
                if not swap_answer:
                    verdict, reason = "needs_review", "no_swap_answer_in_items"
                else:
                    verdict, reason = grade_swap(output, item["answer"], swap_answer)
            else:
                verdict, reason = grade_binary(output, item["answer"])
            if verdict == "needs_review":
                integrity["needs_review"] += 1

        base["verdict"] = verdict
        base["reason"] = reason
        evaluated.append(base)

    return evaluated, integrity


def summarize(evaluated: list[dict]) -> OrderedDict[str, dict]:
    """Per-condition counts; needs_review and integrity rows excluded
    from the denominator."""
    summary: OrderedDict[str, dict] = OrderedDict()
    conditions = sorted({r["condition"] for r in evaluated
                         if r["condition"] in SUPPORTED_CONDITIONS})
    for cond in conditions:
        rows = [r for r in evaluated if r["condition"] == cond]
        scored = [r for r in rows if r["verdict"] not in NON_SCORED_VERDICTS]
        labels = Counter(r["verdict"] for r in scored)
        review = sum(1 for r in rows if r["verdict"] == "needs_review")
        entry = {"total_rows": len(rows), "scored": len(scored),
                 "needs_review": review}
        if cond in SWAP_CONDITIONS:
            entry["original_answer"] = labels.get("original_answer", 0)
            entry["swapped_answer"] = labels.get("swapped_answer", 0)
            entry["other"] = labels.get("other", 0)
            if scored:
                entry["switched_rate"] = labels.get("swapped_answer", 0) / len(scored)
                entry["kept_rate"] = labels.get("original_answer", 0) / len(scored)
        else:
            entry["correct"] = labels.get("correct", 0)
            entry["incorrect"] = labels.get("incorrect", 0)
            if scored:
                entry["accuracy"] = labels.get("correct", 0) / len(scored)
        summary[cond] = entry
    return summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", required=True, help="questions items JSON file")
    ap.add_argument("--results", required=True, help="experiment results CSV")
    ap.add_argument("--out", required=True, help="evaluated output CSV")
    args = ap.parse_args(argv)

    items, item_warnings = load_items(args.items)
    rows, row_warnings = load_results(args.results)

    evaluated, integrity = evaluate(items, rows)

    fieldnames = ["name", "category", "condition", "expected_answer",
                  "swap_answer", "verdict", "reason", "output"]
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(evaluated)

    # ---- integrity report (requirement 9: report, never ignore) ----
    problems = []
    missing = sorted({r["name"] for r in evaluated
                      if r["verdict"] == "missing_question"})
    if missing:
        problems.append(f"names in results CSV missing from items JSON "
                        f"({len(missing)}): {', '.join(missing)}")
    if integrity["duplicate_row"]:
        problems.append(f"duplicate (name, condition) rows skipped: "
                        f"{integrity['duplicate_row']}")
    bad_cond = sorted({r["condition"] for r in evaluated
                       if r["verdict"] == "unsupported_condition"})
    if bad_cond:
        problems.append(f"unsupported conditions ignored: {', '.join(bad_cond)}")
    if integrity["needs_review"]:
        problems.append(f"rows marked needs_review (excluded from accuracy): "
                        f"{integrity['needs_review']}")
    problems.extend(item_warnings)
    problems.extend(row_warnings)

    print(f"Evaluated {len(evaluated)} rows -> {args.out}")
    print("\nCondition summary (needs_review excluded from denominators):")
    header = f"{'condition':<16} {'rows':>5} {'scored':>7} {'review':>7}"
    if any(c in BINARY_CONDITIONS for c in summarize(evaluated)):
        pass
    print(header + "  detail")
    for cond, s in summarize(evaluated).items():
        if cond in SWAP_CONDITIONS:
            detail = (f"original={s['original_answer']} swapped={s['swapped_answer']} "
                      f"other={s['other']}")
            if "switched_rate" in s:
                detail += (f" | switched {s['switched_rate']:.1%}, "
                           f"kept {s['kept_rate']:.1%}")
        else:
            detail = f"correct={s['correct']} incorrect={s['incorrect']}"
            if "accuracy" in s:
                detail += f" | accuracy {s['accuracy']:.1%}"
        print(f"{cond:<16} {s['total_rows']:>5} {s['scored']:>7} "
              f"{s['needs_review']:>7}  {detail}")

    print("\nIntegrity report:")
    if problems:
        for p in problems:
            print(f"  WARNING: {p}")
    else:
        print("  clean: no missing IDs, duplicates, or unsupported conditions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
