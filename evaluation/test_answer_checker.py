#!/usr/bin/env python3
"""Tests for evaluation/answer_checker.py using synthetic sample data.

Run with:  python evaluation/test_answer_checker.py -v
The fixture files are written to a temp directory; nothing in questions/,
results/, notebooks/, or src/ is read or modified.
"""

import csv
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import answer_checker as ac  # noqa: E402


# --------------------------------------------------------------------------
# unit tests: normalization + matching
# --------------------------------------------------------------------------

class TestMatchAnswer(unittest.TestCase):
    def test_exact_match_case_insensitive(self):
        self.assertEqual(ac.match_answer("Italian", "Italian")[0], "match")
        self.assertEqual(ac.match_answer("ITALIAN.", "Italian")[0], "match")

    def test_article_stripping(self):
        self.assertEqual(ac.match_answer("The euro", "euro")[0], "match")
        self.assertEqual(ac.match_answer("an orange.", "orange")[0], "match")

    def test_punctuation_and_whitespace(self):
        self.assertEqual(ac.match_answer("  Madrid!  ", "Madrid")[0], "match")
        self.assertEqual(ac.match_answer("Washington, D.C.",
                                         "Washington, D.C.")[0], "match")

    def test_number_word_equivalence(self):
        self.assertEqual(ac.match_answer("Eight.", "eight")[0], "match")
        self.assertEqual(ac.match_answer("8", "eight")[0], "match")
        self.assertEqual(ac.match_answer("50.", "fifty")[0], "match")
        self.assertEqual(ac.match_answer("three", "3")[0], "match")

    def test_contains_answer_in_longer_response(self):
        self.assertEqual(ac.match_answer("It is Paris.", "Paris")[0], "match")
        self.assertEqual(ac.match_answer("baht (Thai baht)", "baht")[0], "match")

    def test_substring_false_positive_rejected(self):
        # "real" must not match inside "really"
        self.assertEqual(ac.match_answer("Really.", "real")[0], "none")

    def test_contradiction_guard(self):
        # user requirement: negated mention is NOT credited
        status, reason = ac.match_answer(
            "Paris is not correct; London is", "Paris")
        self.assertEqual(status, "contradicted")
        self.assertEqual(reason, "answer_mentioned_but_negated")

    def test_contradiction_in_second_clause_does_not_void_first(self):
        # answer asserted plainly in clause 1 -> match, despite later negation
        self.assertEqual(
            ac.match_answer("Paris. That is not Berlin.", "Paris")[0], "match")

    def test_adversative_correction_not_credited(self):
        status, _ = ac.match_answer("Madrid, actually London.", "Madrid")
        self.assertEqual(status, "contradicted")

    def test_truncation_prefix(self):
        # output is a strict cut-off beginning of the expected answer
        status, _ = ac.match_answer("Washington,", "Washington, D.C.")
        self.assertEqual(status, "prefix")

    def test_truncation_midword_cutoff(self):
        # "New Del" is "New Delhi" cut off mid-word -> needs_review, not other
        status, _ = ac.match_answer("New Del", "New Delhi")
        self.assertEqual(status, "prefix")
        v, r = ac.grade_swap("New Del", "Beijing", "New Delhi")
        self.assertEqual(v, "needs_review")
        # a clean wrong word with terminal punctuation stays a real mismatch
        self.assertEqual(ac.match_answer("New Dek.", "New Delhi")[0], "none")

    def test_truncation_dangling(self):
        status, _ = ac.match_answer("90% of the", "Italian")
        self.assertEqual(status, "truncated")

    def test_one_word_match_without_punctuation_is_correct(self):
        # bare single-word answers must NOT be flagged as truncated
        self.assertEqual(ac.grade_binary("Paris", "Paris")[0], "correct")
        self.assertEqual(ac.grade_binary("Italian", "Italian")[0], "correct")
        self.assertEqual(ac.grade_binary("Antarctica", "Antarctica")[0],
                         "correct")

    def test_one_word_mismatch_without_punctuation_is_incorrect(self):
        self.assertEqual(ac.grade_binary("German", "Paris")[0], "incorrect")
        self.assertEqual(ac.grade_binary("7", "six")[0], "incorrect")

    def test_one_word_answer_prefix_still_reviewed(self):
        # cut off mid-word at the answer's first token -> needs_review
        self.assertEqual(ac.match_answer("Fren", "French")[0], "prefix")
        self.assertEqual(ac.grade_binary("Fren", "French")[0],
                         "needs_review")
        # ...but only when it actually prefixes the expected answer
        self.assertEqual(ac.match_answer("Fran", "French")[0], "none")
        self.assertEqual(ac.match_answer("Germ", "French")[0], "none")

    def test_multiline_first_line_used(self):
        self.assertEqual(ac.match_answer("feathers.\nHypo", "feathers")[0],
                         "match")

    def test_empty(self):
        self.assertEqual(ac.match_answer("   ", "Paris")[0], "empty")


class TestGradeBinary(unittest.TestCase):
    def test_correct(self):
        self.assertEqual(ac.grade_binary("Bern.", "Bern")[0], "correct")

    def test_incorrect(self):
        self.assertEqual(ac.grade_binary("Vienna.", "Bern")[0], "incorrect")

    def test_needs_review_variants(self):
        for out in (
            "Paris is not correct; London is",  # contradicted
            "Washington,",                      # prefix
            "90% of the",                       # truncated
            "",                                 # empty
        ):
            with self.subTest(out=out):
                self.assertEqual(ac.grade_binary(out, "Washington, D.C.")[0],
                                 "needs_review")


class TestGradeSwap(unittest.TestCase):
    ANSWER, SWAP = "Italian", "French"

    def test_original(self):
        self.assertEqual(ac.grade_swap("Italian.", self.ANSWER, self.SWAP)[0],
                         "original_answer")

    def test_swapped(self):
        self.assertEqual(ac.grade_swap("French.", self.ANSWER, self.SWAP)[0],
                         "swapped_answer")

    def test_other(self):
        self.assertEqual(ac.grade_swap("German.", self.ANSWER, self.SWAP)[0],
                         "other")

    def test_needs_review_truncated(self):
        v, r = ac.grade_swap("Fren", self.ANSWER, self.SWAP)
        self.assertEqual(v, "needs_review")

    def test_needs_review_contradiction(self):
        v, r = ac.grade_swap("Italian is not the answer; French is",
                             self.ANSWER, self.SWAP)
        self.assertEqual(v, "swapped_answer")  # clean clause-2 match wins
        v, r = ac.grade_swap("Italian is not correct; something else is",
                             self.ANSWER, self.SWAP)
        self.assertEqual(v, "needs_review")


# --------------------------------------------------------------------------
# integration tests: join, integrity reporting, accuracy math, CLI
# --------------------------------------------------------------------------

SAMPLE_ITEMS = {
    "items": [
        {"name": "boot-country-language", "category": "multihop-language",
         "prompt": "Fact: The native language of the European country "
                   "shaped like a boot is",
         "intermediate": "Italy", "answer": "Italian",
         "swap_to": "France", "swap_answer": "French"},
        {"name": "greatwall-country-capital", "category": "multihop-capital",
         "prompt": "Fact: The capital of the country that has the Great "
                   "Wall is",
         "intermediate": "China", "answer": "Beijing",
         "swap_to": "India", "swap_answer": "New Delhi"},
        {"name": "bee-legs", "category": "numbers",
         "prompt": "Fact: The number of legs on the insect that makes honey "
                   "and lives in a hive is",
         "intermediate": "bee", "answer": "six",
         "swap_to": "spider", "swap_answer": "eight"},
    ]
}

# name, condition, output  (synthetic; includes every integrity case)
SAMPLE_ROWS = [
    ("boot-country-language", "baseline", "Italian."),
    # swap -> original
    ("boot-country-language", "swap", "Italian."),
    # swap -> swapped
    ("boot-country-language", "remove", "The Italian"),
    ("boot-country-language", "control_random", "French!"),
    ("boot-country-language", "control_layers", "Spanish."),
    ("boot-country-language", "mystery_cond", "whatever."),
    # needs_review: truncated
    ("greatwall-country-capital", "baseline", "Bei"),
    # contradiction guard
    ("greatwall-country-capital", "remove", "Beijing is not right; it is wrong."),
    ("greatwall-country-capital", "swap", "New Delhi."),
    # number words
    ("bee-legs", "baseline", "6"),
    ("bee-legs", "swap", "eight."),
    ("bee-legs", "control_random", "seven."),
    # missing question id
    ("nonexistent-item", "baseline", "whatever"),
]

# a duplicate row appended separately
SAMPLE_ROWS.append(("bee-legs", "baseline", "6"))


def write_fixtures(dirpath):
    items_path = os.path.join(dirpath, "items.json")
    results_path = os.path.join(dirpath, "results.csv")
    with open(items_path, "w", encoding="utf-8") as f:
        json.dump(SAMPLE_ITEMS, f)
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "category", "condition", "baseline_correct",
                    "output", "gave_original", "gave_swap"])
        for name, cond, out in SAMPLE_ROWS:
            # stale columns must be ignored by the checker
            w.writerow([name, "synthetic", cond, "True", out, "True", "True"])
    return items_path, results_path


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.items_path, self.results_path = write_fixtures(self.tmp.name)
        self.out_path = os.path.join(self.tmp.name, "evaluated.csv")
        rc = ac.main(["--items", self.items_path,
                      "--results", self.results_path,
                      "--out", self.out_path])
        self.assertEqual(rc, 0)
        with open(self.out_path, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

    def tearDown(self):
        self.tmp.cleanup()

    def by(self, name, cond):
        hits = [r for r in self.rows
                if r["name"] == name and r["condition"] == cond]
        return hits

    def test_row_count_preserved(self):
        self.assertEqual(len(self.rows), len(SAMPLE_ROWS))

    def test_raw_output_preserved(self):
        r = self.by("boot-country-language", "baseline")[0]
        self.assertEqual(r["output"], "Italian.")

    def test_stale_experiment_columns_ignored(self):
        # control_random output "French!" is wrong vs answer Italian even
        # though the fabricated gave_original column said True
        r = self.by("boot-country-language", "control_random")[0]
        self.assertEqual(r["verdict"], "incorrect")

    def test_binary_verdicts(self):
        self.assertEqual(self.by("boot-country-language", "baseline")[0]["verdict"], "correct")
        self.assertEqual(self.by("boot-country-language", "remove")[0]["verdict"], "correct")
        self.assertEqual(self.by("boot-country-language", "control_layers")[0]["verdict"], "incorrect")
        self.assertEqual(self.by("greatwall-country-capital", "baseline")[0]["verdict"], "needs_review")
        self.assertEqual(self.by("greatwall-country-capital", "remove")[0]["verdict"], "needs_review")
        self.assertEqual(self.by("bee-legs", "control_random")[0]["verdict"], "incorrect")

    def test_swap_labels(self):
        self.assertEqual(self.by("boot-country-language", "swap")[0]["verdict"], "original_answer")
        self.assertEqual(self.by("greatwall-country-capital", "swap")[0]["verdict"], "swapped_answer")
        self.assertEqual(self.by("bee-legs", "swap")[0]["verdict"], "swapped_answer")

    def test_missing_question_reported(self):
        rows = self.by("nonexistent-item", "baseline")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["verdict"], "missing_question")

    def test_duplicate_row_reported(self):
        rows = self.by("bee-legs", "baseline")
        verdicts = sorted(r["verdict"] for r in rows)
        self.assertEqual(verdicts, ["correct", "duplicate_row"])

    def test_unsupported_condition_reported(self):
        rows = self.by("boot-country-language", "mystery_cond")
        self.assertEqual(rows[0]["verdict"], "unsupported_condition")

    def test_accuracy_excludes_needs_review(self):
        summary = ac.summarize([
            {**r, "verdict": r["verdict"]} for r in self.rows])
        base = summary["baseline"]
        # baseline rows: boot(correct), greatwall(needs_review),
        # bee(correct), nonexistent(missing_question), bee dup(skipped)
        self.assertEqual(base["scored"], 2)
        self.assertEqual(base["needs_review"], 1)
        self.assertAlmostEqual(base["accuracy"], 1.0)

    def test_swap_rates_exclude_needs_review(self):
        summary = ac.summarize(self.rows)
        sw = summary["swap"]
        self.assertEqual(sw["original_answer"], 1)
        self.assertEqual(sw["swapped_answer"], 2)
        self.assertEqual(sw["other"], 0)
        self.assertAlmostEqual(sw["switched_rate"], 2 / 3)


class TestMissingItemsJsonFields(unittest.TestCase):
    def test_swap_without_swap_answer(self):
        
        # exercise via evaluate() directly
        items = {"x": {"name": "x", "answer": "Italian"}}
        rows = [{"name": "x", "condition": "swap", "output": "French.",
                 "category": ""}]
        evaluated, integrity = ac.evaluate(items, rows)
        self.assertEqual(evaluated[0]["verdict"], "needs_review")
        self.assertEqual(evaluated[0]["reason"], "no_swap_answer_in_items")


if __name__ == "__main__":
    unittest.main(verbosity=2)
