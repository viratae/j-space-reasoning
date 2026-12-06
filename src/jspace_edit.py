"""
J-space editing for Group 2 (swap / remove / strengthen a hidden concept).

Built on Anthropic's jacobian-lens repo (https://github.com/anthropics/jacobian-lens).

How an edit works
-----------------
For a word W and a layer L, the "lens direction" is d = normalize(J_L^T @ u_W),
where u_W is W's row of the model's unembedding matrix and J_L is the lens matrix
for layer L. Pushing the residual stream along d makes the lens (and the model)
lean toward W. This is the same direction the repo's experiments use.

At every layer in the band, and every prompt token:
  swap A->B       h = h - c*dA + c*dB      (c = how much A is there, h . dA, floored at 0)
  remove A        h = h - c*dA
  strengthen A    h = h + alpha * mean_norm[L] * dA
  random A        h = h - c*dA + c*d_random  (control: same size edit, meaningless direction)
  remove_random   h = h - c*d_random       (control for removal: subtract a random
                                            direction's own projection, no target)

Directions come from the concept's tokens. With multi=True the direction is built
from ALL tokens of the concept ("summed-token approximation", see
JSpaceEditor.direction). The swap experiment keeps the legacy single-token
direction; the removal experiment uses the multi-token one.

Experiments:  --experiment swap   -> run_swap_experiment()   -> results/swap_results.csv
              --experiment remove -> run_remove_experiment() -> results/removal_results.csv
Removal rows keep the raw model output; interventions run for ALL items, and
analysis filters to items whose baseline rows grade `correct` in
evaluation/answer_checker.py (the in-script `matches()` check is only a
non-binding console hint, never a gate).

Quick start (Colab with a GPU):
  !git clone https://github.com/anthropics/jacobian-lens && pip install -e jacobian-lens
  !python jspace_edit.py --items jacobian-lens/data/experiments/probe-swap.json --limit 10
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from contextlib import contextmanager

import torch
import jlens
from jlens.hooks import ActivationRecorder

NEUTRAL_PROMPTS = [
    "The weather today is mild, with a light breeze coming from the west.",
    "She opened the book and began reading the first chapter slowly.",
    "In 1998 the town built a new library next to the old train station.",
    "Fact: Water boils at 100 degrees Celsius at sea level.",
    "The recipe calls for two cups of flour, one egg, and a pinch of salt.",
    "He parked the car, locked the door, and walked toward the office.",
]


class JSpaceEditor:
    def __init__(self, model, lens, band: list[int], seed: int = 0):
        self.model = model
        self.lens = lens
        self.tok = model.tokenizer
        self.band = band
        self.device = model.input_device if hasattr(model, "input_device") else "cpu"
        self.unembed_w = self._find_unembed_weight()
        self._dir_cache: dict[tuple[str, int], torch.Tensor] = {}
        self._rand_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.seed = seed
        self.mean_norm = self._mean_residual_norms()

    # ---------- setup helpers ----------
    def _find_unembed_weight(self) -> torch.Tensor:
        head = getattr(self.model, "_lm_head", None) or getattr(self.model, "lm_head")
        return head.weight  # [vocab, d_model]

    @torch.no_grad()
    def _mean_residual_norms(self) -> dict[int, float]:
        totals = {l: 0.0 for l in self.band}
        count = 0
        for p in NEUTRAL_PROMPTS:
            ids = self.model.encode(p)
            with ActivationRecorder(self.model.layers, at=self.band) as rec:
                self.model.forward(ids)
            for l in self.band:
                totals[l] += rec.activations[l][0].float().norm(dim=-1).mean().item()
            count += 1
        return {l: totals[l] / count for l in self.band}

    def concept_tokens(self, word: str) -> list[int]:
        """All token ids of ' word' (leading space, how it appears mid-sentence)."""
        return self.tok.encode(" " + word.strip(), add_special_tokens=False)

    def token_id(self, word: str) -> int:
        """First token of ' word' (with a leading space, how it appears mid-sentence)."""
        return self.concept_tokens(word)[0]

    def concept_label(self, word: str) -> str:
        """Human-readable tokenization, e.g. \"'New' + ' Delhi'\"."""
        return " + ".join(repr(self.tok.decode([t]).strip()) for t in self.concept_tokens(word))

    def direction(self, word: str, layer: int, multi: bool = False) -> torch.Tensor:
        """Unit lens direction for `word` at `layer`.

        multi=False (legacy default, used by the swap experiment):
            d = normalize(J_L^T @ u_W) with u_W the FIRST token of ' word'.
            For a multi-token concept like ' USA' this captures only the leading
            subword.

        multi=True (used by the removal experiment) - summed-token approximation:
            d = normalize(J_L^T @ sum_t u_t) over ALL tokens t of ' word'.
            Documented limitations:
              * subword rows are summed with their raw unembedding magnitudes, so
                a token with a larger row norm dominates the direction;
              * it assumes the concept direction is additive over its subwords -
                a heuristic that covers every subword but is not an exact
                multi-token concept representation (e.g. no per-token subspace
                or contextual embedding is used).
        """
        key = (word, layer, multi)
        if key not in self._dir_cache:
            ids = self.concept_tokens(word) if multi else [self.token_id(word)]
            u = self.unembed_w[ids].float().sum(dim=0)
            J = self.lens.jacobians[layer].to(u.device)
            d = J.T @ u
            self._dir_cache[key] = d / d.norm()
        return self._dir_cache[key]

    def random_direction(self, layer: int, n: int = 0) -> torch.Tensor:
        key = (layer, n)
        if key not in self._rand_cache:
            g = torch.Generator().manual_seed(self.seed * 1000 + layer * 10 + n)
            d = torch.randn(self.unembed_w.shape[1], generator=g)
            self._rand_cache[key] = (d / d.norm()).to(self.unembed_w.device)
        return self._rand_cache[key]

    # ---------- the edit ----------
    def _edit_fn(self, edit: dict, layer: int):
        """Build the per-layer edit function for an edit dict.

        Recognized kinds: strengthen, swap, random, remove (all legacy) and
        remove_random. Keys:
          a/b     concept words
          multi   use the summed-token direction (see `direction`); default False
          n_rand  index into the deterministic random-direction table (remove_random)
        """
        kind = edit["kind"]
        multi = edit.get("multi", False)

        def apply(h: torch.Tensor) -> torch.Tensor:
            hf = h.float()
            if kind == "strengthen":
                dA = self.direction(edit["a"], layer, multi).to(hf.device)
                return (hf + edit.get("alpha", 0.2) * self.mean_norm[layer] * dA).to(h.dtype)
            if kind == "remove_random":
                # Control for removal: subtract the projection onto a random
                # direction (its own coefficient, NOT the target concept's).
                # Same magnitude rule as remove (c = h.d floored at 0), so the
                # edit size is comparable without referencing the target at all.
                dR = self.random_direction(layer, edit.get("n_rand", 0)).to(hf.device)
                c = (hf @ dR).clamp(min=0).unsqueeze(-1)
                return (hf - c * dR).to(h.dtype)
            dA = self.direction(edit["a"], layer, multi).to(hf.device)
            c = (hf @ dA).clamp(min=0).unsqueeze(-1)  # how much A is present
            hf = hf - c * dA
            if kind == "swap":
                dB = self.direction(edit["b"], layer, multi).to(hf.device)
                hf = hf + edit.get("scale", 1.0) * c * dB
            elif kind == "random":
                dR = self.random_direction(layer).to(hf.device)
                hf = hf + edit.get("scale", 1.0) * c * dR
            elif kind != "remove":
                raise ValueError(f"unknown edit kind {kind}")
            return hf.to(h.dtype)

        return apply

    @contextmanager
    def editing(self, edit: dict | None, n_prompt_tokens: int, layers: list[int] | None = None):
        """While inside this block, every forward pass applies `edit` to the
        first n_prompt_tokens positions at each layer in `layers` (default: band)."""
        handles = []
        if edit is not None:
            for layer in layers or self.band:
                fn = self._edit_fn(edit, layer)

                def hook(module, inputs, output, fn=fn):
                    h = output if torch.is_tensor(output) else output[0]
                    new = h.clone()
                    new[:, :n_prompt_tokens] = fn(h[:, :n_prompt_tokens])
                    return new if torch.is_tensor(output) else (new,) + tuple(output[1:])

                handles.append(self.model.layers[layer].register_forward_hook(hook))
        try:
            yield
        finally:
            for hd in handles:
                hd.remove()

    # ---------- running the model ----------
    @torch.no_grad()
    def generate(self, prompt: str, edit: dict | None = None, layers=None, n_new: int = 5) -> str:
        """Greedy continuation (no KV cache, so the edit stays on the prompt tokens)."""
        ids = self.model.encode(prompt)
        n_prompt = ids.shape[1]
        final = self.model.n_layers - 1
        with self.editing(edit, n_prompt, layers):
            for _ in range(n_new):
                with ActivationRecorder(self.model.layers, at=[final]) as rec:
                    self.model.forward(ids)
                logits = self.model.unembed(rec.activations[final][0, -1])
                nxt = logits.argmax().view(1, 1).to(ids.device)
                ids = torch.cat([ids, nxt], dim=1)
        return self.tok.decode(ids[0, n_prompt:].tolist())

    @torch.no_grad()
    def read_jspace(self, prompt: str, layers=None, position: int = -1, k: int = 5, edit=None):
        """Top-k lens words at one token position, per layer (optionally with an edit on)."""
        layers = layers or self.band
        ids = self.model.encode(prompt)
        out = {}
        with self.editing(edit, ids.shape[1]):
            with ActivationRecorder(self.model.layers, at=layers) as rec:
                self.model.forward(ids)
            for l in layers:
                h = rec.activations[l][0, position].float()
                logits = self.model.unembed(self.lens.transport(h, l))
                out[l] = [self.tok.decode([t]).strip() for t in logits.topk(k).indices.tolist()]
        return out


# ---------- scoring ----------
NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12"}


def matches(continuation: str, answer: str) -> bool:
    """True if the model's continuation starts with the answer.
    Ignores a leading a/an/the and treats '8' and 'eight' as the same."""
    text = continuation.strip().lower().split("\n")[0]
    text = re.sub(r"^(a|an|the)\s+", "", text)
    ans = answer.strip().lower()
    ans = NUMBER_WORDS.get(ans, ans)
    first = re.split(r"[\s.,;:!?\"')]+", text)[0] if text else ""
    first = NUMBER_WORDS.get(first, first)
    return text.startswith(ans) or first == ans


def run_swap_experiment(editor: JSpaceEditor, items: list[dict], control_layers: list[int]):
    rows = []
    for i, it in enumerate(items):
        p, a, b = it["prompt"], it["intermediate"], it["swap_to"]
        base = editor.generate(p)
        base_ok = matches(base, it["answer"])
        conditions = {
            "baseline": None,
            "swap": {"kind": "swap", "a": a, "b": b},
            "control_random": {"kind": "random", "a": a},
            "control_layers": {"kind": "swap", "a": a, "b": b},
        }
        for name, edit in conditions.items():
            if name == "baseline":
                out = base
            elif name == "control_layers":
                out = editor.generate(p, edit, layers=control_layers)
            else:
                out = editor.generate(p, edit)
            rows.append({
                "name": it.get("name", i),
                "category": it.get("category", ""),
                "condition": name,
                "baseline_correct": base_ok,
                "output": out.strip(),
                "gave_original": matches(out, it["answer"]),
                "gave_swap": matches(out, it["swap_answer"]),
            })
        print(f"[{i+1}/{len(items)}] {it.get('name', i)}: base={base.strip()!r} "
              f"swap={rows[-3]['output']!r}")
    return rows


REMOVE_N_NEW = 10  # removal experiment generates 10 tokens (multi-token answers
                   # like "Washington, D.C." get truncated at the default 5);
                   # the swap experiment keeps generate()'s default of 5.


def run_remove_experiment(editor: JSpaceEditor, items: list[dict], control_layers: list[int]):
    """Remove the intermediate concept's lens direction and see if the answer drops.

    Conditions (all share one baseline generation per item):
      baseline        - no edit
      remove          - h -= (h.dA)+ * dA over editor.band, dA = multi-token direction
      control_random  - same magnitude rule, but projecting out a deterministic
                        RANDOM direction (remove_random): the target concept is
                        untouched; tests whether any same-size projection causes damage
      control_layers  - the real remove edit applied at control_layers (wrong layers)

    Interventions run for ALL items: matches() has false negatives (strict
    prefix matching, small number-word table, 5-token truncation), so it must
    not gate which questions are studied. Baseline correctness is decided at
    analysis time by grading the baseline rows with evaluation/answer_checker.py
    and keeping only items whose baseline verdict is `correct`. The `~` marker
    in the progress log is a non-binding matches() hint only.
    """
    rows = []
    for i, it in enumerate(items):
        p, a = it["prompt"], it["intermediate"]
        toks = editor.concept_label(a)
        n_tok = len(editor.concept_tokens(a))
        base = editor.generate(p, n_new=REMOVE_N_NEW)
        base_ok = matches(base, it["answer"])
        rows.append({
            "name": it.get("name", i), "category": it.get("category", ""),
            "condition": "baseline", "intermediate": a,
            "tokens": toks, "n_tokens": n_tok,
            "layers": "", "output": base.strip(),
        })

        band = ",".join(str(l) for l in editor.band)
        ctrl = ",".join(str(l) for l in control_layers)
        conds = [
            ("remove", {"kind": "remove", "a": a, "multi": True}, band),
            ("control_random", {"kind": "remove_random", "a": a, "multi": True}, band),
            ("control_layers", {"kind": "remove", "a": a, "multi": True}, ctrl),
        ]
        for name, edit, layer_label in conds:
            out = editor.generate(p, edit,
                                  layers=control_layers if name == "control_layers" else None,
                                  n_new=REMOVE_N_NEW)
            rows.append({
                "name": it.get("name", i), "category": it.get("category", ""),
                "condition": name, "intermediate": a,
                "tokens": toks, "n_tokens": n_tok,
                "layers": layer_label, "output": out.strip(),
            })
        hint = "" if base_ok else "  (~baseline miss per matches(); still included)"
        print(f"[{i+1}/{len(items)}] {it.get('name', i)}: base={base.strip()!r} "
              f"remove={rows[-3]['output']!r}  [{a}: {toks}]{hint}")
    return rows


def summarize_remove(rows: list[dict], items_by_name: dict):
    """Quick console sanity check using matches() over ALL items; the
    authoritative numbers come from evaluation/answer_checker.py, filtered to
    items whose baseline verdict is `correct`."""
    n_items = len({r["name"] for r in rows})
    print(f"\nItems run (all items, no gating): {n_items}")
    print(f"{'condition':<16} {'kept original answer':>21}")
    for cond in ["baseline", "remove", "control_random", "control_layers"]:
        rs = [r for r in rows if r["condition"] == cond]
        if not rs:
            continue
        kept = sum(matches(r["output"], items_by_name[r["name"]]["answer"]) for r in rs) / len(rs)
        print(f"{cond:<16} {kept:>20.0%}")


def summarize(rows: list[dict]):
    kept = [r for r in rows if r["baseline_correct"]]
    n_items = len({r["name"] for r in kept})
    print(f"\nItems the model gets right with no edit: {n_items}")
    print(f"{'condition':<16} {'kept original':>14} {'switched to swap':>17}")
    for cond in ["baseline", "swap", "control_random", "control_layers"]:
        rs = [r for r in kept if r["condition"] == cond]
        if not rs:
            continue
        orig = sum(r["gave_original"] for r in rs) / len(rs)
        sw = sum(r["gave_swap"] for r in rs) / len(rs)
        print(f"{cond:<16} {orig:>13.0%} {sw:>16.0%}")


def load_model(model_name, lens_repo, lens_file, lens_revision):
    import transformers
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    hf = transformers.AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    if torch.cuda.is_available():
        hf = hf.cuda()
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(lens_repo, filename=lens_file, revision=lens_revision)
    return model, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--lens-repo", default="neuronpedia/jacobian-lens")
    ap.add_argument("--lens-revision", default="qwen-n1000")
    ap.add_argument("--lens-file",
                    default="qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt")
    ap.add_argument("--items", required=True,
                    help="swap: prompt/intermediate/answer/swap_to/swap_answer; "
                         "remove: prompt/intermediate/answer")
    ap.add_argument("--experiment", choices=["swap", "remove"], default="swap",
                    help="which Group-2 intervention study to run")
    ap.add_argument("--band", default=None, help="layer range like 18-28 (default: middle of the network)")
    ap.add_argument("--control-band", default="2-6", help="early layers for the wrong-layer control")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None,
                    help="results CSV (default: results/swap_results.csv or results/removal_results.csv)")
    args = ap.parse_args()
    out_path = args.out or ("results/swap_results.csv" if args.experiment == "swap"
                            else "results/removal_results.csv")

    model, lens = load_model(args.model, args.lens_repo, args.lens_file, args.lens_revision)
    n = model.n_layers
    if args.band:
        lo, hi = map(int, args.band.split("-"))
    else:
        lo, hi = round(0.5 * n), round(0.8 * n)
    band = [l for l in range(lo, hi + 1) if l in lens.source_layers]
    clo, chi = map(int, args.control_band.split("-"))
    control = [l for l in range(clo, chi + 1) if l in lens.source_layers]
    print(f"{model}  band={band}  control_layers={control}")

    data = json.load(open(args.items))
    items = data["items"] if isinstance(data, dict) else data
    if args.limit:
        items = items[: args.limit]

    editor = JSpaceEditor(model, lens, band)

    # Sanity check: the paper's spider example. "spider" should show up in the J-space.
    demo = "Fact: The number of legs on the animal that spins webs is"
    print("\nJ-space at the last token (top 5 per layer):")
    for l, words in editor.read_jspace(demo).items():
        print(f"  L{l:>2}: {words}")
    print("no edit     :", editor.generate(demo).strip())
    print("spider->ant :", editor.generate(demo, {"kind": "swap", "a": "spider", "b": "ant"}).strip())
    if args.experiment == "remove":
        print("remove      :", editor.generate(demo, {"kind": "remove", "a": "spider", "multi": True}).strip())

    if args.experiment == "swap":
        rows = run_swap_experiment(editor, items, control)
    else:
        print("\nIntermediate tokenizations (summed-token directions):")
        for it in items:
            print(f"  {it.get('name', '?'):<28} {it['intermediate']!r:<14} -> {editor.concept_label(it['intermediate'])}")
        rows = run_remove_experiment(editor, items, control)
    import os
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if args.experiment == "swap":
        summarize(rows)
    else:
        summarize_remove(rows, {it.get("name", i): it for i, it in enumerate(items)})
        print("\nGrade these rows independently with:")
        print(f"  python evaluation/answer_checker.py --items {args.items} "
              f"--results {out_path} --out evaluation/removal_evaluated.csv")
        print("Then restrict to items whose baseline verdict is 'correct' "
              "(no gating was applied during the run).")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
