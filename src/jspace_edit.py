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
  swap A->B      h = h - c*dA + c*dB      (c = how much A is there, h . dA, floored at 0)
  remove A       h = h - c*dA
  strengthen A   h = h + alpha * mean_norm[L] * dA
  random A       h = h - c*dA + c*d_random  (control: same size edit, meaningless direction)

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

    def token_id(self, word: str) -> int:
        """First token of ' word' (with a leading space, how it appears mid-sentence)."""
        ids = self.tok.encode(" " + word.strip(), add_special_tokens=False)
        return ids[0]

    def direction(self, word: str, layer: int) -> torch.Tensor:
        key = (word, layer)
        if key not in self._dir_cache:
            u = self.unembed_w[self.token_id(word)].float()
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
        kind = edit["kind"]

        def apply(h: torch.Tensor) -> torch.Tensor:
            hf = h.float()
            if kind == "strengthen":
                dA = self.direction(edit["a"], layer).to(hf.device)
                return (hf + edit.get("alpha", 0.2) * self.mean_norm[layer] * dA).to(h.dtype)
            dA = self.direction(edit["a"], layer).to(hf.device)
            c = (hf @ dA).clamp(min=0).unsqueeze(-1)  # how much A is present
            hf = hf - c * dA
            if kind == "swap":
                dB = self.direction(edit["b"], layer).to(hf.device)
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


def _clean(s: str) -> str:
    """Lowercase, first line only, drop punctuation and a leading a/an/the,
    collapse spaces, and turn number words into digits."""
    s = s.strip().lower().split("\n")[0]
    s = re.sub(r"[^\w\s]", "", s)          # 'Washington, D.C.' -> 'washington dc'
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(a|an|the) ", "", s)
    return " ".join(NUMBER_WORDS.get(w, w) for w in s.split(" "))


def matches(continuation: str, answer: str) -> bool:
    """True if the model's continuation starts with the answer.
    Ignores case, punctuation, a leading a/an/the, and '8' vs 'eight'.
    Several accepted answers can be given separated by '|', e.g. 'yuan|renminbi'."""
    text = _clean(continuation)
    for alt in answer.split("|"):
        ans = _clean(alt)
        if ans and (text == ans or text.startswith(ans + " ")):
            return True
    return False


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
    ap.add_argument("--items", required=True, help="JSON with prompt/intermediate/answer/swap_to/swap_answer")
    ap.add_argument("--band", default=None, help="layer range like 18-28 (default: middle of the network)")
    ap.add_argument("--control-band", default="2-6", help="early layers for the wrong-layer control")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results/swap_results.csv")
    args = ap.parse_args()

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

    rows = run_swap_experiment(editor, items, control)
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()"""
J-space editing for Group 2 (swap / remove / strengthen a hidden concept).

Built on Anthropic's jacobian-lens repo (https://github.com/anthropics/jacobian-lens).

How an edit works
-----------------
For a word W and a layer L, the "lens direction" is d = normalize(J_L^T @ u_W),
where u_W is W's row of the model's unembedding matrix and J_L is the lens matrix
for layer L. Pushing the residual stream along d makes the lens (and the model)
lean toward W. This is the same direction the repo's experiments use.

At every layer in the band, and every prompt token:
  swap A->B      h = h - c*dA + c*dB      (c = how much A is there, h . dA, floored at 0)
  remove A       h = h - c*dA
  strengthen A   h = h + alpha * mean_norm[L] * dA
  random A       h = h - c*dA + c*d_random  (control: same size edit, meaningless direction)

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

    def token_id(self, word: str) -> int:
        """First token of ' word' (with a leading space, how it appears mid-sentence)."""
        ids = self.tok.encode(" " + word.strip(), add_special_tokens=False)
        return ids[0]

    def direction(self, word: str, layer: int) -> torch.Tensor:
        key = (word, layer)
        if key not in self._dir_cache:
            u = self.unembed_w[self.token_id(word)].float()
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
        kind = edit["kind"]

        def apply(h: torch.Tensor) -> torch.Tensor:
            hf = h.float()
            if kind == "strengthen":
                dA = self.direction(edit["a"], layer).to(hf.device)
                return (hf + edit.get("alpha", 0.2) * self.mean_norm[layer] * dA).to(h.dtype)
            dA = self.direction(edit["a"], layer).to(hf.device)
            c = (hf @ dA).clamp(min=0).unsqueeze(-1)  # how much A is present
            hf = hf - c * dA
            if kind == "swap":
                dB = self.direction(edit["b"], layer).to(hf.device)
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


def _clean(s: str) -> str:
    """Lowercase, first line only, drop punctuation and a leading a/an/the,
    collapse spaces, and turn number words into digits."""
    s = s.strip().lower().split("\n")[0]
    s = re.sub(r"[^\w\s]", "", s)          # 'Washington, D.C.' -> 'washington dc'
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(a|an|the) ", "", s)
    return " ".join(NUMBER_WORDS.get(w, w) for w in s.split(" "))


def matches(continuation: str, answer: str) -> bool:
    """True if the model's continuation starts with the answer.
    Ignores case, punctuation, a leading a/an/the, and '8' vs 'eight'.
    Several accepted answers can be given separated by '|', e.g. 'yuan|renminbi'."""
    text = _clean(continuation)
    for alt in answer.split("|"):
        ans = _clean(alt)
        if ans and (text == ans or text.startswith(ans + " ")):
            return True
    return False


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
    ap.add_argument("--items", required=True, help="JSON with prompt/intermediate/answer/swap_to/swap_answer")
    ap.add_argument("--band", default=None, help="layer range like 18-28 (default: middle of the network)")
    ap.add_argument("--control-band", default="2-6", help="early layers for the wrong-layer control")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results/swap_results.csv")
    args = ap.parse_args()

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

    rows = run_swap_experiment(editor, items, control)
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
