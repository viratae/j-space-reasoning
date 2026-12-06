#!/usr/bin/env python3
"""Dependency-free smoke test for the removal experiment in src/jspace_edit.py.

Stubs torch/jlens so the module imports without the GPU install, then exercises
the pure-Python logic: run_remove_experiment row schema and skip behavior,
summarize_remove, and that the swap experiment is untouched.
"""
import os, sys, types, unittest, contextlib, io, csv, inspect

# ---- stub the heavy deps BEFORE importing the module under test ----
torch = types.ModuleType("torch")
torch.Tensor = type("Tensor", (), {})
torch.is_tensor = lambda x: False
torch.no_grad = lambda: (lambda fn: fn)
sys.modules["torch"] = torch
jlens = types.ModuleType("jlens")
jlens.hooks = types.ModuleType("jlens.hooks")
jlens.hooks.ActivationRecorder = object
sys.modules["jlens"] = jlens
sys.modules["jlens.hooks"] = jlens.hooks

# Repo root: $JSPACE_REPO if set, else the current working directory
# (run this from the repo root:  python3 /tmp/jspace_remove_smoketest.py).
repo = os.environ.get("JSPACE_REPO") or os.getcwd()
sys.path.insert(0, os.path.join(repo, "src"))
import jspace_edit as je  # noqa: E402

CHECKER_CONDITIONS = {"baseline", "remove", "control_random", "control_layers",
                      "swap"}


class FakeEditor:
    """Duck-typed stand-in for JSpaceEditor (no tensors involved)."""
    def __init__(self):
        self.band = [18, 19, 20]
        self.calls = []

    def generate(self, prompt, edit=None, layers=None, n_new=5):
        self.calls.append((prompt, edit, layers, n_new))
        if edit is None:
            return "WRONG" if prompt == "P2" else "Italian"
        return {"remove": "Spanish", "remove_random": "Italian",
                "swap": "French", "random": "Italian"}[edit["kind"]]

    def concept_label(self, word):
        return "'I' + 'taly'"

    def concept_tokens(self, word):
        return [0, 1]


ITEMS = [
    {"name": "boot-country-language", "category": "multihop-language",
     "prompt": "P1", "intermediate": "Italy", "answer": "Italian",
     "swap_to": "France", "swap_answer": "French"},
    {"name": "will-be-skipped", "category": "cat",
     "prompt": "P2", "intermediate": "Spain", "answer": "Spanish",
     "swap_to": "Peru", "swap_answer": "Quechua"},
]


class TestRunRemove(unittest.TestCase):
    def setUp(self):
        self.ed = FakeEditor()
        self.rows = je.run_remove_experiment(self.ed, ITEMS[:1], control_layers=[2, 3])

    def test_conditions(self):
        self.assertEqual([r["condition"] for r in self.rows],
                         ["baseline", "remove", "control_random", "control_layers"])
        self.assertTrue(all(r["condition"] in CHECKER_CONDITIONS for r in self.rows))

    def test_schema_has_metadata_columns(self):
        for r in self.rows:
            for col in ("name", "category", "condition", "output",
                        "intermediate", "tokens", "n_tokens", "layers"):
                self.assertIn(col, r)

    def test_baseline_reused_once(self):
        self.assertEqual(sum(1 for p, e, l, nn in self.ed.calls if e is None), 1)

    def test_generation_length_is_10(self):
        # baseline + all three interventions generate 10 tokens (multi-token
        # answers were being truncated at the default 5)
        self.assertEqual([nn for *_x, nn in self.ed.calls], [10] * 4)

    def test_edit_kinds_and_multi_flag(self):
        edits = [e for _, e, _l, _nn in self.ed.calls if e]
        self.assertEqual([e["kind"] for e in edits],
                         ["remove", "remove_random", "remove"])
        self.assertTrue(all(e.get("multi") for e in edits))
        self.assertTrue(all(e["a"] == "Italy" for e in edits))

    def test_layer_routing(self):
        layers = [l for _, e, l, _nn in self.ed.calls if e]
        self.assertEqual(layers, [None, None, [2, 3]])
        self.assertEqual(self.rows[0]["layers"], "")
        self.assertEqual(self.rows[1]["layers"], "18,19,20")
        self.assertEqual(self.rows[3]["layers"], "2,3")

    def test_tokenization_logged(self):
        self.assertEqual(self.rows[0]["tokens"], "'I' + 'taly'")
        self.assertEqual(self.rows[0]["n_tokens"], 2)

    def test_no_gating_all_items_get_interventions(self):
        # Option A: even items whose baseline fails matches() get all conditions;
        # baseline filtering is deferred to answer_checker at analysis time.
        ed = FakeEditor()
        rows = je.run_remove_experiment(ed, ITEMS, control_layers=[2, 3])
        names = {(r["name"], r["condition"]) for r in rows}
        for it in ITEMS:
            for cond in ("baseline", "remove", "control_random", "control_layers"):
                self.assertIn((it["name"], cond), names,
                              f"{it['name']}/{cond} missing")
        self.assertEqual(len(rows), 8)  # 4 conditions x 2 items
        # one baseline generation per item, three interventions per item
        self.assertEqual(sum(1 for c in ed.calls if c[1] is None), 2)
        self.assertEqual(sum(1 for c in ed.calls if c[1]), 6)
        # every generation in the removal run uses n_new=10
        self.assertEqual([c[3] for c in ed.calls], [10] * 8)

    def test_csv_roundtrip(self):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(self.rows[0].keys()))
        w.writeheader()
        w.writerows(self.rows)
        back = list(csv.DictReader(io.StringIO(buf.getvalue())))
        self.assertEqual(len(back), 4)
        self.assertTrue({"name", "condition", "output"} <= set(back[0]))

    def test_summarize_remove(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            je.summarize_remove(self.rows, {it["name"]: it for it in ITEMS})
        text = out.getvalue()
        for cond in ("remove", "control_random", "control_layers"):
            self.assertIn(cond, text)
        self.assertIn("100%", text)  # baseline kept
        self.assertIn("0%", text)    # remove flipped the answer


class TestSwapUntouched(unittest.TestCase):
    def test_swap_experiment_still_runs(self):
        ed = FakeEditor()
        rows = je.run_swap_experiment(ed, ITEMS[:1], control_layers=[2, 3])
        self.assertEqual([r["condition"] for r in rows],
                         ["baseline", "swap", "control_random", "control_layers"])
        self.assertTrue(all("baseline_correct" in r and "gave_swap" in r for r in rows))
        # swap keeps the legacy single-token call signature (no 'multi' key)
        edits = [c[1] for c in ed.calls if c[1]]
        self.assertTrue(all("multi" not in e for e in edits))
        # swap keeps the legacy 5-token generation length (never passes n_new)
        self.assertEqual([c[3] for c in ed.calls], [5] * 4)

    def test_direction_defaults_to_single_token(self):
        sig = inspect.signature(je.JSpaceEditor.direction)
        self.assertFalse(sig.parameters["multi"].default)


if __name__ == "__main__":
    unittest.main(verbosity=2)
