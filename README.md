## Group 2: Swap experiment

**Question:** Can changing an intermediate concept in the J-space change the model's answer?

**Setup**
- Model: Qwen3.5-4B, with the pre-fitted Jacobian lens from Neuronpedia
- Data: 90 two-step questions from the jacobian-lens repo (`probe-swap.json`)
- Edits applied at layers 16-26, at every prompt token
- Swap: remove the hidden concept (e.g. "France") and add a different one (e.g. "Italy") at the same strength

**Results** (58 questions the model answered correctly with no edit)

| Condition | Switched to new concept's answer | Kept original answer |
|---|---|---|
| Swap | 57% | 3% |
| Control: random direction | 10% | 36% |
| Control: wrong layers (2-6) | 22% | 64% |

Swapping the hidden concept changed the answer to match the new concept far more often than either control, so the model actually uses this J-space concept to produce its answer.

**Files**
- `jspace_edit.py`: swap, remove, and strengthen edits plus the experiment script
- `Group2_JSpace_Swap.ipynb`: run everything in Colab (Runtime > T4 GPU > Run all)
- `swap_results.csv`: results for every question and condition
