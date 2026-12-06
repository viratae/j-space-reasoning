## Group 2: Swap experiment

**Question:** Can changing an intermediate concept in the J-space change the model's answer?

**Setup**
- Model: Qwen3.5-4B, with the pre-fitted Jacobian lens from Neuronpedia
- Data: 90 two-step questions from the jacobian-lens repo (`probe-swap.json`)
- Edits applied at layers 16-26, at every prompt token
- Swap: remove the hidden concept (e.g. "France") and add a different one (e.g. "Italy") at the same strength
- Edit direction: the lens direction for each word (with the final norm's scale folded in). This differs from the paper's swap experiment, which used a linear-probe direction.
- Grading: an answer counts if the model's output starts with it (ignoring case, punctuation, plurals, and "4" vs "four")

**Results** (58 questions the model answered correctly with no edit)

| Condition | Switched to new concept's answer | Kept original answer | Something else |
|---|---|---|---|
| Swap | 57% | 3% | 40% |
| Control: random direction | 9% | 31% | 60% |
| Control: wrong layers (2-6) | 24% | 60% | 16% |

Swapping the hidden concept sent the answer to the specific new concept about 6 times as often as a random edit of the same size. Random edits mostly broke the answer without steering it, and edits at early layers mostly left it alone. So the model uses this middle-layer J-space concept to produce its answer. The 57% is a lower bound: some "something else" answers were correct but worded differently (e.g. "Renminbi" for yuan).

**Files**
- `jspace_edit.py`: swap, remove, and strengthen edits plus the experiment script
- `Group2_JSpace_Swap.ipynb`: run everything in Colab (Runtime > T4 GPU > Run all)
- `swap_results.csv`: results for every question and condition

**Run locally instead**
python jspace_edit.py --items jacobian-lens/data/experiments/probe-swap.json --band 16-26 --out results/swap_results.csv
