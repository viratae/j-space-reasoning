# Group 2: J-Space Intervention Experiments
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



## Group 2: Removal experiment

**Question:** Does removing an intermediate concept direction from the model's internal representations affect its ability to answer questions correctly?

### Setup

- **Model:** Qwen3.5-4B, with the pre-fitted Jacobian lens.
- **Data:** The same 90 two-step questions from the jacobian-lens repo (`probe-swap.json`).
- **Edits applied:** Layers 16–26, at every prompt token.
- **Removal:** Subtract the direction associated with the question's intermediate concept from the model's internal activations.
- **Control: random direction:** Subtract a deterministic random direction of comparable magnitude at layers 16–26.
- **Control: wrong layers:** Apply the targeted removal at earlier layers 2–6.
- **Grading:** An independent answer checker evaluates the model's generated answers against the expected answers.

### Results

**All 90 questions**

| Condition | Correct | Scored | Accuracy |
|---|---:|---:|---:|
| Baseline | 61 | 89 | 68.5% |
| Targeted removal | 23 | 88 | 26.1% |
| Control: random direction | 62 | 89 | 69.7% |
| Control: wrong layers (2–6) | 55 | 88 | 62.5% |

Responses marked `needs_review` are excluded from accuracy calculations.

**Main analysis: 61 questions answered correctly at baseline**

| Condition | Correct | Scored | Accuracy |
|---|---:|---:|---:|
| Baseline | 61 | 61 | 100% |
| Targeted removal | 23 | 60 | 38.3% |
| Control: random direction | 61 | 61 | 100% |
| Control: wrong layers (2–6) | 54 | 61 | 88.5% |

Targeted removal substantially reduced accuracy on questions the model originally answered correctly. The random control preserved accuracy, while the wrong-layer control had a smaller effect. These results provide evidence that the targeted intervention has a specific effect on model performance, although they do not establish a complete reasoning mechanism.

### Files

- `src/jspace_edit.py`: Removal experiment implementation and supporting functions.
- `notebooks/Group2_JSpace_Removal.ipynb`: Run the removal experiment in Google Colab.
- `results/removal_results.csv`: Raw model outputs for all questions and conditions (360 rows).
- `evaluation/removal_evaluated.csv`: Independently graded results.
- `evaluation/removal_baseline_correct.csv`: Results filtered to questions answered correctly at baseline.

---

## Overall interpretation

Together, the swap and removal experiments investigate whether intermediate concepts represented in J-space have a causal influence on model outputs.

- The **swap experiment** tests whether replacing one concept direction with another can steer the model toward a different answer.
- The **removal experiment** tests whether subtracting a targeted concept direction reduces the model's ability to answer questions correctly.
- The control conditions help distinguish targeted effects from general disruption caused by modifying internal activations.

These experiments provide evidence that targeted J-space interventions can influence model behavior. However, they do not prove that the model uses these directions as a complete or human-like reasoning mechanism.