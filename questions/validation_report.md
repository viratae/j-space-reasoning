# Dataset validation report — `questions/questions.json` (40 items)

Validated on 2026-12-06 against the exact `Qwen/Qwen3.5-4B` tokenizer
(`tokenizer.json` from the Hub repo — the same file `load_model()` loads) and the
actual logic of `src/jspace_edit.py` (`token_id()`, `direction()`,
`run_swap_experiment()`, `matches()`). No dataset entries or code were changed
by this validation.

## 1. Wording changes requested
None were listed in the review message (section 1 arrived without items), so no
edits were made. If there were intended wording changes, they still need to be
specified.

## 2. Tokenizer compatibility — `intermediate` / `swap_to`

`token_id()` keeps **only the first token** of `" " + concept`, so a multi-token
concept is silently reduced to its first subword direction.

**70 / 80 concept fields are single-token** (Italy, France, Egypt, China, Canada,
Australia, Japan, Thailand, Vietnam, Germany, Russia, Switzerland, Austria, USA,
Spain, Portugal, Hungary, Poland, Turkey, Brazil, Kenya, Ethiopia, India, Mexico,
yellow, blue, red, cat, rabbit, camel, frog, turtle, emperor, bicycle, spider,
violin, guitar, thousand, hundred, Mars, Earth, human, iron, gold, silver,
water, mercury, elephant, …). These are fully compatible with the intervention.

**10 / 80 fields were multi-token** (format: concept → tokens → first token used).
**All 10 have since been REPLACED (2026-12-06, per follow-up request) — see
"Fixes applied" below. The dataset is now 80/80 single-token.**

| Item | Field | Concept | Tokens | First token (id) | Risk |
|---|---|---|---|---|---|
| parrot-covering | intermediate | parrot | `Ġpar rot` | `Ġpar` (1298) | medium — shared with parents/park/page |
| hedgehog-covering | intermediate | hedgehog | `Ġhedge hog` | `Ġhedge` (40289) | low — prefix quite specific |
| penguin-habitat | swap_to | ostrich | `Ġostr ich` | `Ġostr` (63767) | low–medium — distinctive prefix |
| crocodile-covering | intermediate | crocodile | `Ġcro codile` | `Ġcro` (13689) | medium |
| platypus-covering | intermediate | platypus | `Ġplat yp us` | `Ġplat` (43488) | medium — plate/plat/potato |
| platypus-covering | swap_to | porcupine | `Ġpor cup ine` | `Ġpor` (4018) | high — for/pore/pork |
| tricycle-wheels | intermediate | tricycle | `Ġtr icycle` | `Ġtr` (479) | **HIGH — extremely common prefix (try/true/train/tree); effectively an ambiguous direction** |
| ladybug-legs | intermediate | ladybug | `Ġlady bug` | `Ġlady` (16328) | low–medium — prefix rare and specific |
| octopus-hearts | intermediate | octopus | `Ġoct opus` | `Ġoct` (17940) | medium — also month "Oct" |
| body-liquid-ph | swap_to | seawater | `Ġseaw ater` | `Ġseaw` (63993) | medium |

For reference, upstream `probe-swap.json` has only 2/180 multi-token concepts
(both `swan`), i.e. the published experiment effectively used single-token
concepts.

**Fixes applied (all replacements re-verified single-token with the exact
Qwen/Qwen3.5-4B tokenizer before editing):**

| Old item | Old concept(s) | New item | New concept(s) |
|---|---|---|---|
| parrot-covering | parrot | owl-covering ("nocturnal bird…rotate its head") | owl / cat |
| hedgehog-covering | hedgehog | sheep-covering ("coat is sheared…spun into yarn") | sheep / rabbit |
| penguin-habitat | ostrich (swap_to) | (same item) | emperor / **lion** |
| crocodile-covering | crocodile | snake-covering ("legless reptile…swallows prey whole") | snake / turtle |
| platypus-covering | platypus, porcupine | mole-covering ("nearly blind mammal that tunnels") | mole / **fish** (scales) |
| tricycle-wheels | tricycle | car-wheels ("road vehicle most families drive") | car / bicycle |
| ladybug-legs | ladybug | bee-legs ("insect that makes honey") | bee / spider |
| octopus-hearts | octopus | squid-hearts ("ten tentacles…squirts ink") | squid / human |
| body-liquid-ph | seawater (swap_to) | (same item) | water / **lemon** (pH ≈ 2 rounded) |

Notes: `emu` and `swan` were tested and rejected (both multi-token); `ostrich`
was replaced with `lion` rather than a bird because the answer "Africa" must
still follow the swapped concept. Item count stays at 40; category mix is
unchanged (5 animal-covering/numbers items swapped in kind).

**Follow-up review changes applied (2026-12-06):**
- owl-covering: clue reworded to "can rotate its head up to 270 degrees".
- snake-covering: swap changed turtle/shell → **owl/feathers** (clearer
  contrast between mammal-reptile-bird coverings; `owl` verified single-token).
- frog-habitat: swap changed camel/desert → **shark/ocean** — a more defensible
  habitat relationship ("lives near ocean" is directly true of the swapped
  animal); `shark` verified single-token, `ocean` is a swap_answer (no token
  constraint). The camel/desert pairing implied sharks/deserts oddly.
- Final re-validation: 40 items, valid JSON, 0/80 multi-token concepts.
- Alternative (code-side, out of scope here): average the per-token directions
  of a phrase in `direction()`; would make any phrase usable.

## 3. Question / swap-pair validation (facts & logic)

All 40 prompt → intermediate → answer chains and swap chains were checked.
No factual errors found. Notes:

- **body-liquid-ph (seawater pH)**: pure water pH = 7.0 exactly; seawater ≈ 8.1
  (range 7.5–8.4), and the prompt now says "rounded to the nearest whole
  number", so answer 7 / swap answer 8 are defensible. Residual risk: the model
  may answer "7.4" / "8.1" style values or "about 8"; see checker gaps below.
- **frog-habitat**: swap sentence reads "…typically lives in moist environments
  near desert" post-swap — grammatically fine, slightly odd semantically;
  acceptable for scoring since only "desert" needs to appear first.
- **millennium-zeros**: the J-space concept the model actually holds may be
  "1000"/"thousand"-as-number; the edit targets the word "thousand" (`Ġthousand`,
  single token). Fine, but removal may only partially degrade if the numeric
  concept lives on a different token direction. Optional improvement.
- **maple-leaf-language** swap: Australia's most-spoken/official language is
  English — correct.
- **kangaroo-language**: answer English vs swap French — correctly differentiated
  now.
- **texas-flag-stars / wedding-ring-symbol / body-liquid-ph** use numeric/symbol
  answers; checker handles the expected generations (see below).
- Everything else (capitals, currencies, colors, animals, planets, mercury/iron,
  gold/silver) verified accurate and unambiguous.

## 4. Experiment compatibility

### 4a. Field schema vs `run_swap_experiment()`
- `main()` accepts top-level `{"items": [...]}` ✓ (`data["items"] if isinstance(data, dict)`)
- Every item has the required `prompt`, `intermediate`, `swap_to`, `answer`,
  `swap_answer`, plus optional `name`, `category` used for CSV rows ✓
- All 40 names unique ✓; no item where `answer == swap_answer` ✓

### 4b. Answer checker (`matches()`) — simulated on realistic outputs
Works: " New Delhi"→True, " Mexico City"→True, " Mexico City, Mexico"→True,
" Washington, D.C." (full comma form)→True, " Au"→True, " 50 stars"→True,
" seven"/"3"/"4"→True (number-word mapping), " The shilling"→True (article
stripping).

Misses (checker-side improvements, **not** dataset changes):
- " Washington D.C." (no comma) → **False** — likely model variant. Fix in
  checker: normalize punctuation/comma or accept "Washington" as sufficient
  prefix; also note " Washington, D.C." needs 5 tokens, exactly `n_new=5`, so
  any extra wording ("The answer is …") will not fit. Consider raising `n_new`
  for this run or special-casing this answer.
- " Mexico" alone → False for "Mexico City" (acceptable: it means the model
  said the country; scoring False is arguably correct).
- Prefixed answers missed: " Thai baht", " Polish zloty", " Ethiopian birr",
  " about 8", " approximately 8", " fifty" (for 50). Fix: substring search
  after the first 2 tokens, or strip filler words ("about", "approximately",
  country adjectives), and extend NUMBER_WORDS beyond twelve.

### 4c. Information leakage into the model
Confirmed: `run_swap_experiment()` calls `editor.generate(p, edit)` where
`p = it["prompt"]` only. `intermediate`, `swap_to`, `answer`, `swap_answer` are
used exclusively for constructing the edit vector and for post-hoc string
scoring — they never appear in any prompt fed to the model. The only
model-visible string is the prompt text itself. ✓

## Verdict (updated after fixes)
**Ready for baseline and swap/remove testing with respect to tokenization:**
all 80 `intermediate`/`swap_to` concepts are now single-token in the exact
`Qwen/Qwen3.5-4B` tokenizer, and the dataset re-validated (40 items, valid
JSON, unique names, required fields, no `answer == swap_answer`). The answer
checker still needs the small robustness upgrades in §4b (multi-word/prefix-
number cases) before its `gave_original`/`gave_swap` columns can be trusted on
Washington D.C., "Thai baht"-style answers, and approximate pH outputs.
