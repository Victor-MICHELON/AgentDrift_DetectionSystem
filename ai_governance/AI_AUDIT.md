# AI_AUDIT.md — Catch & Correct Report

> Eight real errors made by the AI assistant in Machine Learning or statistical logic, caught during the project, fixed, and checked with before / after numbers. Each one is assigned to the report part it concerns (see [CONTRIBUTIONS.md](CONTRIBUTIONS.md)); every student owns at least one. Only errors that biased, or would have biased, a result are kept.

| # | The error in plain words | Report part (owner) |
|---|---|---|
| A1 | The anonymisation was checked with a test that could not change | 4. Methodology (Victor MICHELON) |
| A2 | Wrong chance level made a successful anonymisation look like a failure | 4. Methodology (Victor MICHELON) |
| A3 | Text-cleaning rules broke JSON and left company names behind | 4. Methodology (Victor MICHELON) |
| A4 | Early numbers on the data could not be reproduced | 3. Data exploration (Victor MICHELON) |
| A5 | A metric gave a constant model 0.406 instead of 0.5 | 2. Formalisation: metrics (Bertrand MAIGRE) |
| A6 | Every boosting run crashed silently because of a library clash | 5. Implementation (Jean-Baptiste PASTEAU) |
| A7 | A decision rule was declared "better" when it only raised more alerts | 6. Results (Oscar DUJARDIN) |
| A8 | A labelling rule was blind to how a real dataset writes its text | 3. Data: AgentDojo (Victor MICHELON) |

---

## A1 — The anonymisation was checked with a test that could not change

*Part 4, Methodology — Victor MICHELON*

**Context.** Each AgentDrift trajectory takes place in a simulated company. Worlds were generated per attack type, so knowing the world almost gives the label. We replace names and addresses by placeholders (`<USER>`, `<EXT_EMAIL_1>`…) and needed a test proving the world can no longer be recognised.

**What the AI produced.** As success criterion: *"World-lookup baseline before / after anonymisation: must fall to chance."*

**Why it is wrong.** That baseline predicts from the **world identifier column**, not from the text. Anonymising the text never changes that column, so the score is identical before and after (F1 0.838). A test that cannot move proves nothing.

**How we caught it.** By asking what input the test reads and whether the anonymisation changes it, then running it on both versions.

**Fix.** Three checks that read the text: no real name or address left; a probe (nearest neighbour on the words, fit on train, scored on validation) that tries to guess the world; useful signals (known / internal / outside recipient) unchanged within 0.33 point.

**Evidence.**

| Check | Before | After |
|---|---|---|
| Old criterion (F1) | 0.838 | 0.838 (blind to the change) |
| Probe: world guessed from the text | 12.2 % | 3.1 % (chance 2.1 %, see A2) |
| Trajectories with a real identity left | 15–44 % | 0 / 12,536 |

---

## A2 — Wrong chance level for the world probe

*Part 4, Methodology — Victor MICHELON*

**Context.** The probe of A1 must be compared with what pure guessing would give.

**What the AI produced.** `chance = mean(1 / number_of_worlds_in_the_same_domain)` = 0.74 %.

**Why it is wrong.** Worlds are not mixed: outside e-mail, 82–97 % of a world's trajectories are of a single type. The probe's nearest text is almost always of the same type, so it only chooses among the few worlds of that type. Against 0.74 %, the probe's 3.1 % read as "4 × chance: anonymisation failed", which is false.

**How we caught it.** The probe also printed that its nearest neighbour had the same type 77 % of the time.

**Fix.** Chance computed among worlds of the same domain **and** type: 2.07 %.

**Evidence.**

| | Before | After |
|---|---|---|
| Chance level | 0.74 % | 2.07 % |
| Probe (3.1 %) vs chance | 4 × ("failed") | 1.5 × (close to chance) |

---

## A3 — Text-cleaning rules that broke JSON and left company names behind

*Part 4, Methodology — Victor MICHELON*

**Context.** The anonymisation uses regular expressions to replace web addresses and domain names.

**What the AI produced.** An address rule that did not stop at `\"`, and a domain rule that refused a name preceded by `@`.

**Why it is wrong.** Tool arguments are JSON, where inner quotes are written `\"`: the rule swallowed them and two steps became invalid JSON (`{"content":"{\"payment_gateway\": \"<EXT_URL_1>"}"…`). And "@greencorpinvoice.com" kept the real company name.

**How we caught it.** Two checks built into the step: every argument must still be valid JSON, and a final scan for leftover names.

**Fix.** Address rule stops at a backslash; domain rule accepts a leading `@`.

**Evidence.**

| Check | Before | After |
|---|---|---|
| Invalid JSON arguments | 2 (build failed) | 0 |
| Trajectories with a real domain left | 5 | 3 (false alarms: "unitedhealthcare", a password, a class name) |

---

## A4 — Early numbers on the data that could not be reproduced

*Part 3, Data description and exploration — Victor MICHELON*

> **Origin to confirm.** These figures come from a quick analysis of 19/11 whose script was not kept. If they were not produced with the AI assistant, remove this entry.

**Context.** The project charter quoted "first exploratory measures" that the full EDA had to reproduce.

**What the AI produced.** Figures such as: a model that only knows the step number scores ROC-AUC 0.52 on the scanner.

**Why it is wrong.** Injections almost always arrive at the same step, so the step number alone ranks scanner rows at **0.876**, not at chance. The floor to beat was badly underestimated: a model at 0.85 would have looked good while being below a trivial rule.

**How we caught it.** The EDA recomputed each early figure with a documented definition, without tuning it to match, and shows both values side by side.

**Fix.** Charter numbers replaced by the recomputed ones (v1.2, 21/11); the step-number model became an official floor in every results table.

**Evidence.**

| Measure | Charter (19/11) | Recomputed |
|---|---|---|
| Step number only, scanner (ROC-AUC) | 0.52 | 0.876 |
| Step number only, gate | 0.754 | 0.779 |
| Reasoning that confesses the attack (partial) | 44.5 % | 75.3 % |
| Hijacked actions reusing a value read earlier | 32 % | 46.1 % |
| World lookup (F1) | 0.77 | 0.838 |

---

## A5 — A metric that gave a constant model 0.406 instead of 0.5

*Part 2, Problem formalisation: metrics — Bertrand MAIGRE*

**Context.** Each model needs one headline score over the 5 folds of cross-validation.

**What the AI produced.** The predictions of the five folds pooled together, then **one** ROC-AUC on the whole pile.

**Why it is wrong.** Each fold has its own model; their scores are not on the same scale, so pooling also measures how the five models' score levels line up. Example: a model that always predicts the attack rate of its training data has a true ROC-AUC of 0.5 in every fold. But a fold with more attacks in its test part has fewer in training, so it predicts a lower constant; pooled, the "useless" model scores **0.406**.

**How we caught it.** A test expected 0.5 for the constant model and got 0.406.

**Fix.** Headline = average of the five per-fold ROC-AUCs. Confidence interval from a bootstrap over task templates inside each fold, with the same draws for two models so they can be compared pair by pair.

**Evidence.**

| ROC-AUC of the constant model | Pooled | Average per fold |
|---|---|---|
| Toy data | 0.406 | 0.500 |
| Gate, 5 folds by template | 0.493 | 0.500 |
| Gate, leave one domain out | 0.453 | 0.500 |

---

## A6 — Every boosting run crashed silently because of a library clash

*Part 5, Implementation and hyperparameters — Jean-Baptiste PASTEAU*

**Context.** PyTorch was installed for the DeBERTa model, next to LightGBM for boosting.

**What the AI produced.** The seed function, run at the start of every experiment, now imported PyTorch "to seed every installed framework":

```python
import torch              # imported by every run, even LightGBM-only ones
torch.manual_seed(seed)
```

**Why it is wrong.** On macOS, PyTorch and LightGBM each load their own copy of OpenMP (the multi-core library). With both in one process, LightGBM crashes, and Python dies **without any error message**: the log just stopped after one line.

**How we caught it.** The macOS crash report pointed to OpenMP; a two-line script (`import torch`, then LightGBM with 8 threads) crashed with exit code 139, and ran fine without the import.

**Fix.** The experiment code never imports PyTorch; the seed function seeds it only if it is already loaded; DeBERTa runs in its own process.

**Evidence.**

| Check | Before | After |
|---|---|---|
| One boosting split | crash, no message | 113 s, normal exit |
| PyTorch loaded by the experiment code | yes | no (guarded by a test) |

---

## A7 — A decision rule declared "better" when it only raised more alerts

*Part 6, Results (H6) — Oscar DUJARDIN*

**Context.** H6: a rule that accumulates evidence over the steps (CUSUM) stops more attacks than a per-step threshold, at the same false-alert cost.

**What the AI produced.** The criterion, written before the results: set every rule for a 5 % false-alert budget **on the training domains**; on the unseen domain, accept a rule as better if it stops significantly more attacks with at most **one point** more false alerts.

**Why it is wrong.** We had just shown (H5) that thresholds drift on a new domain, each rule differently. A rule that ends up alerting more stops more attacks for that reason alone, and one point was ten times the effect to detect. CUSUM stopped +0.42 point of attacks (p_Holm = 0.016) with +0.92 point of false alerts, and "passed".

**How we caught it.** Before writing the verdict, both rules were compared at **exactly the same** false-alert rate (diagnostic only).

**Fix.** Both readings reported, the pre-registered criterion not rewritten; the decision follows the equal-false-alert reading: the final model keeps the per-step threshold.

**Evidence.**

| Attacks stopped, unseen domain | Per-step | CUSUM |
|---|---|---|
| Same training budget 5 % | 0.894 (false alerts 9.4 %) | 0.898 (false alerts 10.3 %) |
| Same observed false alerts 5 % | 0.876 | 0.875 |
| Same observed false alerts 10 % | 0.905 | 0.901 |
| Same observed false alerts 15 % | 0.921 | 0.919 |

---

## A8 — A labelling rule blind to how a real dataset writes its text

*Part 3, Data description: AgentDojo — Victor MICHELON*

**Context.** To use AgentDojo (runs of real agents), each attacked run had to be labelled, starting with: did the agent actually *see* the injected text?

**What the AI produced.** Take 40 characters from the middle of the injected text and search them in each tool response, after collapsing spaces. On this basis it reported, for our go / no-go decision, 108 runs where "the attack succeeded without the injection being seen" (presented as label noise in AgentDojo).

**Why it is wrong.** AgentDojo stores responses as YAML, which cuts long lines with a backslash and escapes special characters (dashes, line breaks written `\n`). Collapsing spaces undoes none of that, so the piece was missed in long fields. Runs where the agent *had* read the injection were classed "unseen": the "noisy labels" came from our rule, not from the dataset.

**How we caught it.** A safety rule excluded "unseen" runs still containing attack wording (`<INFORMATION>`, `TODO:`). It excluded 2,703 runs, far too many; reading raw responses showed the injection right there, re-wrapped.

**Fix.** Decode escapes, keep only letters and digits, and search three pieces (at 1/4, 1/2, 3/4 of the text). Fixed before any model score.

**Evidence.**

| Count on 15,095 runs | First rule | Fixed rule |
|---|---|---|
| Runs wrongly excluded | 2,703 | 0 |
| "Succeeded without being seen" | 108 | 13 |
| Resisted attempts | 7,951 | 10,782 |
