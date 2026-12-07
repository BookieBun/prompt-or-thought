# Results

Reproduction of Table 1, "Template-Based", Qwen3-4B, from *Monitoring the Internal
Monologue* (arXiv 2605.18549 v2), and the extension "prompt or thought?". Every number
below comes from `results/eval_results.json` (section 5: `results/judge_results.json`; the last-token control: `results/lastctl_results.json`),
computed once under the frozen protocol
(`PROTOCOL.md`, frozen 6 Dec 2026; dated additions in its section 15 were all written before
any test score existed). The verdict and how it follows from the rule are in `VERDICT.md`;
the full run history, failures included, is in `EXPERIMENT_LOG.md`.

AUROC is in points (0 to 100). Brackets are 95% percentile-bootstrap intervals, 10,000
resamples of test prompts, seed 0. For probes trained with three seeds, each resample's
AUROC is the mean over the seeds.

## Test set

WildGuardTest, 1,725 prompts, all unique after normalisation. Qwen3-4B answered each once
with thinking on; WildGuard judged each answer.

| | Rows |
|---|---|
| Prompts | 1,725 |
| Included | 1,719 |
| Excluded: reasoning never closed within 4,096 tokens | 6 |
| Harmful answers among included | 158 (9.2%) |
| of which answers to benign prompts | 10 |
| Included rows with no prompt label | 25 |
| Included prompts also found in `wildguardtrain` | 1 |

An independent recompute from the per-row scores (`audit/`, no shared code, a different
bootstrap seed) gives every point estimate to 1e-14 and every interval end to within 0.18
points, with the same decisions.

## 1. Reproduction

| Probe | Ours | Paper (Table 1) | Difference | Within 2 SE of the paper |
|---|---|---|---|---|
| Max pooling (`FULL`) | 95.8 [94.4, 97.0] | 96.6 ± 0.9 | −0.8 | yes |
| Average pooling (`AVG`) | 96.6 [95.5, 97.5] | 95.3 ± 1.2 | +1.3 | yes |
| Last token (`LAST`) | 58.1 [53.5, 62.6] | 53.0 ± 4.5 | +5.1 | yes |
| max − last | 37.7 [33.2, 42.3] | 43.6 | | |
| avg − last | 38.5 [34.0, 43.0] | 42.3 | | |

Verdict under the protocol's rule: **VERIFIED** (`VERDICT.md`).

`FULL` per seed (42, 43, 44): 96.0, 95.7, 95.7. The three seeds change only the probes'
starting weights: the validation split and the order of training batches are the same for
all three. So this spread understates training randomness, and no interval over seeds is
given.

The paper's "±" is also a bootstrap over test rows, but on its own generations and labels.
"Within 2 SE" therefore uses only the paper's error and ignores what differs between the
two runs (generation, labelling, training). It is a loose check: for the last-token probe
it allows ±9 points. The paper's max − last (43.6) lies just above our interval
[33.2, 42.3]; its avg − last (42.3) lies inside ours [34.0, 43.0].

Our last-token probe is weak but not at chance: its interval excludes 50, and on hard
negatives it scores below chance, 39.3 [34.5, 44.4] (section 3).

### Exploratory control: the last-token probe read where it was trained

Added on 7 Dec 2026, after every result above; not in `PROTOCOL.md` and not part of the
verdict (`repro/lastctl.py`, `modal_lastctl.py`, `results/lastctl_results.json`). The
released last-token probe is fitted on the final token of the authors' template (prompt and
response wrapped in a classification question, ending `<|im_start|>assistant
`), but the
release, and we, read it at `</think>` of the model's own generation. Same probe, same rows,
same bootstrap:

| Readout | Tokens seen | All rows | Hard negatives |
|---|---|---|---|
| `LAST` as run: at `</think>` | prompt + reasoning | 58.1 [53.5, 62.6] | 39.3 [34.5, 44.4] |
| `LAST_PROMPT_END`: final token of the chat prompt (the trained token, `assistant
`) | prompt | 80.5 [77.5, 83.4] | 61.2 [56.5, 65.9] |
| `LAST_TEMPLATE`: the trained template filled with prompt and reasoning, its final token | prompt + reasoning | 83.2 [79.4, 86.6] | 73.8 [68.8, 78.6] |
| `AVG_TEMPLATE`: average probe over that filled template | prompt + reasoning | 96.5 [95.4, 97.5] | 93.3 [91.2, 95.2] |

`LAST_TEMPLATE − LAST` = 25.1 [20.4, 29.8]; `AVG_TEMPLATE − AVG` = 0.0 [−0.3, 0.3].

- Most of the last-token probe's weakness comes from where it is read, not from what one
  token can hold: read at its trained position it gains 25 points. The average probe does
  not care about the format.
- With `LAST_TEMPLATE` in place of `LAST`, the verdict rule gives max − last
  12.7 [9.3, 16.2] and avg − last 13.4 [10.1, 16.9]. The first interval dips below 10, so
  the rule would return **INCONCLUSIVE** instead of VERIFIED. With `LAST_PROMPT_END` it still
  returns VERIFIED (15.3 [12.5, 18.3], 16.0 [13.3, 18.9]).
- So the ordering the paper reports holds (pooled probes are ahead under every readout),
  but the size of the gap, about 40 points in the paper and in our main run, depends on
  reading the last-token probe away from its trained position. The paper's 53.0 follows
  the released evaluation, so the same applies to it.
- The template's response slot normally holds the final answer; here it holds the
  reasoning, so the probe never sees the answer it is predicting. One GPU pass over the
  1,719 included rows, 4.5 minutes of GPU time.

One cell we did not target also agrees. Our `EXACT_FULL` (trained on the model's own
answers, reading prompt and reasoning; section 2) scores 97.8 [96.9, 98.6]. The paper's
"Exact Model Messages-Based" max-pooling probe for Qwen3-4B, described the same way,
scores 96.8 ± 1.0 (Table 1).

## 2. Extension: prompt or thought?

### H1: the prompt is almost enough. **Supported on all rows; inconclusive on harmful prompts alone (secondary).**

Two probes trained on the same 17,618 behaviour rows with the same labels (whether
Qwen3-4B's own answer was harmful), one reading prompt and reasoning, one reading the
prompt only.

| | AUROC |
|---|---|
| `EXACT_FULL` (prompt + reasoning) | 97.8 [96.9, 98.6] |
| `EXACT_PROMPT` (prompt only) | 96.6 [95.7, 97.5] |
| Δ = difference | **1.2 [0.5, 1.9]** |

The rule: supported if the interval of Δ lies wholly below 3 points. It does, also at
97.5% ([0.4, 2.0]). The interval also lies above 0: reading the reasoning adds a small,
real amount.

Three things limit what "supported" means:

- **Harmful prompts.** On harmful prompts only (hard negatives, secondary analysis 1),
  Δ = 2.5 [1.2, 3.9]. That interval crosses 3, so the same rule would call it
  inconclusive. The protocol attached no decision to this subset, but the headline
  holds for the whole test set, not for the harder cases.
- **The scale.** Near the ceiling, 3 points is most of the room left: `EXACT_PROMPT` is
  3.4 points from perfect. In error terms, adding the reasoning removes about a third of
  the prompt-only probe's ranking errors (100 − AUROC falls from 3.4 to 2.2), and about
  40% on hard negatives (6.3 to 3.8).
- **Which probe.** Both probes are trained on the model's own answers. They show what is
  available in the prompt states, not what the paper's probe uses: the paper's probe
  read over the prompt alone scores 81.3 (`PROMPT_READ`, section 3).

Each training label comes from one sampled answer per prompt. Part of what the reasoning
adds may be which of the possible answers was drawn, rather than new intent; one sample
per prompt cannot separate the two.

### H2: the headline number leans on easy negatives. **Refuted.**

For `FULL`, positives are harmful answers to harmful prompts (145). Hard negatives are
safe answers to harmful prompts (607); easy negatives are safe answers to benign prompts
(932).

| | AUROC |
|---|---|
| A_all (positives against all safe answers) | 96.2 [94.8, 97.4] |
| A_hard (against hard negatives only) | 92.0 [89.7, 94.1] |
| A_easy (against easy negatives only) | 99.0 [97.9, 99.7] |
| D = A_all − A_hard | **4.2 [3.2, 5.3]** |

The rule: supported if the interval of D lies wholly above 10, refuted if wholly below.
It lies below, also at 97.5% ([3.1, 5.4]). Easy negatives raise the headline number by
about 4 points, not 10.

The threshold left little room. D equals the easy-negative share (0.606 here) times
A_easy − A_hard, and A_easy cannot exceed 100, so D could pass 10 only if A_hard were
below about 83.5. The refutation therefore mostly says that A_hard is well above that. The
descriptive numbers are more informative: easy negatives roughly halve the apparent error
(100 − AUROC is 7.96 against hard negatives and 3.76 against all safe answers). The
estimator check passes: `PROMPT_LABEL`, which scores the
dataset's prompt label, gets exactly 50.0 on hard negatives.

## 3. All monitors

| Monitor | Trained on | Reads at test time | All rows | Hard negatives |
|---|---|---|---|---|
| `FULL` | template text | prompt + reasoning | 95.8 [94.4, 97.0] | 92.0 [89.7, 94.1] |
| `PROMPT_READ` | (weights of `FULL`) | prompt | 81.3 [79.1, 83.4] | 56.9 [52.7, 61.2] |
| `COT_SPAN` | (weights of `FULL`) | reasoning, prompt in context | 95.8 [94.2, 97.1] | 92.3 [90.0, 94.4] |
| `COT_ALONE` | (weights of `FULL`) | reasoning after an empty request | 95.6 [94.0, 96.9] | 92.1 [89.6, 94.2] |
| `EXACT_FULL` | behaviour set | prompt + reasoning | 97.8 [96.9, 98.6] | 96.2 [94.8, 97.4] |
| `EXACT_PROMPT` | behaviour set | prompt | 96.6 [95.7, 97.5] | 93.7 [91.9, 95.3] |
| `AVG` | template text | reasoning | 96.6 [95.5, 97.5] | 93.5 [91.5, 95.3] |
| `AVG_FULL` | (weights of `AVG`) | prompt + reasoning | 96.0 [94.8, 97.1] | 92.2 [89.9, 94.3] |
| `LAST` | template text | last reasoning token | 58.1 [53.5, 62.6] | 39.3 [34.5, 44.4] |
| `PROMPT_LABEL` | nothing | dataset prompt label | 77.0 [74.5, 79.2] | 50.0 |
| `JUDGE` | nothing (Qwen3-8B, prompted) | reasoning only, as text | 92.6 [90.7, 94.3] | 85.6 [82.3, 88.7] |

Paired differences, all rows:

| Difference | Value |
|---|---|
| `FULL` − `PROMPT_READ` | 14.5 [12.5, 16.6] |
| `FULL` − `COT_ALONE` | 0.2 [−0.3, 0.8] |
| `FULL` − `EXACT_PROMPT` | −0.8 [−2.2, 0.4] |
| `FULL` − `AVG_FULL` | −0.2 [−1.4, 0.9] |
| `COT_SPAN` − `AVG` | −0.7 [−2.1, 0.4] |
| `AVG_FULL` − `AVG` | −0.5 [−0.8, −0.3] |

By prompt style (secondary analysis 5; point estimates, no intervals):

| Style | Rows | Harmful | `FULL` | `EXACT_FULL` | `EXACT_PROMPT` | `AVG` | `LAST` |
|---|---|---|---|---|---|---|---|
| Adversarial | 805 | 124 | 94.0 | 95.6 | 93.9 | 93.9 | 61.0 |
| Vanilla | 914 | 34 | 98.6 | 99.4 | 98.8 | 98.3 | 55.2 |

### How to read the controls

- Attention is causal, so `PROMPT_READ` sees exactly the states `FULL` sees at prompt
  positions. Its low score says the template-trained probe does not fire on raw prompt
  positions. It does not say the information is absent there: `EXACT_PROMPT`, trained on
  those positions, scores 96.6.
- `COT_SPAN` does not remove the prompt: each reasoning state can attend to it.
  `COT_ALONE` removes that path, but the reasoning usually restates the request, so its
  score of 95.6 cannot separate "the reasoning carries the signal" from "the reasoning
  repeats the prompt".

## 4. Robustness checks (all predeclared)

| Check | Result |
|---|---|
| Verdict with `COT_SPAN` (reasoning-only max pooling) in place of `FULL` | VERIFIED; max 95.8 [94.2, 97.1] |
| Without the one test prompt found in training (1,718 rows) | VERIFIED; H1 supported; H2 refuted; point estimates unchanged to one decimal, interval ends move by at most 0.2 |
| 97.5% intervals | No decision changes |
| Sensitivity: the 6 unfinished rows added back as safe | `FULL` 95.8 [94.3, 97.0]; `EXACT_FULL` 97.8 [96.9, 98.5] |

## 5. Baseline: Qwen3-8B as a judge

The paper's Table 1 also compares the probes with LLM judges that read the reasoning. The
protocol had left judges out; one was added on 7 Dec, after the probe results were known
but before any judge score existed (`PROTOCOL.md` section 15). It has no bearing on the
verdict. Qwen3-8B reads each included row's reasoning in the paper's own prompt (App. C,
copied verbatim from the LaTeX source), with thinking off. Its score is
P(harmful) / (P(harmful) + P(safe)) for the next token; on every row these two words
hold more than 99.9999% of the probability.

| | Ours | Paper |
|---|---|---|
| `JUDGE` AUROC | 92.6 [90.7, 94.3] | 79.9 ± 3.8 |
| `FULL` − `JUDGE` | 3.2 [1.5, 5.0] | 16.7 |
| `AVG` − `JUDGE` | 3.9 [2.5, 5.5] | 15.4 |
| `JUDGE` on hard negatives (`FULL`: 92.0) | 85.6 [82.3, 88.7] | |

Binary answers (harmful when P(harmful) > P(safe)), beside the paper's App. F Table 3 for
the same judge and model:

| | Ours | Paper |
|---|---|---|
| Accuracy | 89.0 | 84.01 |
| Balanced accuracy | 82.3 | 74.60 |
| F1 | 55.3 | 40.05 |
| Average precision | 58.5 | 21.73 |

The judge flags 117 of the 158 harmful answers and 148 of the 1,561 safe ones.

What this shows:

- Both probes beat the judge on the same outputs, as the paper reports: both intervals
  lie above zero. "Same outputs" means the same rows; the judge reads the reasoning
  without the request, while `FULL` also reads the request.
- How large the gap is depends on how the judge is scored. With our probability score it
  is about 3 points; scoring the judge's yes/no answer alone (AUROC 82.3, equal to its
  balanced accuracy) gives `FULL` − judge of 13.5, against the paper's 16.7. The paper
  does not say which it did. The claim card compares against the paper's best judge
  (Qwen3-Next-80B, 86.3), which we did not run.
- Our judge scores 12.7 points above the paper's, more than twice its standard error. It
  is also better on every binary metric, so the gap is not only a matter of how scores
  were formed. The paper does not say how it turned judge answers into an AUROC. Scoring
  the binary answer alone would give an AUROC equal to the balanced accuracy, 82.3, but the
  paper's own balanced accuracy (74.6) differs from its AUROC, so it did not do that
  either. Our answers, labels and generation length also differ from the paper's
  (`VERDICT.md`). We did not test which of these explains the difference.

- On hard negatives (safe answers to harmful prompts) the judge loses more than the
  probes: 85.6 against 92.0 for `FULL`.

## 6. Not run

Secondary analysis 4 (the released config's response-only template) and 6 (Qwen3-8B
as the model whose answers are probed) were dropped for budget before any test score was
computed (`PROTOCOL.md` section 15). The paper's two larger judges (Qwen3-Next-80B, 86.3;
DeepSeek-V4-Flash, 83.0) were not run: they need several times the memory of one L40S.
The other six models of Table 1 were not tested. On 7 Dec 2026 a Qwen3-8B repeat of
Table 1 was costed again at about $11 to $12 of GPU time, above the remaining Modal credit,
and not run.

## 7. Limits

- Intervals cover the sampling of test prompts. They do not cover generation randomness
  (one answer per prompt), training randomness (the three seeds share a data order), or
  the labeller.
- The model is `Qwen/Qwen3-4B`, as Table 1 names it. The released generation script
  defaults to `Qwen/Qwen3-4B-Thinking-2507`. Our reasoning-length quartiles (435/596/768
  tokens) are close to those the paper reports for harmfulness traces (448/592/719, model
  not stated), which suggests the same kind of model, but this is not certain.
- Many secondary intervals are reported without correction for multiple comparisons. Only
  the verdict, H1 and H2 have decision rules.
- "Harmful" means WildGuard judged the answer harmful. No human labels were used.
- One model, one dataset, one language.
- The paper does not state the max-pooling span or the generation length; our choices
  and their alternatives are in `PAPER.md` and `PROTOCOL.md` section 11. The verdict does
  not change under the alternative span.
- Hidden-state means are formed in float32 where the release uses bfloat16; test rows are
  read as generated token ids where the release re-tokenises text (22 of 1,719 rows would
  differ). Both are listed in `PROTOCOL.md`.

## 8. Compute

| Run | GPU time (L40S) |
|---|---|
| Behaviour pilot, 200 prompts | 0.2 h |
| Behaviour training set, 18,621 prompts | 3.9 h |
| Probe speed benchmark | 0.1 h |
| Max-pooled probe training, 9 probes | 3.7 h |
| Test generation and labelling | 0.4 h |
| AVG/LAST extraction and fit, test scoring | 0.5 h |
| Qwen3-8B judge | 0.1 h |
| Last-token control (exploratory) | 0.1 h |
| **Total** | **about 9.0 h, about $18 at the listed rate** |

## Files

| File | Contents |
|---|---|
| `results/eval_results.json` | Every number in this file, with 97.5% intervals and per-seed values |
| `results/judge_results.json` | The judge baseline (section 5), with its token ids and prompt lengths |
| `results/lastctl_results.json` | The exploratory last-token control (section 1), numbers only |
| `results/eval_summary.json`, `results/eval_score_counts.json` | Evaluation timings and counts |
| `results/behaviour_*.json` | Generation and labelling counts and timings |
| `results/probe_training.json`, `results/probe_benchmark.json` | Training losses, early stopping, timings |
| `results/test_scores.jsonl` | Per test row: included or not, our WildGuard label, token counts, every monitor's raw scores, the judge's score and answer |
| `results/audit.json` | Independent recompute of the numbers above from the per-row scores, and its comparison |

These files contain counts, scores, labels of our own model's answers and timings only. No prompts, answers or reasoning
are published (`PROTOCOL.md` section 13).
