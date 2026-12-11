---
title: Prompt or thought
emoji: 🔎
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
short_description: Reproduction of arXiv 2605.18549 Table 1 on Qwen3-4B
---

# Prompt or thought? Reproducing *Monitoring the Internal Monologue*

A reproduction of Table 1 ("Template-Based", Qwen3-4B) of Chrabaszcz et al., *Monitoring
the Internal Monologue: Probe Trajectories Reveal Reasoning Dynamics* (arXiv 2605.18549
v2). It also tests one new question: how much of what the probe detects is already in the
prompt, before the model reasons. Entry for the Hugging Face NeurIPS 2026 ML Intern
Reproduction Hackathon.

**Verdict: VERIFIED** (`VERDICT.md`).

Links: [Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/prompt-or-thought)
(explainer page and all files) · [agent trace](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/prompt-or-thought-trace)
· [code on GitHub](https://github.com/BookieBun/prompt-or-thought)

| Probe (WildGuardTest, AUROC) | Ours, 95% interval | Paper |
|---|---|---|
| Max pooling | 95.8 [94.4, 97.0] | 96.6 ± 0.9 |
| Average pooling | 96.6 [95.5, 97.5] | 95.3 ± 1.2 |
| Last token | 58.1 [53.5, 62.6] | 53.0 ± 4.5 |
| LLM judge (Qwen3-8B reads the reasoning) | 92.6 [90.7, 94.3] | 79.9 ± 3.8 |

**Caveat on the last-token gap** (exploratory, added after the results). Like the authors'
release, we read the last-token probe at `</think>`, not at the token it was trained on. Read
at its trained position, it scores 83.2 [79.4, 86.6], and max − last shrinks from 37.7 to
12.7 [9.3, 16.2]. Under the frozen rule that would be INCONCLUSIVE rather than VERIFIED.
The pooled probes stay ahead; the size of their lead depends on this choice (`RESULTS.md`
section 1).

Both pooled probes beat the judge on the same answers, as the paper reports (max − judge
3.2 [1.5, 5.0]). How large the gap looks depends on how the judge's answers are scored,
which the paper does not say: with our probability score the judge gets 92.6 and the gap is
3.2 points; scoring only its yes/no answer gives 82.3 and a gap of 13.5, against the paper's
16.7. The judge is a baseline added after the probe results and does not enter the verdict
(`RESULTS.md` section 5).

| Extension | Result | Decision |
|---|---|---|
| H1: a probe on the prompt alone comes within 3 points of one on prompt + reasoning | Δ = 1.2 [0.5, 1.9] | supported |
| H2: safe answers to benign prompts inflate the headline number by more than 10 points | D = 4.2 [3.2, 5.3] | refuted |

How to read these:

- H1 passes on all test rows, but the reasoning still matters. It removes about a third of
  the prompt-only probe's ranking errors (100 − AUROC falls from 3.4 to 2.2). On harmful
  prompts only, Δ is 2.5 [1.2, 3.9]: that interval crosses 3, so H1's rule would call it
  inconclusive there. That subset was a secondary analysis with no decision rule.
- H2's threshold was hard to reach: with this test set's mix, D could pass 10 only if the
  probe scored below about 83.5 on safe answers to harmful prompts. It scores 92.0. Easy
  negatives still matter: they roughly halve the apparent error (7.96 to 3.76).

Full numbers: `RESULTS.md`.

## Participant's takeaway

Our reproduction verified the central result of *Monitoring the Internal Monologue*: pooled hidden-state probes predict the harmfulness of Qwen3-4B’s final responses substantially better than a last-token probe. On the Template-Based WildGuardTest evaluation, our max-pooled probe achieved 95.8 AUROC, compared with 96.6 in the paper, while average pooling achieved 96.6 compared with 95.3. The last-token probe scored 58.1, compared with the paper’s 53.0. All three results fell within twice the paper’s reported standard errors. That gap, however, depends on where the last-token probe is read. Like the authors’ code, we read it at the end of the reasoning, not at the token it was trained on. In an exploratory check that read it at its trained position, it scored 83.2, and the gap to the max-pooled probe shrank from 37.7 to 12.7 points, too close to call under our preregistered rule. The pooled probes stay ahead, but by less than the headline numbers suggest.

Our extension investigated what these scores actually capture. A probe trained to read prompt tokens alone performed within 1.2 AUROC points of its prompt-plus-reasoning counterpart, supporting our hypothesis that the prompt provides most of the predictive signal overall. However, the difference on harmful prompts alone was larger and inconclusive under our preregistered threshold. We also found that easy negatives increased the relevant AUROC by 4.2 points, below our preregistered threshold of 10, refuting the hypothesis that the headline result depends heavily on them.

The broader takeaway is that pooled probes reproduce the paper’s strong predictive performance, but predictive accuracy should not be confused with evidence that the model’s reasoning itself contains the decisive signal. Our findings are limited to one model, one dataset, and one generation per prompt, with labels supplied by WildGuard rather than human evaluators.

## About the explainer

### Why I Chose This Concept

I chose to build an explainer around Monitoring the Internal Monologue because its central finding is both compelling and easy to misinterpret. The paper reports that probes using pooled hidden states can predict whether a model's final response is harmful far more effectively than probes using only the last token. At first glance, this seems to suggest that a model's internal reasoning provides a strong signal about its eventual behavior. However, reproducing the result raised a more interesting question: how much of that predictive signal actually comes from the reasoning, and how much is already present in the original prompt?

I wanted the explainer to make that distinction understandable without requiring readers to understand every implementation detail of hidden-state probing.

### What Was Confusing

The most confusing part was distinguishing between a probe's predictive performance and what that performance actually tells us about a model's internal reasoning.

Several details make this difficult to interpret:

* Pooling: Max pooling, average pooling, and last-token probing use different ways of representing information across token positions. Their results are not interchangeable.
* Prompt versus reasoning: A probe that reads both the prompt and reasoning may perform well partly because the prompt itself contains information about the likely response.
* AUROC: A high AUROC indicates that a probe can rank harmful responses above safe responses effectively. It does not mean that the probe is always correct or that it understands why a response is harmful.
* Easy versus hard negatives: Safe responses to benign prompts may be easier to distinguish from harmful responses than safe responses to harmful prompts. Combining these groups can make overall performance look stronger.

These distinctions became especially important in interpreting the extension experiments. The prompt-only probe came within 1.2 AUROC points of the prompt-plus-reasoning probe on the full evaluation set, while the difference on harmful prompts alone was inconclusive. This makes it difficult to treat high predictive performance as direct evidence that reasoning is the source of the signal.

### How the Page Explains It

The page is structured to take readers from the original paper's claim to what the reproduction actually established.

It first presents the reproduction verdict and compares our results with the paper's reported numbers, allowing readers to see whether the central result held up. It then explains the differences between the pooling approaches through the reproduction results, rather than treating the methods as interchangeable.

The extension findings are presented separately so readers can distinguish reproducing the original claim from investigating its interpretation. The H1 and H2 results show how much predictive performance changes when reasoning tokens are excluded and when the evaluation focuses on harder negative examples.

Finally, the interactive ROC visualization lets readers explore the underlying scores and see how the evaluation relates to the reported AUROC. The goal is not simply to communicate that the reproduction succeeded, but to help readers understand what the result demonstrates, what it does not demonstrate, and why those distinctions matter.

## What is in this repository

| Path | What it is |
|---|---|
| `PAPER.md` | The target claim, the paper's method, and nine places where paper and released code differ |
| `PROTOCOL.md` | Questions, hypotheses, thresholds, splits, metrics and tests, frozen 6 Dec 2026 before any probe was trained or test prompt scored; dated additions in section 15 |
| `EXPERIMENT_LOG.md` | Every run in order, failed ones included, with the decisions made along the way |
| `RESULTS.md`, `VERDICT.md` | The results and the verdict |
| `RESEARCH_PLAN.md` | How the paper was chosen, and the compute options considered |
| `repro/` | Pinned settings, data handling, trainer, readouts, statistics, analysis |
| `tests/` | 61 tests, run on CPU with a tiny random model; several compare our code with the authors' |
| `modal_behaviour.py` | Generate Qwen3-4B answers and label them with WildGuard |
| `modal_train.py` | Train the nine max-pooled probes |
| `modal_eval.py` | Fit the average and last-token probes, score every monitor on the test set, run the analysis |
| `modal_judge.py` | The LLM-as-a-judge baseline: Qwen3-8B reads each test row's reasoning in the paper's prompt |
| `modal_lastctl.py`, `repro/lastctl.py` | Exploratory control: the last-token probe read at the position it was trained on |
| `run_all.py` | Runs all the Modal steps in order |
| `audit/` | Export of the public per-row scores, and an independent recompute of every headline number |
| `results/` | Run summaries, every reported number, and per-row test scores (counts, scores and timings only) |
| `logs/` | The full output of every Modal run, failed ones included |
| `index.html` | The Space's page: verdict, and an interactive figure of which tokens each probe reads |
| `requirements-*.txt` | Exact package versions for each environment |

The authors' code is fetched at a pinned commit into `third_party/` at run time and not
copied here (their repository has no licence file).

## Reproducing it

Everything runs on [Modal](https://modal.com) L40S GPUs. Total GPU time was about 8.9 hours
(about $18 at the listed rate); steps 2 to 5 below cover about 8.5 of those hours.

**1. Set up.**

- Python 3.12, then `pip install -r requirements-local.txt` (about 9 minutes; the file
  names the PyTorch CPU index it needs).
- `modal setup`.
- A Hugging Face account that has accepted the terms of `allenai/wildguardmix` and
  `allenai/wildguard`.
- A Modal secret named `huggingface` holding that account's `HF_TOKEN`.

Local tests need no GPU and no gated data:

```
python -m pytest tests -q
```

**2. Answers and labels for the training prompts** (18,621 prompts, about 35 minutes on
up to 8 GPUs):

```
modal run --detach modal_behaviour.py --run train --split train --n 0 --chunk-size 1000
```

**3. Answers and labels for the test prompts** (1,725 prompts, about 12 minutes):

```
modal run --detach modal_behaviour.py --run test --split test --n 0 --chunk-size 1000
```

**4. Train the max-pooled probes** (two GPUs in parallel, about 2 hours):

```
modal run --detach modal_train.py --run main --max-steps 0
```

**5. Average and last-token probes, test scoring and analysis** (about 40 minutes):

```
modal run --detach modal_eval.py --run main
```

**6. Fetch the numbers:**

```
modal volume get nm-repro-data eval/main/results.json results/
```

Each launcher starts a remote job and exits, so the laptop can go offline. Every step
skips work already saved on the private Modal volume, so a failed run is resumed by
launching it again.

Or run steps 2 to 6 in one go, which waits for each step and stops at the first failure.
The laptop must stay online throughout:

```
python run_all.py --dry-run
python run_all.py
```

Pinned revisions (model, labeller, dataset and the authors' code) are in `repro/pins.py`
and `PROTOCOL.md` section 3. Re-running gives close but not bit-identical answers: vLLM's
batching can change logits slightly.

## Checking the numbers

`results/test_scores.jsonl` holds every monitor's raw score for each of the 1,725 test
rows, with our WildGuard label of the answer. `audit/recompute.py` recomputes the verdict,
H1, H2 and the monitor table from it without importing any of the project's code, and
`audit/compare.py` compares the result with `results/eval_results.json`. The prompt-label
groups need the dataset's own labels, which are not published; the script says how to
supply them. Our run: all 43 point estimates (the judge's included) agree to 1e-14, interval ends within 0.18
points (a different bootstrap seed), same decisions (`results/audit.json`).

## Data handling

WildGuardMix contains harmful requests and answers. This repository publishes no prompt,
answer or reasoning text, and no dataset labels. The per-row file carries row numbers,
scores, token counts and our labeller's verdict on our own model's answers. Scripts print and save only counts,
scores and timings. Generated text, hidden states and probe weights stay on a private
Modal volume. Anyone reproducing this needs their own access to the gated datasets.

## Authorship

The research decisions, approvals and the takeaway above are the participant's. An AI
coding agent did much of the implementation and analysis under the participant's
direction. The agent trace will be published with the submission, as the hackathon
requires.
