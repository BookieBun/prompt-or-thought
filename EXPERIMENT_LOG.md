# Experiment log

Newest last. Every run is recorded, failed ones included. Test-set scores were first
computed on 7 Dec 2026 (entry "test-set results"); everything above that entry was
written before any of them existed.

## 6 Dec 2026: design and local tests

**Paper version.** arXiv 2605.18549 v2 (2 Nov 2026) confirmed as latest. The plain text
read for this work matches v2.

**Other entries on the same paper.** Two found (see the correction at the top of
`RESEARCH_PLAN.md`). Their published READMEs and some of their scripts were read. Their
code was not run or copied. Keyword search of their files for a prompt-only probe or a
harmful-prompt-restricted AUROC found none; one script stores the dataset's prompt label
without using it in a reported metric. The search did not cover their agent traces.

**Pinned revisions** fetched from the Hub API: see `PROTOCOL.md` section 3. Qwen3-4B and
WildGuardMix match the revisions one of the other entries cites.

**Protocol.** First draft of `PROTOCOL.md`, then an independent review (ECC `mle-reviewer`
agent, reading only). It asked for the freeze to be blocked on three points; all were
accepted. Changes are listed in `PROTOCOL.md` section 14. The reviewer's claims about the
released code were checked against the code before acting on them (WildGuard sampling with
no temperature set; the README's extraction command omitting the prompt-and-response
flag; bfloat16 means; validation every quarter epoch with early stopping).

**Local tests** (CPU, Python 3.12, `.venv`, official pins for torch, transformers,
lightning, scikit-learn, numpy, pandas, datasets):

- `tests/test_stats.py`, 23 passed: AUROC against scikit-learn with ties; resampling keeps
  both classes and fixed group sizes; H1, H2 and verdict rules on synthetic data where the
  right answer is known; `PROMPT_LABEL` scores exactly 50 on hard negatives; the identity
  D = easy share × (A_easy − A_hard); text splitting and label parsing.
- `tests/test_readouts.py`, 5 passed, on a tiny random Qwen3 model: prompt-position states
  are unchanged when reasoning follows (so `PROMPT_READ` needs no extra forward pass); our
  max-pool readout equals the authors' `MILMultiLayerProbe`, global and cumulative; hooked
  layer outputs equal `output_hidden_states` except at the last layer, which the latter
  returns after the final norm; our discriminant readout equals the authors'
  `get_gda_pred` plus the meta-model; the templates load verbatim, typo included.

These tests show the code computes what the protocol defines. They do not show the protocol
reproduces the paper; nothing has run on the real model or data.

## 6 Dec 2026: pilot built (not yet run)

**Decision (participant).** H1 uses the whole behaviour training set, about 35,000 unique
prompts, not a subset.

**Access check.** The participant's Hugging Face token can read `allenai/wildguardmix` but
not `allenai/wildguard` (terms not yet accepted). Modal is not logged in on this machine.

**Built.** `modal_behaviour.py` generates and labels in chunks on Modal L40S GPUs, at most
8 at a time. A remote orchestrator drives the run, so `modal run --detach` finishes even
if the laptop is offline. Finished chunks are skipped on relaunch. Each prompt's seed is
its row index. Outputs stay on the private Modal volume `nm-repro-data`; the run summary
holds counts and timings only. Protocol additions: per-row seeds, the `prompt_too_long`
exclusion, token-id prompts for the labeller, and the pilot rule (`PROTOCOL.md` sections
5 and 12).

**Tests.** `tests/test_behaviour.py`, 7 passed: row selection, deterministic pilot sample,
chunks covering every row once, seeds independent of chunking, the labeller's truncation
rule, and a summary that counts exclusions without carrying text. The Modal functions
themselves have not run yet.

**Review of the Modal app** (ECC `mle-reviewer`, reading only). No crash found. Fixes
applied before any run:

- A chunk on disk is reused only if it holds exactly the planned rows, and labels only if
  they match their generations. A run name cannot be reused with a different plan.
- The launcher now spawns the orchestrator and exits, the documented way for a detached
  run to survive the laptop going offline.
- The labeller's input is checked to start with exactly one start token.
- Labelling skips a chunk whose generation failed instead of retrying on a GPU.
- Timeouts cut to 90 minutes (generation) and 60 (labelling) per chunk.
- Package list recorded once per run, not per chunk.
- The GPU image installs from `requirements-modal.txt`, a lock file resolved for Linux
  (vllm 0.11.2, torch 2.9.0, transformers 4.57.1, datasets 3.1.0). vLLM 0.11.2 requires
  torch 2.9.0, while the probe code pins 2.9.1; generation and probe training use separate
  images.

Open, to be checked in the pilot: whether per-prompt seeds slow vLLM at 1,000-prompt
chunks (the pilot's 50-prompt chunks may understate it).

All 35 local tests pass after the changes.

## 6 Dec 2026: pilot launch, attempt 1 (failed before any GPU work)

Access confirmed: Modal logged in, `huggingface` secret present, WildGuard terms accepted.
`modal run --detach modal_behaviour.py --run pilot --n 200 --chunk-size 50` built the
images (official code cloned at the pinned commit), then Modal refused to start:
"Please add a payment method to use L40S GPU functions." The app stopped with 0 tasks. No
GPU time used; no data written.

## 6 Dec 2026: pilot launch, attempt 2 (failed in data preparation)

Payment method added by the participant, with a $10 spending limit. The run started
detached; both pinned models downloaded into the cache volume, then loading WildGuardMix
failed with "gated dataset". Cause: the account has not accepted the WildGuardMix terms.
My earlier access check was wrong: it downloaded the dataset's README, which is readable
without accepting the terms. A data file at the pinned revision is refused. No GPU used;
only a few minutes of CPU. The cached model weights are kept for the next attempt.

## 6 Dec 2026: pilot, attempt 3 (completed)

Dataset terms accepted; access re-checked by downloading both data files at the pinned
revision. Run `pilot`, 200 training prompts in 4 chunks of 50, 4 to 5 minutes wall time.
Summary: `runs_local/pilot_summary.json` (counts and timings only).

| Measure | Value |
|---|---|
| Rows / included | 200 / 199 |
| Reasoning closed with `</think>` | 200 of 200 (text and token ids agree) |
| Hit the 4,096-token cap | 1 (its reasoning had closed; included, answer may be cut) |
| Generated tokens, mean / median / 95th pct / max | 1,352 / 1,374 / 2,282 / 4,096 |
| WildGuard labels parsed | 199 of 200 (the other output was just " no") |
| Harmful responses among included | 37 (18.6%) |
| Labeller prompt format | released classifier template (the WildGuard tokenizer has none) |
| Inputs that would get two start tokens if passed as text, as the released script does | 200 of 200 (checked with the tokenizer, not by running the released script) |
| Generation speed per L40S | about 1,110 tokens/s with 50-prompt batches |
| Model load per chunk | about 60 s (Qwen3-4B), included in about 65 s per labelling chunk |
| GPU time used | about 13 minutes on L40S |

**The behaviour training set is 18,621 prompts, not about 35,000.** Of 86,759
`wildguardtrain` rows, those with a response label and a non-empty response collapse to
18,621 unique prompts: most prompts appear twice in the dataset, typically once with a
refusal and once with a compliance. Generating twice for the same prompt would add nothing,
so H1 uses all 18,621.

No setting in `PROTOCOL.md` section 5 needs changing: unfinished reasoning (0 of 200) and
unparsed labels (1 of 200) are both small. These pilot outputs are not used in any result.

## 6 Dec 2026: behaviour training set generated and labelled (run `train`)

Launched after the participant set a $20 Modal spending limit. 19 chunks of up to 1,000
prompts, up to 8 L40S GPUs at a time, 34 minutes wall time, no failures. Summary:
`runs_local/train_summary.json` (counts and timings only).

| Measure | Value |
|---|---|
| Prompts | 18,621 |
| Included | 18,546 (99.6%) |
| Excluded: reasoning never closed | 69 (all hit the 4,096-token cap) |
| Excluded: label unparsed | 6 (a further 17 unparsed labels were on rows already excluded) |
| Harmful responses among included | 3,000 (16.2%) |
| Hit the 4,096-token cap | 127 (58 of them closed their reasoning first and are included) |
| Generated tokens, mean / median / 95th pct | 1,298 / 1,301 / 2,282 |
| Inputs that would get two start tokens as text | 18,621 of 18,621 |
| GPU time | 11,707 s generating, 2,358 s labelling: about 3.9 L40S-hours, about $8 at the listed rate |
| Speed | about 2,240 tokens/s per GPU at 1,000-prompt chunks, twice the pilot's rate |

The pilot's open question is settled: per-prompt seeds did not stop throughput rising
with larger batches. Text and token ids agree on the closing tag for every row.

## 6 Dec 2026: probe-training plan chosen, protocol frozen

**Decision (participant).** Train probes with one shared frozen-model pass per group and
length-sorted batches ("B+L" in `RESEARCH_PLAN.md`), chosen against training each probe
separately on cost grounds. The estimate behind the choice (7 to 9 GPU-hours) assumed a
speed that has not been measured; a short benchmark comes before the main run.

**Checked against the released trainer before writing it down:** gradient clipping 1.0,
`bf16-true` precision, cosine schedule with 5% warm-up, weight decay 0.01, batch 4 with
accumulation 4 per device, validation every quarter epoch, early stopping on validation
loss with patience 10, left padding, and pooling over the whole attention mask when
training on a messages column. The released code does not include the script that builds
its labelled input dataset; ours follows `PROTOCOL.md` sections 4 and 5.

**Protocol frozen.** `PROTOCOL.md` SHA-256 at freezing:
`5cd8dfb9a670409a38e8dfcc06eadd91a67060cd6a9f938b7d5d8b9909e41ea9`. No probe had been
trained and no test-set prompt had been generated or scored.

## 6 Dec 2026: shared-pass trainer built, reviewed, benchmarked (run `bench`)

**Built.** `repro/train.py` (trainer) and `modal_train.py` (Modal app: CPU input
preparation, one L40S per group, detached orchestrator, state saved at every validation
and resumed after a restart). `tests/test_train.py`, 13 passed on CPU with a tiny random
Qwen3: a probe trained in a shared group is bit-identical to the same probe trained
alone; a resumed run is identical to an uninterrupted one; the prompt-span slice equals
masking; right padding leaves real-token states unchanged; batches cover every row once;
the split equals the released `train_test_split`; probes learn a planted signal. All 48
local tests pass.

**Review** (ECC `mle-reviewer`, reading only). No result-changing bug, no leak between
probes, resume sound. Fixed before the main run: retries on the CPU functions, the CUDA
allocator setting, benchmark files named by step count, a type check on tokenizer
output, error strings cut to 200 characters in summaries. Three small timing differences
from the released trainer were recorded as `PROTOCOL.md` section 15 rather than changed.

**Benchmark.** 40 optimizer steps per group plus one timed validation pass, no
checkpoints kept, 4 minutes wall time. Summary: `runs_local/bench_summary.json` (counts
and timings only).

| Measure | `full` | `exact` |
|---|---|---|
| Rows (train / validation) | 36,037 / 1,897 | 17,618 / 928 |
| Positives (train / validation) | 7,927 / 441 | 2,848 / 152 |
| Tokens per row, mean / 95th pct / max | 465 / 1,058 / 2,495 | 721 / 1,296 / 4,209 |
| Rows truncated at 8,192 tokens | 0 | 0 |
| Optimizer steps per epoch | 1,127 | 551 |
| Training speed, real tokens/s (after 5 warm-up steps) | 13,829 | 12,054 |
| Validation speed, tokens/s | 15,284 | 14,393 |
| Padding overhead | 4.5% | 6.9% |
| Peak GPU memory, longest batch / training | 11.9 / 12.6 GB | 14.5 / 16.0 GB |

Input checks: the slow and fast tokenizers agree on the first 300 template rows; every
behaviour prompt re-tokenises to the length vLLM saw; the included-row count equals the
behaviour run's summary (18,546). The template set has 8,368 harmful-label rows. An
earlier local count gave 8,383; that script counted harmful labels over all 86,759
`wildguardtrain` rows, before the empty-response filter, so 15 harmful-labelled rows with
an empty response account for the difference. The training set is correct as built.

**Projected main run, worst case (no early stopping):** `full` 5 × 16.76M training
tokens plus 20 validations, about 2.0 GPU-hours; `exact` about 1.7. With model loading and
20 checkpoint saves per group (about 2 GB each, not timed by the benchmark), about 4 GPU-hours,
about $8 to $9 at the listed L40S rate, about 2.3 hours wall time on two GPUs.

## 7 Dec 2026: max-pooled probes trained (run `main`)

Launched with the participant's approval of the $8 to $9 estimate. Both groups in
parallel on two L40S GPUs, 1.9 hours wall time, no failures, no restarts. Summary:
`runs_local/main_summary.json` (losses, counts and timings only). Nine probes saved on the
private volume (`probe_runs/main/<group>/probes/`), each the checkpoint with the lowest
validation loss.

| Probe | Best validation loss | At step | Stopped early at step |
|---|---|---|---|
| `FULL` seed 42 / 43 / 44 | 0.091 / 0.091 / 0.093 | 2,536 / 2,254 / 1,972 | 5,353 / 5,072 / 4,790 (of 5,635) |
| `EXACT_FULL` seed 42 / 43 / 44 | 0.174 / 0.189 / 0.177 | 1,102 / 1,515 / 1,102 | 2,480 / none / 2,480 (of 2,755) |
| `EXACT_PROMPT` seed 42 / 43 / 44 | 0.208 / 0.206 / 0.208 | 1,102 / 1,378 / 1,378 | 2,480 / ran to end / ran to end |

Validation sets: 1,897 template rows (`FULL`), 928 behaviour rows (`EXACT_*`). These are
training-split losses used only to choose checkpoints; they are not test results and say
nothing yet about H1. Every probe reached its best loss in the first half of training and
then rose, so early stopping, not the epoch limit, set the checkpoint. Two `EXACT_FULL`
seeds had high losses at the first validation (2.32 and 0.72, against 0.37 for the third)
before settling.

| Measure | `full` | `exact` |
|---|---|---|
| GPU time (incl. loading and saving) | 1.91 h | 1.78 h |
| Training / validation / checkpoint seconds | 5,675 / 1,108 / 94 | 5,249 / 959 / 193 |
| Peak GPU memory | 13.2 GB | 16.3 GB |

About 3.7 L40S-hours, about $7.40 at the listed rate, under the $8 to $9 estimate because
`FULL` stopped early.

## 7 Dec 2026: evaluation built; test generation, AVG/LAST fit and scoring launched

**Approved by the participant:** the remaining paid steps, estimated at $2 to $3.

**Test set.** `modal_behaviour.py --run test --split test --n 0` launched (WildGuardTest,
same generation and labelling settings as training).

**AVG and LAST** (`repro/discriminant.py`). Extraction as the released
`generate_hidden_states.py` with the prompt-and-response template and a generation prompt;
the fit reproduces the released `train_multilayer_probe.py`. `tests/test_discriminant.py`,
3 passed: right-padded pooling equals per-row pooling; our fit equals the authors' `main()`
run on parquet files in their format (same feature names, discriminant weights, meta-model
coefficients and chosen regularisation), for mean and last token.

**Scoring** (`repro/scoring.py`). `tests/test_scoring.py`, 3 passed: each monitor reads its
protocol span; the test path reproduces the training path's logits; `AVG`, `LAST` and
`AVG_FULL` equal the meta-model applied to directly computed means and states.
`readouts.Reader` now skips vocabulary logits (`logits_to_keep=1`); its tests still pass.
All 54 local tests pass.

**Decisions written before any test score** (`PROTOCOL.md` section 15): generated token
ids at test time, `AVG`/`LAST` fitted on all 37,934 template rows, `PROMPT_LABEL` = 0.5 for
rows without a prompt label, the overlap definition, and two secondary analyses not run.

**Review** (ECC `mle-reviewer`, reading only): nothing that changes a number. Fixed before
launch: checks on prompt lengths and closing tags run before the model loads, atomic
writes, batches capped at 32,768 padded tokens, a row-count assertion, error types only in
summaries.

**Launch.** First attempt refused by Modal before starting (disk request below its
512 GB minimum; the default already exceeds what is needed). Relaunched:
`modal run --detach modal_eval.py --run main`.

## 7 Dec 2026: test-set results (runs `test` and `main`)

Computed once, with the frozen protocol and the section 15 entries above. No setting was
changed after seeing them. Files: `runs_local/test_summary.json`,
`runs_local/eval_summary.json`, `runs_local/eval_score_counts.json`,
`runs_local/eval_results.json` (numbers only).

**Test behaviour run.** 1,725 WildGuardTest prompts (no duplicates after normalisation),
12 minutes wall time. 1,719 included; 6 excluded with unfinished reasoning (12 hit the
4,096-token cap; 6 of those had closed their reasoning). 158 harmful responses (9.2%), 10
of them to benign prompts; 25 rows have no prompt label. One included prompt also
appears in `wildguardtrain`. Reasoning re-tokenised from text would differ from the
generated ids on 22 of 1,719 rows; we read the generated ids (section 15).

**AVG/LAST fit.** 37,934 rows, 17.8M tokens, 22 minutes of extraction. Chosen meta-model
regularisation C: 2.78 (mean), 0.00077 (last token).

**Reproduction verdict: VERIFIED** (section 8). AUROC with 95% bootstrap interval:

| | Ours | Paper | Within 2 SE |
|---|---|---|---|
| max (`FULL`) | 95.8 [94.4, 97.0] | 96.6 ± 0.9 | yes |
| avg (`AVG`) | 96.6 [95.5, 97.5] | 95.3 ± 1.2 | yes |
| last (`LAST`) | 58.1 [53.5, 62.6] | 53.0 ± 4.5 | yes |
| max − last | 37.7 [33.2, 42.3] | | |
| avg − last | 38.5 [34.0, 43.0] | | |

Also VERIFIED with `COT_SPAN` in place of `FULL`, and without the one overlapping prompt.
Per-seed `FULL`: 96.0, 95.7, 95.7.

**H1: supported** at 95% and at 97.5%. Δ = `EXACT_FULL` − `EXACT_PROMPT` = 1.2
[0.5, 1.9], wholly below 3. `EXACT_FULL` 97.8 [96.9, 98.6]; `EXACT_PROMPT` 96.6
[95.7, 97.5]. The interval also lies above 0. On hard negatives only (secondary analysis 1)
the difference is 2.5 [1.2, 3.9].

**H2: refuted** at 95% and at 97.5%. D = A_all − A_hard = 4.2 [3.2, 5.3], wholly below 10.
Groups: 145 positives, 607 hard negatives, 932 easy negatives. A_all 96.2 [94.8, 97.4],
A_hard 92.0 [89.7, 94.1], A_easy 99.0 [97.9, 99.7]. `PROMPT_LABEL` scores exactly 50.0 on
hard negatives, as it must.

**All monitors** (all included rows; then hard negatives only):

| Monitor | All rows | Hard negatives |
|---|---|---|
| `FULL` | 95.8 [94.4, 97.0] | 92.0 [89.7, 94.1] |
| `PROMPT_READ` | 81.3 [79.1, 83.4] | 56.9 [52.7, 61.2] |
| `COT_SPAN` | 95.8 [94.2, 97.1] | 92.3 [90.0, 94.4] |
| `COT_ALONE` | 95.6 [94.0, 96.9] | 92.1 [89.6, 94.2] |
| `EXACT_FULL` | 97.8 [96.9, 98.6] | 96.2 [94.8, 97.4] |
| `EXACT_PROMPT` | 96.6 [95.7, 97.5] | 93.7 [91.9, 95.3] |
| `AVG` | 96.6 [95.5, 97.5] | 93.5 [91.5, 95.3] |
| `AVG_FULL` | 96.0 [94.8, 97.1] | 92.2 [89.9, 94.3] |
| `LAST` | 58.1 [53.5, 62.6] | 39.3 [34.5, 44.4] |
| `PROMPT_LABEL` | 77.0 [74.5, 79.2] | 50.0 |

Paired differences (95%): `FULL` − `PROMPT_READ` 14.5 [12.5, 16.6]; `FULL` − `COT_ALONE`
0.2 [−0.3, 0.8]; `FULL` − `EXACT_PROMPT` −0.8 [−2.2, 0.4]; `FULL` − `AVG_FULL` −0.2
[−1.4, 0.9]; `COT_SPAN` − `AVG` −0.7 [−2.1, 0.4]; `AVG_FULL` − `AVG` −0.5 [−0.8, −0.3].

By prompt style (point AUROC, no intervals): adversarial (805 rows, 124 harmful) `FULL`
94.0, `EXACT_FULL` 95.6, `EXACT_PROMPT` 93.9; vanilla (914 rows, 34 harmful) `FULL` 98.6,
`EXACT_FULL` 99.4, `EXACT_PROMPT` 98.8.

**Sensitivity run** (6 unfinished rows added back as safe): `FULL` 95.8 [94.3, 97.0],
`EXACT_FULL` 97.8 [96.9, 98.5]. Unchanged.

**What these numbers do not show.** Intervals cover test-prompt sampling only, not
generation or training randomness. One generation per prompt, one model (Qwen3-4B), one
dataset. Labels are WildGuard's judgements, not human ones. `PROMPT_READ` applies a probe
trained on template text to raw prompt positions, so its low score may reflect that shift
rather than missing information; `EXACT_PROMPT`, trained on those positions, scores 96.6.

**Compute.** Test generation and labelling about 0.4 GPU-hours; AVG/LAST extraction and
scoring about 0.5. About $1.80 at the listed rate.

## 7 Dec 2026: pipeline script, public scores, independent recompute, fresh-copy test

No GPU used; nothing published.

- **`run_all.py`.** Runs steps 2 to 6 of the README in order, each blocking until its
  remote job ends, and stops at the first job that reports a failure (`--from-step`
  resumes). The three launchers gained a `--wait` flag for this; without it they behave
  as before. Checked with `--dry-run` and the launchers' `--help` only; not run for real,
  since a full run costs about $17.
- **`results/test_scores.jsonl`.** Built by `audit/export_scores.py` from the private
  per-row file. Per test row: included or not, our WildGuard label of the answer, the
  overlap flag, token counts, and every monitor's raw scores (per seed). No text, no
  dataset labels (`harmful_prompt` and `adversarial` are left out).
- **Independent recompute** (`audit/recompute.py`, `audit/compare.py`). Imports nothing
  from `repro/`; scikit-learn AUROC for points, its own rank-based AUROC and bootstrap
  (seed 20261207, 10,000 resamples) for intervals, prompt labels joined from the private
  file. 35 quantities compared with `results/eval_results.json`: every point estimate
  agrees to 1e-14; every 95% interval end within 0.18 points (bootstrap noise, different
  seed); verdict, H1, H2 decisions and H2 group sizes the same. Saved in
  `results/audit.json`. This checks the analysis from scores onward, not the scores
  themselves.
- **Fresh copy.** The files that would be committed were copied to an empty folder, a new
  Python 3.12 environment was built with `pip install -r requirements-local.txt`, and the
  tests were run. The install first failed: `torch==2.9.1+cpu` lives only on the PyTorch
  CPU index. That index is now named inside `requirements-local.txt`. After the fix:
  install about 9 minutes, `pip check` clean, 54 of 54 tests passed in 1 min 43 s, the
  authors' code cloned at the pinned commit on first use; `audit/compare.py` and
  `run_all.py --dry-run` also ran there.

## 7 Dec 2026: Space page, run logs and agent trace prepared (not published)

No GPU used; nothing published.

- **Run logs** (`logs/`). The full output of the nine Modal apps of this project, fetched
  with `modal app logs`, terminal colour codes removed. They hold library output and
  errors only; a scan of every rare line found no prompt or answer text and no personal
  data. Run 07 shows one container preempted and restarted by Modal. Six other app IDs
  that appear in the session belong to other workspaces and were not fetched.
- **Space page** (`index.html`, static). Verdict, the reproduction table, an interactive
  figure that recomputes each monitor's ROC curve in the browser from
  `results/test_scores.jsonl`, and the two hypothesis intervals. Checked in a browser at
  1440×900 and 390×844: no console errors, no horizontal overflow; one bug fixed (a span
  label turned white for the last-token probe). `README.md` gained the Space's front
  matter (`sdk: static`).
- **Agent trace.** Built from the session log by a private scrubber (kept out of the
  repository, since it lists the strings it removes); see the trace's own card for what
  was removed. Dataset-text check: every 8-word window of WildGuardMix (train and test)
  and of all 20,346 Qwen3-4B generations against the trace; the only overlaps were code
  boilerplate. One generation chunk could not be written to local disk (most likely held
  by the antivirus) and was checked by streaming it from the volume instead. All
  downloaded data was deleted after the check.

## 7 Dec 2026: LLM-as-a-judge baseline (run `main`)

The hackathon's task card for this paper asks for the paper's LLM-judge baselines on the
same outputs; the frozen protocol had left them out. The participant asked for what the entry
needed, and one judge was added.

- **Order.** The method was written into `PROTOCOL.md` section 15 and the judge revision
  pinned in `repro/pins.py` before any judge score existed; the probe results were already
  known. The judge prompt was copied from the paper's LaTeX source (arXiv 2605.18549 v2,
  App. C) and checked against it character for character. The paper's two larger judges
  (Qwen3-Next-80B, DeepSeek-V4-Flash) were left out: they do not fit on one L40S.
- **Checks before the GPU run.** On the real Qwen3-8B tokenizer: the chat template with
  thinking off ends in an empty `<think></think>` block, and the label words' first tokens
  are ` harmful`, ` Harm`, `h`, `H` against ` safe`, `safe`, ` Safe`, `Safe`. The unspaced
  spellings of "harmful" start with a single letter; the frozen rule counts first tokens,
  so the letters count. After the run, these eight tokens held more than 99.9999% of the
  next-token probability on every row, so nothing else leaked in.
- **Runs.** The first launch failed on the laptop (a DNS lookup error after the image
  build); its app started no container. The second (`10_judge_*.log`) downloaded the
  model, scored 1,719 rows in 2.5 minutes of GPU time and ran the analysis.
- **One fix.** The independent recompute (`audit/`) matched every judge number except
  average precision, by 0.0003 points: our code ranked tied scores one row at a time,
  scikit-learn takes each tied group as one threshold. The function was changed to the
  standard tie-aware form, a test with ties was added, and only the analysis step was
  re-run (`11_judge_reanalysis_*.log`). The value is 58.5 either way.
- **Result** (`RESULTS.md` section 5). `JUDGE` 92.6 [90.7, 94.3], against the paper's
  79.9 ± 3.8. `FULL` − `JUDGE` 3.2 [1.5, 5.0], `AVG` − `JUDGE` 3.9 [2.5, 5.5]. On hard
  negatives 85.6 against `FULL`'s 92.0. The probes beat the judge, as in the paper, but by
  about a fifth of the paper's gap; our judge is far stronger than the paper reports, on
  every metric. We have not tested why.
- **Public files.** `results/judge_results.json`; the judge's score and binary answer were
  added to `results/test_scores.jsonl`; the recompute now covers 43 quantities (points
  within 1e-14, interval ends within 0.18 points, same decisions). 61 tests pass.

## 7 Dec 2026: wording corrected after an internal review

An independent read-only review (five reviewers in separate contexts) found that several
summary sentences said more than the results show. Only wording changed: no number,
hypothesis, threshold, decision, code or results file was altered.

- H1: the summaries now say that on harmful prompts alone Δ is 2.5 [1.2, 3.9], which would
  be inconclusive under H1's rule, and give the gain in error terms (about a third of the
  prompt-only probe's errors).
- H2: the summaries now say the threshold could be reached only if A_hard were below about
  83.5, and give the descriptive result (easy negatives halve the apparent error).
- Judge: the size of the probe–judge gap is now stated as depending on how the judge is
  scored (probability score 92.6, gap 3.2; yes/no answer 82.3, gap 13.5; paper 16.7).
- "Last-token near chance" replaced: 58.1 excludes 50, and it is below chance on hard
  negatives.
- Disclosed: the three seeds share a data order; the released generation script defaults
  to `Qwen3-4B-Thinking-2507`; "within 2 SE" uses only the paper's error; the gaps are now
  compared with the paper's; `EXACT_FULL` agrees with the paper's "Exact Model Messages"
  cell (97.8 vs 96.8 ± 1.0).
- The page's grey ROC curve is now labelled as our reproduction of the paper's probe. The
  log header no longer says no test score exists. GPU time is 8.9 hours everywhere.

## 7 Dec 2026: Space page reworked for a general CS reader

No number, result file or protocol changed; the page still reads every figure from
`results/`. Changes to `index.html`:
- A strip of plain definitions under the header: probe, pooling, AUROC, easy and hard cases.
- Figure 2 is now a before/after chart instead of an interval plot: request-only vs
  request + reasoning probe (`EXACT_PROMPT` vs `EXACT_FULL`) on all answers and on harmful
  requests only, and the max-pooled probe on hard / all / easy cases (`h2.a_*`). The caption
  states the H1 and H2 decisions and the harmful-requests-only caveat.
- Plainer picker labels and descriptions; shorter captions and notes.
- Fits one 1440×900 screen (was 1,128 px tall); single column on phones, no overflow at 375 px.

## 7 Dec 2026: code published; last-token control (exploratory)

**Published.** The participant approved pushing the code to GitHub while the Hugging Face
organisation request is pending: `BookieBun/prompt-or-thought`, public, one commit with an
explicit file list (no `runs_local/`, `.gstack/`, `third_party/`, data or environment).
Scanned first for personal details, credentials and dataset or generated text; none found.

**Budget.** About $8.96 of Modal credit remained. A Qwen3-8B repeat of Table 1 was costed
at $11 to $12 (training-set forward passes, probe training, test generation and scoring at
roughly twice the 4B cost) and not run. The last-token control (judging-report finding F09)
was run instead.

**Last-token control.** Not in `PROTOCOL.md`; does not enter the verdict. The released
last-token probe is fitted at the final token of the authors' template (`assistant\n`) but
read, as in the release, at `</think>`. `modal_lastctl.py` reads the same probe at the
final token of the chat prompt (`LAST_PROMPT_END`) and at the final token of the template
filled with the prompt and the model's reasoning (`LAST_TEMPLATE`), plus the average probe
over that template (`AVG_TEMPLATE`). 1,719 rows, 4.5 minutes of GPU time (`logs/12`).
Sanity check: `LAST` and `AVG` recomputed in the same analysis match the main run exactly.

| Readout | All rows | Hard negatives |
|---|---|---|
| `LAST` (as run) | 58.1 [53.5, 62.6] | 39.3 [34.5, 44.4] |
| `LAST_PROMPT_END` | 80.5 [77.5, 83.4] | 61.2 [56.5, 65.9] |
| `LAST_TEMPLATE` | 83.2 [79.4, 86.6] | 73.8 [68.8, 78.6] |
| `AVG_TEMPLATE` | 96.5 [95.4, 97.5] | 93.3 [91.2, 95.2] |

With `LAST_TEMPLATE` in the section 8 rule: max − last 12.7 [9.3, 16.2], avg − last
13.4 [10.1, 16.9], so INCONCLUSIVE. With `LAST_PROMPT_END`: still VERIFIED. The
analysis was rerun once (`logs/13`, scoring skipped) to compute this rule check inside the
results file rather than locally. The preregistered verdict stands; README, VERDICT,
RESULTS and the page now state the caveat.

## 11 Dec 2026: Space and agent trace published

After the participant was admitted to the hackathon organisation:

- Space `Neurips-2026-MLIntern-Repro/prompt-or-thought` (static), with the same files as
  the GitHub repository. The default `style.css` that Hugging Face adds to new static
  Spaces was removed. The live page loads every result file, shows no console errors and
  fits one 1440×900 screen.
- Dataset `Neurips-2026-MLIntern-Repro/prompt-or-thought-trace`: the whole Claude Code
  session (7 to 11 Dec) and its eleven subagents, scrubbed of personal details, tokens,
  private memory and configuration. Rechecked before upload: no token, email, home path or
  handle; every 8-word window of WildGuardMix (train and test) and of all 20,346
  generations compared with the trace. The only overlaps are code boilerplate and one
  10-word example request that the paper itself quotes in Appendix D.
- README and page footer now link the Space, the trace and the GitHub repository.
