# Run logs

The full output of every Modal run in this project, failed ones included, as fetched with
`modal app logs <app id> --timestamps --show-function-id` on 7 Dec 2026. Terminal colour
codes are removed; nothing else is changed. Times are US Pacific.

| File | Run | Outcome | Log entry |
|---|---|---|---|
| `01_pilot_attempt1_*.log` | Pilot, 200 training prompts | Images built, then refused: no payment method on the account; no GPU used | `EXPERIMENT_LOG.md`, pilot attempt 1 |
| `02_pilot_attempt2_*.log` | Pilot | Failed: the account had not yet accepted the WildGuardMix terms ("gated dataset") | pilot attempt 2 |
| `03_pilot_*.log` | Pilot | Completed | pilot attempt 3 |
| `04_behaviour_train_*.log` | Answers and labels, 18,621 training prompts | Completed | behaviour training set |
| `05_probe_benchmark_*.log` | Probe-training speed benchmark | Completed | shared-pass trainer |
| `06_probe_training_main_*.log` | Nine max-pooled probes | Completed | max-pooled probes trained |
| `07_behaviour_test_*.log` | Answers and labels, 1,725 test prompts | Completed; one container was preempted and its chunk restarted by Modal | evaluation launched |
| `08_eval_attempt1_*.log` | Evaluation | Images built, then refused: disk request below Modal's minimum; no GPU used | evaluation launched |
| `09_eval_main_*.log` | AVG/LAST fit, test scoring, analysis | Completed | test-set results |
| `10_judge_*.log` | Qwen3-8B judge: download, scoring, analysis | Completed | judge baseline |
| `11_judge_reanalysis_*.log` | Judge analysis rerun (average-precision fix); scoring skipped as already saved | Completed | judge baseline |
| `12_lastctl_*.log` | Exploratory control: last-token probe at its trained position, scoring and analysis | Completed | last-token control |
| `13_lastctl_reanalysis_*.log` | Control analysis rerun to add the verdict-rule check; scoring skipped as already saved | Completed | last-token control |

Our scripts print nothing per row: the logs hold library output (vLLM, image builds,
progress bars) and errors. What each run produced is in its summary under `results/`.
Several runs show `RuntimeError: aclose(): asynchronous generator is already running` at
start-up; this comes from the Modal client inside the container and did not affect the
runs.

For runs 01 and 08 the refusal itself was printed by the local `modal` client, not inside
the app, so these logs end after the image build; the messages are quoted in
`EXPERIMENT_LOG.md`.
