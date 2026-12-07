"""Run the whole pipeline on Modal, one step after another, and fetch the results.

    python run_all.py --dry-run     # print the steps, run nothing
    python run_all.py               # about 8.5 GPU-hours, about $17 at L40S list price

Each step blocks until its remote job finishes and stops the chain if the job reports
a failure. The laptop must stay online for the whole run. To go offline instead, launch
the steps one by one with `modal run --detach` as in README.md. Every step skips work
already saved on the Modal volume, so re-running this script resumes a failed run.
"""

import argparse
import subprocess
import sys

STEPS = [
    ("training prompts: answers and labels",
     ["modal", "run", "modal_behaviour.py", "--wait",
      "--run", "train", "--split", "train", "--n", "0", "--chunk-size", "1000"]),
    ("test prompts: answers and labels",
     ["modal", "run", "modal_behaviour.py", "--wait",
      "--run", "test", "--split", "test", "--n", "0", "--chunk-size", "1000"]),
    ("max-pooled probes",
     ["modal", "run", "modal_train.py", "--wait", "--run", "main", "--max-steps", "0"]),
    ("average and last-token probes, test scoring, analysis",
     ["modal", "run", "modal_eval.py", "--wait", "--run", "main"]),
    ("fetch the numbers",
     ["modal", "volume", "get", "--force", "nm-repro-data", "eval/main/results.json",
      "results/eval_results.json"]),
    ("Qwen3-8B judge baseline",
     ["modal", "run", "modal_judge.py", "--wait", "--run", "main"]),
    ("fetch the judge numbers",
     ["modal", "volume", "get", "--force", "nm-repro-data", "eval/main/judge_results.json",
      "results/judge_results.json"]),
    ("last-token probe at its trained position (exploratory control)",
     ["modal", "run", "modal_lastctl.py", "--wait", "--run", "main"]),
    ("fetch the control's numbers",
     ["modal", "volume", "get", "--force", "nm-repro-data", "eval/main/lastctl_results.json",
      "results/lastctl_results.json"]),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the steps only")
    parser.add_argument("--from-step", type=int, default=1,
                        help="start at this step (1-based); earlier steps are skipped")
    args = parser.parse_args()
    for number, (name, command) in enumerate(STEPS, start=1):
        if number < args.from_step:
            continue
        print(f"[{number}/{len(STEPS)}] {name}\n    {' '.join(command)}", flush=True)
        if args.dry_run:
            continue
        code = subprocess.call(command)
        if code != 0:
            print(f"step {number} failed (exit {code}); fix it and re-run with "
                  f"--from-step {number}", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
