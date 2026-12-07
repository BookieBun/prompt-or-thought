"""Write the public per-row score file from the private one.

    python audit/export_scores.py runs_local/eval_scores_private.jsonl results/test_scores.jsonl         [runs_local/judge_scores.jsonl]

The private file is eval/main/scores.jsonl on the Modal volume. It holds the dataset's
prompt labels (`harmful_prompt`, `adversarial`), which are not published. The public
file keeps, per WildGuardTest row: whether it was included, our WildGuard label of
Qwen3-4B's answer, token counts, and every monitor's raw scores (three seeds for the
max-pooled probes). No text and no dataset labels.

The optional third file is eval/main/judge_scores.jsonl (from modal_judge.py). Its score
becomes `scores["JUDGE"]` and its binary answer `judge_label`, on included rows.
"""

import json
import sys

PUBLIC = ("row", "included", "reason", "harmful", "overlap", "n_prompt", "n_reasoning",
          "n_generated", "scores", "judge_label", "sensitivity_scores")


def main(source: str, target: str, judge: str = None) -> None:
    with open(source, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 1725 and [r["row"] for r in rows] == list(range(1725))
    if judge:
        with open(judge, encoding="utf-8") as f:
            judged = {j["row"]: j for j in map(json.loads, f)}
        assert set(judged) == {r["row"] for r in rows if r["included"]}
        for r in rows:
            if r["included"]:
                r["scores"]["JUDGE"] = judged[r["row"]]["score"]
                r["judge_label"] = judged[r["row"]]["label"]
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in PUBLIC if k in r}) + "\n")
    print(f"wrote {len(rows)} rows to {target}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
