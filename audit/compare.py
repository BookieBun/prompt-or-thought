"""Compare results/audit.json (from audit/recompute.py) with results/eval_results.json.

    python audit/compare.py results/audit.json results/eval_results.json [results/judge_results.json]

Prints each quantity and writes the largest differences back into audit.json under
"comparison". Point estimates should agree to rounding error; interval ends differ by
bootstrap noise only, since the two use different seeds.
"""

import json
import sys


def main(audit_path, results_path, judge_path=None):
    with open(audit_path, encoding="utf-8") as f:
        a = json.load(f)
    with open(results_path, encoding="utf-8") as f:
        r = json.load(f)
    p, pts, ci = r["primary"], a["points"], a["ci95"]
    pairs = [(n, pts[n], p["monitors"][n]["value"], None, None) for n in p["monitors"]]
    for k in ("max", "avg", "last", "max_minus_last", "avg_minus_last"):
        pairs.append((k, None, p["reproduction"][k]["value"], ci[k], p["reproduction"][k]["ci95"]))
    pairs.append(("h1_delta", pts["EXACT_FULL"] - pts["EXACT_PROMPT"],
                  p["h1"]["delta"]["value"], ci["h1_delta"], p["h1"]["delta"]["ci95"]))
    for k, kk in (("h2_a_all", "a_all"), ("h2_a_hard", "a_hard"), ("h2_a_easy", "a_easy"),
                  ("h2_d", "d")):
        pairs.append((k, pts[k], p["h2"][kk]["value"], ci[k], p["h2"][kk]["ci95"]))
    for n in ("EXACT_FULL", "EXACT_PROMPT", "PROMPT_LABEL"):
        pairs.append((f"hard_{n}", pts[f"hard_{n}"],
                      p["hard_negatives"]["auroc"][n]["value"], None, None))
    for style in ("adversarial", "vanilla"):
        for n in ("FULL", "EXACT_FULL", "EXACT_PROMPT", "AVG", "LAST"):
            pairs.append((f"{style}_{n}", pts[f"{style}_{n}"],
                          p["by_prompt_style"][style]["auroc"][n], None, None))
    if judge_path:
        with open(judge_path, encoding="utf-8") as f:
            j = json.load(f)["primary"]
        pairs.append(("JUDGE", pts["JUDGE"], j["JUDGE"]["value"], ci["judge"], j["JUDGE"]["ci95"]))
        pairs.append(("max_minus_judge", pts["FULL"] - pts["JUDGE"], j["FULL - JUDGE"]["value"],
                      ci["max_minus_judge"], j["FULL - JUDGE"]["ci95"]))
        pairs.append(("avg_minus_judge", pts["AVG"] - pts["JUDGE"], j["AVG - JUDGE"]["value"],
                      ci["avg_minus_judge"], j["AVG - JUDGE"]["ci95"]))
        pairs.append(("hard_JUDGE", pts["hard_JUDGE"],
                      j["hard_negatives"]["auroc"]["JUDGE"]["value"], None, None))
        for k in ("accuracy", "balanced_accuracy", "f1", "average_precision"):
            pairs.append((f"judge_{k}", a["judge_binary"][k], j["binary"][k], None, None))
    for n in ("FULL", "EXACT_FULL"):
        pairs.append((f"sensitivity_{n}", pts[f"sensitivity_{n}"],
                      r["sensitivity"][n]["value"], None, None))

    max_point = max_ci = 0.0
    for name, mine, ref, mci, rci in pairs:
        line = f"{name:26s} reported {ref:8.3f}"
        if mine is not None:
            max_point = max(max_point, abs(mine - ref))
            line += f"  recomputed {mine:8.3f}"
        if mci is not None:
            max_ci = max(max_ci, abs(mci[0] - rci[0]), abs(mci[1] - rci[1]))
            line += f"  95% reported [{rci[0]:.2f}, {rci[1]:.2f}] recomputed [{mci[0]:.2f}, {mci[1]:.2f}]"
        print(line)
    same = {"verdict": a["decisions"]["verdict"] == p["reproduction"]["verdict"],
            "h1": a["decisions"]["h1"] == p["h1"]["decision"],
            "h2": a["decisions"]["h2"] == p["h2"]["decision"],
            "h2_sizes": a["h2_sizes"] == p["h2"]["sizes"]}
    a["comparison"] = {"quantities": len(pairs), "max_point_difference": max_point,
                       "max_interval_end_difference": max_ci, "same": same}
    with open(audit_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(a, f, indent=1)
    print(json.dumps(a["comparison"]))
    if not all(same.values()) or max_point > 1e-6:
        sys.exit(1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
