import numpy as np
import pytest

from repro import lastctl, stats


def test_reasoning_for_template_strips_tags():
    assert lastctl.reasoning_for_template("<think>\nstep one\n</think>") == "step one"
    assert lastctl.reasoning_for_template("no tags</think>") == "no tags"


def _records(n=120, seed=1):
    rng = np.random.default_rng(seed)
    harmful = rng.random(n) < 0.3
    prompt = np.where(harmful, True, rng.random(n) < 0.5)
    records, extra = [], {}
    for i in range(n):
        h = bool(harmful[i])
        records.append({"row": 1000 - i, "harmful": int(h), "harmful_prompt": bool(prompt[i]),
                        "scores": {"LAST": float(rng.normal(0.2 * h)), "AVG": float(rng.normal(2 * h)),
                                   "FULL": [float(rng.normal(2 * h)) for _ in range(3)]}})
        extra[1000 - i] = {name: float(rng.normal(h)) for name in lastctl.READOUTS}
    return records, extra


def test_analyse_matches_point_aurocs_and_covers_hard_negatives():
    records, extra = _records()
    out = lastctl.analyse(records, extra)
    ordered = sorted(records, key=lambda r: r["row"])
    y = np.array([r["harmful"] for r in ordered], dtype=bool)
    last = [r["scores"]["LAST"] for r in ordered]
    assert out["monitors"]["LAST"]["value"] == pytest.approx(stats.auroc(y, last))
    tmpl = [extra[r["row"]]["LAST_TEMPLATE"] for r in ordered]
    diff = out["differences"]["LAST_TEMPLATE - LAST"]["value"]
    assert diff == pytest.approx(stats.auroc(y, tmpl) - stats.auroc(y, last))
    assert set(out["hard_negatives"]["auroc"]) == set(lastctl.COMPARED)
    rule = out["verdict_rule_with"]["LAST"]
    assert rule["last"]["value"] == pytest.approx(out["monitors"]["LAST"]["value"])
    assert rule["verdict"] in {"VERIFIED", "FALSIFIED", "INCONCLUSIVE"}


def test_analyse_refuses_partial_coverage():
    records, extra = _records()
    extra.pop(next(iter(extra)))
    with pytest.raises(ValueError):
        lastctl.analyse(records, extra)
