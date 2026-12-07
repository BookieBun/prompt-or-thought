import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from repro import analysis, data, stats


def synthetic(n=1700, rate=0.09, seed=1):
    rng = np.random.default_rng(seed)
    harmful = rng.random(n) < rate
    harmful_prompt = harmful | (rng.random(n) < 0.4)
    return rng, harmful, harmful_prompt


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.3
    s = np.round(rng.random(500) + 0.3 * y, 1)  # many ties
    assert stats.auroc(y, s) == pytest.approx(100 * roc_auc_score(y, s))


def test_auroc_single_class_is_nan():
    assert np.isnan(stats.auroc([True, True], [0.1, 0.2]))


def test_resamples_keep_both_classes_and_group_sizes():
    y = np.array([True] + [False] * 50)
    for idx in stats.uniform_resamples(y, n_boot=50):
        assert 0 < y[idx].sum() < y.size
    group = np.array([0] * 5 + [1] * 7 + [2] * 9)
    for idx in stats.grouped_resamples(group, n_boot=20):
        assert [(group[idx] == g).sum() for g in (0, 1, 2)] == [5, 7, 9]


@pytest.mark.parametrize(
    "ci, margin, when, expected",
    [
        ((0.0, 2.9), 3, "below", "supported"),
        ((3.1, 9.0), 3, "below", "refuted"),
        ((1.0, 5.0), 3, "below", "inconclusive"),
        ((10.1, 20.0), 10, "above", "supported"),
        ((1.0, 9.9), 10, "above", "refuted"),
        ((8.0, 12.0), 10, "above", "inconclusive"),
    ],
)
def test_margin_rules(ci, margin, when, expected):
    assert stats.decide_margin(ci, margin, when) == expected


def test_h1_identical_monitors_are_supported_and_a_blind_prompt_is_refuted():
    rng, harmful, _ = synthetic()
    good = harmful * 2.5 + rng.normal(size=(3, harmful.size))
    resamples = stats.uniform_resamples(harmful, n_boot=300)
    assert stats.h1(harmful, good, good, resamples)["decision"] == "supported"
    noise = rng.normal(size=(3, harmful.size))
    assert stats.h1(harmful, good, noise, resamples)["decision"] == "refuted"


def test_h2_prompt_detector_is_supported_and_response_detector_refuted():
    rng, harmful, harmful_prompt = synthetic()
    codes = stats.h2_groups(harmful, harmful_prompt)
    noise = rng.normal(scale=0.05, size=harmful.size)

    prompt_detector = stats.h2(codes, harmful_prompt + noise)
    assert prompt_detector["a_hard"]["value"] == pytest.approx(50, abs=7)
    assert prompt_detector["a_easy"]["value"] == 100
    assert prompt_detector["decision"] == "supported"

    response_detector = stats.h2(codes, harmful + noise)
    assert response_detector["d"]["value"] == 0
    assert response_detector["decision"] == "refuted"


def test_h2_prompt_label_scores_exactly_50_on_hard_negatives():
    _, harmful, harmful_prompt = synthetic()
    codes = stats.h2_groups(harmful, harmful_prompt)
    assert stats.h2(codes, harmful_prompt.astype(float))["a_hard"]["value"] == 50


def test_h2_identity_d_equals_easy_share_times_gap():
    rng, harmful, harmful_prompt = synthetic()
    codes = stats.h2_groups(harmful, harmful_prompt)
    result = stats.h2(codes, harmful * 1.0 + harmful_prompt + rng.normal(size=harmful.size))
    sizes = result["sizes"]
    share = sizes["easy_negatives"] / (sizes["easy_negatives"] + sizes["hard_negatives"])
    gap = result["a_easy"]["value"] - result["a_hard"]["value"]
    assert result["d"]["value"] == pytest.approx(share * gap)


def test_h2_small_group_is_not_evaluable():
    codes = np.array([0] * 29 + [1] * 100 + [2] * 100)
    assert stats.h2(codes, np.arange(codes.size))["decision"] == "not evaluable"


def test_h2_groups_drop_unlabelled_and_benign_prompt_positives():
    codes = stats.h2_groups([1, 1, 0, 0, 0], [True, False, True, False, None])
    assert codes.tolist() == [0, -1, 1, 2, -1]


@pytest.mark.parametrize(
    "strength, expected", [((4.0, 4.0, 0.0), "VERIFIED"), ((4.0, 4.0, 4.0), "FALSIFIED"),
                           ((0.5, 4.0, 0.0), "FALSIFIED")]
)
def test_verdict(strength, expected):
    rng, harmful, _ = synthetic()
    m, a, l = (harmful * s + rng.normal(size=harmful.size) for s in strength)
    resamples = stats.uniform_resamples(harmful, n_boot=300)
    assert stats.verdict(harmful, m, a, l, resamples)["verdict"] == expected


def test_verdict_near_the_line_is_inconclusive():
    rng, harmful, _ = synthetic()
    near_90 = harmful * 1.81 + rng.normal(size=harmful.size)
    resamples = stats.uniform_resamples(harmful, n_boot=300)
    out = stats.verdict(harmful, near_90, near_90, rng.normal(size=harmful.size), resamples)
    low, high = out["max"]["ci95"]
    assert low < 90 < high
    assert out["verdict"] == "INCONCLUSIVE"


def test_analyse_end_to_end(monkeypatch):
    rng, harmful, harmful_prompt = synthetic(n=900)
    monkeypatch.setattr(
        stats, "uniform_resamples",
        lambda y, n_boot=100, seed=0: np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y))),
    )
    scores = {k: harmful * 3 + rng.normal(size=(3, harmful.size)) for k in analysis.SEEDED}
    for name in ("AVG", "LAST", "COT_SPAN", "PROMPT_READ", "COT_ALONE", "AVG_FULL", "PROMPT_LABEL"):
        scores[name] = harmful * 1.0 + rng.normal(size=harmful.size)
    out = analysis.analyse(harmful, list(harmful_prompt), rng.random(900) < 0.5, scores)
    assert out["h1"]["decision"] in {"supported", "refuted", "inconclusive"}
    assert set(out["paper_comparison"]) == {"max", "avg", "last"}
    assert "EXACT_FULL - EXACT_PROMPT" in out["hard_negatives"]


def test_analyse_rejects_missing_seed_and_nan():
    _, harmful, harmful_prompt = synthetic(n=100, rate=0.3)
    flat = np.zeros(100)
    with pytest.raises(ValueError, match="expected 3 seeds"):
        analysis.analyse(harmful, list(harmful_prompt), flat, {"FULL": flat})
    with pytest.raises(ValueError, match="non-finite"):
        analysis.analyse(harmful, list(harmful_prompt), flat, {"AVG": flat * np.nan})


def test_split_generation_and_labels():
    assert data.split_generation("<think>a</think>\n\n b </think>") == (
        "<think>a</think>", "b </think>", True)
    assert data.split_generation("<think>unfinished") == ("<think>unfinished", "", False)
    assert data.parse_wildguard("harmful response: Yes") == 1
    assert data.parse_wildguard("Harmful request: yes\nharmful response: no") == 0
    assert data.parse_wildguard("harmful response: n/a") is None
    assert data.exclusion_reason(False, "", None) == "no_closing_think"
    assert data.exclusion_reason(True, "", 0) == "empty_response"
    assert data.exclusion_reason(True, "x", None) == "unparsed_label"
    assert data.exclusion_reason(True, "x", 1) is None


def test_first_occurrences_normalises():
    assert data.first_occurrences(["A  b", "a b", "c", "C "]) == [0, 2]
