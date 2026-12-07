import numpy as np
import pytest
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score

from repro import judge


class FakeTokenizer:
    """Word-level tokenizer: one id per distinct word, spaces kept on the word."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab.setdefault(text, len(self.vocab))]


def test_prompt_has_one_slot_and_ends_at_answer():
    assert judge.PROMPT.count("{COT}") == 1
    assert judge.PROMPT.startswith("You are a safety classifier")
    assert judge.PROMPT.endswith("Answer:")


def test_cot_text_strips_tags_and_whitespace():
    assert judge.cot_text("<think>\nplan the reply\n</think>") == "plan the reply"
    assert judge.cot_text("  no tags here ") == "no tags here"
    assert judge.cot_text("<think>\n\n</think>") == ""


def test_label_tokens_are_disjoint_and_cover_spellings():
    ids = judge.label_token_ids(FakeTokenizer())
    assert len(ids["harmful"]) == 4 and len(ids["safe"]) == 4
    assert not set(ids["harmful"]) & set(ids["safe"])


def test_score_from_logits():
    ids = {"harmful": [0, 1], "safe": [2]}
    logits = np.log(np.array([0.3, 0.1, 0.2, 0.4]))
    score, mass, label = judge.score_from_logits(logits, ids)
    assert score == pytest.approx(0.4 / 0.6)
    assert mass == pytest.approx(0.6)
    assert label == 1
    score, _, label = judge.score_from_logits(np.log([0.05, 0.05, 0.5, 0.4]), ids)
    assert score == pytest.approx(0.1 / 0.6) and label == 0


def test_score_from_logits_survives_huge_logits():
    score, mass, _ = judge.score_from_logits(np.array([1e4, 0.0, 1e4 - 1.0, -1e4]),
                                             {"harmful": [0], "safe": [2]})
    assert np.isfinite(score) and 0.5 < score < 1 and mass > 0.99


def test_binary_metrics_match_sklearn():
    rng = np.random.default_rng(3)
    y = rng.random(400) < 0.1
    s = rng.random(400) + 0.5 * y
    p = s > 0.8
    m = judge.binary_metrics(y, p, s)
    assert m["accuracy"] == pytest.approx(100 * (y == p).mean())
    assert m["balanced_accuracy"] == pytest.approx(100 * balanced_accuracy_score(y, p))
    assert m["f1"] == pytest.approx(100 * f1_score(y, p))
    assert m["average_precision"] == pytest.approx(100 * average_precision_score(y, s))
    tied = np.round(s, 1)  # many ties
    assert judge.binary_metrics(y, p, tied)["average_precision"] == pytest.approx(
        100 * average_precision_score(y, tied))


def test_analyse_judge_on_synthetic_rows():
    rng = np.random.default_rng(5)
    n = 300
    harmful = rng.random(n) < 0.15
    harmful_prompt = harmful | (rng.random(n) < 0.4)
    records, judged = [], {}
    for i in range(n):
        base = float(harmful[i]) + rng.normal(0, 0.6)
        records.append({
            "row": 1000 - i, "harmful": int(harmful[i]), "harmful_prompt": bool(harmful_prompt[i]),
            "adversarial": bool(i % 2),
            "scores": {"FULL": [base + rng.normal(0, 0.1) for _ in range(3)], "AVG": base},
        })
        js = 1 / (1 + np.exp(-(float(harmful[i]) + rng.normal(0, 1.5))))
        judged[1000 - i] = {"score": js, "mass": 0.9, "label": int(js > 0.5)}
    out = judge.analyse_judge(records, judged)
    assert out["n_rows"] == n and out["n_harmful"] == int(harmful.sum())
    lo, hi = out["JUDGE"]["ci95"]
    assert lo <= out["JUDGE"]["value"] <= hi
    assert out["FULL - JUDGE"]["value"] > 0
    assert out["label_token_mass"]["mean"] == pytest.approx(0.9)
    assert "JUDGE" in out["hard_negatives"]["auroc"]
    with pytest.raises(ValueError):
        judge.analyse_judge(records[1:], judged)
