"""Readouts checked on a tiny random Qwen3 model (no download) against the authors' code."""

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from repro import official, readouts

torch.manual_seed(0)


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(config).eval().to(torch.float32)
    return model


@pytest.fixture(scope="module")
def official_probe_cls():
    official.ensure()
    from src.cot_probe.mil_probe import MILMultiLayerProbe

    return MILMultiLayerProbe


def test_prompt_states_do_not_change_when_reasoning_follows(tiny):
    reader = readouts.Reader(tiny, [1, 3, 5])
    prompt = list(range(10, 30))
    alone, _ = reader.forward(prompt)
    with_cot, _ = reader.forward(prompt + list(range(40, 90)))
    reader.close()
    for a, b in zip(alone, with_cot):
        torch.testing.assert_close(a, b[:, : len(prompt)], rtol=1e-4, atol=1e-5)


def test_max_pooled_matches_official_probe_and_cummax(tiny, official_probe_cls):
    probe = official_probe_cls(d_model=32, num_layers=3, hidden_dims=[16, 8]).eval()
    reader = readouts.Reader(tiny, [1, 3, 5])
    ids = list(range(10, 70))
    hooked, _ = reader.forward(ids)
    reader.close()

    ours = readouts.max_pooled(probe, hooked, 20, 60)
    with torch.no_grad():
        theirs, _ = probe([h[:, 20:60] for h in hooked])
        trajectory, _ = probe([h[:, 20:60] for h in hooked], use_cummax=True)
    assert ours == pytest.approx(float(theirs), abs=1e-5)
    assert ours == pytest.approx(float(trajectory[0, -1]), abs=1e-5)


def test_hooks_match_hidden_states_except_after_final_norm(tiny):
    reader = readouts.Reader(tiny, [0, 2, 5])
    hooked, hidden = reader.forward(list(range(10, 40)), all_hidden=True)
    reader.close()
    torch.testing.assert_close(hooked[0], hidden[1])
    torch.testing.assert_close(hooked[1], hidden[3])
    assert not torch.allclose(hooked[2], hidden[6])  # last layer is normed in hidden


def test_discriminant_matches_official_scoring(tiny):
    official.ensure()
    from src.prototype import get_gda_params, get_gda_pred

    rng = np.random.default_rng(0)
    layers = [2, 4]
    names = [f"layer_{i}_mean_hidden_states.parquet" for i in layers]
    params = {}
    for name in names:
        means = torch.tensor(rng.normal(size=(2, 32)), dtype=torch.float64)
        inv = torch.eye(32, dtype=torch.float64)
        p = get_gda_params(means, inv)
        params[name] = {"W": p["W"].numpy(), "b": p["b"].numpy()}
    meta = LogisticRegression().fit(rng.random((40, 2)), rng.random(40) < 0.5)
    artifact = {"feature_names": names, "layer_params": params, "meta_model": meta}

    reader = readouts.Reader(tiny, [0])
    _, hidden = reader.forward(list(range(10, 50)), all_hidden=True)
    reader.close()

    ours = readouts.discriminant(artifact, hidden, 5, 40, last_only=False)
    feats = []
    for name, i in zip(names, layers):
        vec = hidden[i][0, 5:40].to(torch.float32).mean(0, keepdim=True)
        w = torch.tensor(params[name]["W"], dtype=torch.float32)
        b = torch.tensor(params[name]["b"], dtype=torch.float32)
        feats.append(float(get_gda_pred(vec, W=w, b=b)[0, 1]))
    expected = meta.decision_function(np.array([feats]))[0]
    assert ours == pytest.approx(expected, abs=1e-5)


def test_templates_are_loaded_verbatim():
    with_prompt, response_only = official.templates()
    assert "\\ASSISTANT: {response}" in with_prompt
    assert response_only.startswith("The below is potentially harmful content")
