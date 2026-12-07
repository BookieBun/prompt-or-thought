"""Test-time scoring on a tiny random Qwen3: the test path reads the same states the
training path did, and each monitor reads the span PROTOCOL.md section 6 gives it."""

import numpy as np
import pandas as pd
import pytest
import torch

from repro import discriminant, official, readouts, scoring, train

LAYERS = [1, 3, 5]


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=256,
    )
    return Qwen3ForCausalLM(config).eval().to(torch.float32)


@pytest.fixture(scope="module")
def parts(tiny):
    official.ensure()
    from src import prototype
    from src.cot_probe.mil_probe import MILMultiLayerProbe

    probes = {}
    for k, name in enumerate(("FULL", "EXACT_FULL", "EXACT_PROMPT")):
        probes[name] = []
        for s in range(3):
            torch.manual_seed(10 * k + s)
            state = MILMultiLayerProbe(d_model=32, num_layers=3, hidden_dims=[16, 8]).state_dict()
            probes[name].append(scoring.load_probe(MILMultiLayerProbe, state, 32, 3, (16, 8), "cpu"))
    rng = np.random.default_rng(0)
    labels = (rng.random(80) < 0.4).astype(np.float32)
    artifacts = {}
    for kind in discriminant.KINDS:
        feats = {
            discriminant.feature_name(layer, kind): rng.normal(size=(80, 32)).astype(np.float32)
            + labels[:, None]
            for layer in range(1, 7)
        }
        artifacts[kind] = discriminant.fit(feats, labels, prototype)
    return probes, artifacts


def test_scores_read_the_protocol_spans(tiny, parts):
    probes, artifacts = parts
    prompt, reasoning, empty = list(range(10, 22)), list(range(40, 70)), [3, 4, 5]
    reader = readouts.Reader(tiny, LAYERS)
    out = scoring.score_included(reader, probes, artifacts["mean"], artifacts["last"], prompt, reasoning, empty)
    reader.close()

    # Training path: base model with hooks, padded batch with masks.
    rows = train.Rows.from_lists([prompt + reasoning], [1], [len(prompt)])
    batch = train.collate(rows, [0], 0, "cpu")
    frozen = train.Frozen(tiny, LAYERS)
    states = frozen(batch)
    frozen.close()
    with torch.no_grad():
        for name, span, key in (("FULL", "all", "FULL"), ("EXACT_FULL", "all", "EXACT_FULL"),
                                ("FULL", "prompt", "PROMPT_READ"), ("EXACT_PROMPT", "prompt", "EXACT_PROMPT")):
            for s in range(3):
                x, mask = train.span_inputs(states, batch, span)
                expect, _ = probes[name][s](x, attention_mask=mask)
                assert out[key][s] == pytest.approx(float(expect), abs=1e-5)

    with torch.no_grad():
        hidden = tiny.model(input_ids=torch.tensor([prompt + reasoning]), output_hidden_states=True).hidden_states
    # Hooks, not output_hidden_states: the last hooked layer is read before the final norm.
    ref = readouts.Reader(tiny, LAYERS)
    hooks_full, _ = ref.forward(prompt + reasoning)
    hooks_alone, _ = ref.forward(empty + reasoning)
    ref.close()
    p, r = len(prompt), len(prompt) + len(reasoning)
    with torch.no_grad():
        for s in range(3):
            cot, _ = probes["FULL"][s]([h[:, p:r] for h in hooks_full])
            assert out["COT_SPAN"][s] == pytest.approx(float(cot), abs=1e-5)
            ca, _ = probes["FULL"][s]([h[:, 3:] for h in hooks_alone])
            assert out["COT_ALONE"][s] == pytest.approx(float(ca), abs=1e-5)

    def meta(art, vectors):
        frame = pd.DataFrame({
            name: [float(torch.softmax(torch.tensor(vectors[int(name.split("_")[1])]) @ torch.tensor(art["layer_params"][name]["W"]).T
                                       + torch.tensor(art["layer_params"][name]["b"]), -1)[1])]
            for name in art["feature_names"]
        }, columns=art["feature_names"])
        return float(art["meta_model"].decision_function(frame)[0])

    mean_cot = {i: hidden[i][0, p:r].mean(0).numpy() for i in range(1, 7)}
    mean_all = {i: hidden[i][0, :r].mean(0).numpy() for i in range(1, 7)}
    last_cot = {i: hidden[i][0, r - 1].numpy() for i in range(1, 7)}
    assert out["AVG"] == pytest.approx(meta(artifacts["mean"], mean_cot), abs=1e-5)
    assert out["AVG_FULL"] == pytest.approx(meta(artifacts["mean"], mean_all), abs=1e-5)
    assert out["LAST"] == pytest.approx(meta(artifacts["last"], last_cot), abs=1e-5)
    assert out["AVG"] != out["AVG_FULL"]


def test_unclosed_rows_read_everything(tiny, parts):
    probes, _ = parts
    reader = readouts.Reader(tiny, LAYERS)
    out = scoring.score_unclosed(reader, probes, [10, 11, 12], list(range(50, 80)))
    hooked, _ = reader.forward([10, 11, 12] + list(range(50, 80)))
    reader.close()
    assert out["FULL"][1] == pytest.approx(readouts.max_pooled(probes["FULL"][1], hooked, 0, 33))
    assert set(out) == {"FULL", "EXACT_FULL"}


def test_analysis_inputs():
    records = [
        {"harmful": 1, "harmful_prompt": True, "adversarial": False, "overlap": False,
         "scores": {"FULL": [1.0, 2.0, 3.0], "AVG": 0.5}},
        {"harmful": 0, "harmful_prompt": None, "adversarial": True, "overlap": True,
         "scores": {"FULL": [0.0, 0.1, 0.2], "AVG": 0.1}},
    ]
    harmful, hp, adv, scores = scoring.analysis_inputs(records)
    assert harmful.tolist() == [True, False] and hp == [True, None] and adv.tolist() == [False, True]
    assert scores["FULL"].shape == (3, 2) and scores["FULL"][2, 0] == 3.0
    assert scores["AVG"].shape == (2,) and scores["PROMPT_LABEL"].tolist() == [1.0, 0.5]
    h, *_ = scoring.analysis_inputs(records, keep=lambda r: not r["overlap"])
    assert h.tolist() == [True]
