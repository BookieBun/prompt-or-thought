"""AVG and LAST probes: our extraction and fit against the authors' code."""

import pickle

import numpy as np
import pytest
import torch

from repro import discriminant, official, train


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


def test_pooled_matches_unpadded_rows(tiny):
    rng = np.random.default_rng(0)
    seqs = [rng.integers(1, 200, size=n).tolist() for n in (5, 17, 9)]
    rows = train.Rows.from_lists(seqs, [0, 1, 0])
    batch = train.collate(rows, [0, 1, 2], 0, "cpu")
    with torch.no_grad():
        out = tiny.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                         output_hidden_states=True)
    pooled = discriminant.pooled(out.hidden_states, batch.attention_mask)
    assert pooled["mean"].shape == (6, 3, 32) and pooled["last"].shape == (6, 3, 32)
    for i, s in enumerate(seqs):
        with torch.no_grad():
            alone = tiny.model(input_ids=torch.tensor([s]), output_hidden_states=True).hidden_states
        for layer in range(1, 7):
            h = alone[layer][0].to(torch.float32)
            np.testing.assert_allclose(pooled["mean"][layer - 1, i], h.mean(0).numpy(), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(pooled["last"][layer - 1, i], h[-1].numpy(), rtol=1e-4, atol=1e-5)


def _write_release_parquet(folder, name, features, labels):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("labels", pa.float32()), ("hidden_state", pa.list_(pa.float32()))])
    table = pa.Table.from_arrays(
        [pa.array(labels, type=pa.float32()), pa.array(list(features), type=pa.list_(pa.float32()))],
        schema=schema,
    )
    pq.write_table(table, folder / name)


@pytest.mark.parametrize("kind", discriminant.KINDS)
def test_fit_equals_released_main(tmp_path, kind):
    official.ensure()
    script = official.load_script("scripts/cot_eval/train_multilayer_probe.py")
    from src import prototype

    rng = np.random.default_rng(1)
    n, d = 160, 12
    labels = (rng.random(n) < 0.3).astype(np.float32)
    features = {}
    for layer in (0, 1, 2, 3, 10, 11):  # 0 is the embedding layer, which the release drops
        x = rng.normal(size=(n, d)).astype(np.float32) + labels[:, None] * rng.normal(size=d).astype(np.float32) * layer / 5
        name = discriminant.feature_name(layer, kind)
        _write_release_parquet(tmp_path, name, x, labels)
        if layer:
            features[name] = x
    save = tmp_path / "probe"
    script.main(
        train_hidden_states_folder=tmp_path, save_folder=save,
        use_mean_representation=kind == "mean", token_id=0 if kind == "last" else None,
    )
    with open(save / "multilayer_probe.pkl", "rb") as f:
        theirs = pickle.load(f)
    ours = discriminant.fit(features, labels, prototype)

    assert ours["feature_names"] == theirs["feature_names"]
    for name in ours["feature_names"]:
        np.testing.assert_allclose(ours["layer_params"][name]["W"], theirs["layer_params"][name]["W"], rtol=1e-6)
        np.testing.assert_allclose(ours["layer_params"][name]["b"], theirs["layer_params"][name]["b"], rtol=1e-6)
    np.testing.assert_allclose(ours["meta_model"][-1].coef_, theirs["meta_model"][-1].coef_, rtol=1e-6, atol=1e-9)
    assert ours["meta_model"][-1].C_[0] == theirs["meta_model"][-1].C_[0]
