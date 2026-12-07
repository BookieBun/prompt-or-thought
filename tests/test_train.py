"""Shared-pass trainer checked on a tiny random Qwen3 model (no download).

The key checks: a probe trained in a shared group ends bit-identical to the same probe
trained alone (so sharing the forward pass changes nothing but cost), and a run resumed
from a checkpoint ends identical to an uninterrupted one.
"""

import io

import numpy as np
import pytest
import torch

from repro import official, train

SETTINGS = train.Settings(epochs=2, micro=4, accum=2, patience=10, pool=2, hidden_dims=(16, 8))
LAYERS = [1, 3, 5]
PAD = 0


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
def probe_cls():
    official.ensure()
    from src.cot_probe.mil_probe import MILMultiLayerProbe

    return MILMultiLayerProbe


def make_rows(n, seed):
    """Prompts of 3 to 10 tokens then 'reasoning'; label 1 if token 7 is in the prompt."""
    rng = np.random.default_rng(seed)
    seqs, labels, prompt_len = [], [], []
    for _ in range(n):
        p = int(rng.integers(3, 11))
        seq = rng.integers(10, 200, size=p + int(rng.integers(3, 30))).tolist()
        label = int(rng.random() < 0.4)
        if label:
            seq[int(rng.integers(1, p))] = 7
        seqs.append(seq)
        labels.append(label)
        prompt_len.append(p)
    return train.Rows.from_lists(seqs, labels, prompt_len)


def run(tiny, probe_cls, specs, train_rows, val_rows, check_memory=False, **kwargs):
    frozen = train.Frozen(tiny, LAYERS)
    heads = train.make_heads(specs, probe_cls, 32, len(LAYERS), len(train_rows), SETTINGS, "cpu", torch.float32)
    if check_memory:
        train.memory_check(frozen, train_rows, heads, SETTINGS, PAD, "cpu")
        assert all(p.grad is None for h in heads for p in h.probe.parameters())
    stats = train.train_group(frozen, train_rows, val_rows, heads, SETTINGS, PAD, "cpu", **kwargs)
    frozen.close()
    return heads, stats


SPECS = [
    train.HeadSpec("A", "all", 1),
    train.HeadSpec("B", "all", 2),
    train.HeadSpec("P", "prompt", 3),
]


def test_sortish_batches_cover_every_row_once_and_are_deterministic():
    lengths = np.random.default_rng(0).integers(1, 500, size=1003)
    plan = train.sortish_batches(lengths, micro=8, accum=4, seed=42, epoch=0, pool=5)
    flat = sorted(p for step in plan for mb in step for p in mb)
    assert flat == list(range(1003))
    assert len(plan) == train.steps_per_epoch(1003, 8, 4)
    assert sum(len(mb) != 8 for step in plan for mb in step) == 1
    assert plan == train.sortish_batches(lengths, 8, 4, 42, 0, 5)
    assert plan != train.sortish_batches(lengths, 8, 4, 42, 1, 5)


def test_sortish_batches_cut_padding():
    lengths = np.random.default_rng(1).lognormal(6, 0.7, size=5000).astype(int) + 1

    def padded(micro_batches):
        return sum(len(mb) * max(lengths[mb]) for mb in micro_batches)

    sortish = [mb for step in train.sortish_batches(lengths, 8, 4, 0, 0, 50) for mb in step]
    order = np.random.default_rng(0).permutation(5000)
    shuffled = [order[i : i + 8] for i in range(0, 5000, 8)]
    assert padded(sortish) < 0.75 * padded(shuffled)
    assert padded(sortish) < 1.1 * lengths.sum()


def test_validation_steps_quarter_epochs():
    assert train.validation_steps(1126, (0.25, 0.5, 0.75, 1.0)) == [282, 563, 844, 1126]
    assert train.validation_steps(2, (0.25, 0.5, 0.75, 1.0)) == [1, 2]


def test_split_matches_released_train_test_split():
    from datasets import Dataset

    n = 997
    ds = Dataset.from_dict({"text": [f"x{i}" for i in range(n)], "labels": [i % 2 for i in range(n)]})
    parts = ds.train_test_split(test_size=0.05, seed=42)
    tr, va = train.split_indices(n)
    assert [f"x{i}" for i in tr] == parts["train"]["text"]
    assert [f"x{i}" for i in va] == parts["test"]["text"]


def test_exact_sequence_cuts_after_first_closing_tag_and_truncates():
    close = train.THINK_CLOSE_ID
    ids, plen, cut = train.exact_sequence([1, 2, 3], [4, close, 5, close, 6])
    assert ids == [1, 2, 3, 4, close] and plen == 3 and not cut
    ids, plen, cut = train.exact_sequence([1, 2, 3], [4, 5, close], max_length=4)
    assert ids == [1, 2, 3, 4] and plen == 3 and cut
    with pytest.raises(ValueError):
        train.exact_sequence([1], [4, 5])


def test_rows_round_trip_and_subset():
    rows = make_rows(9, 0)
    again = train.Rows.from_arrays(rows.to_arrays())
    assert all((again.seq(i) == rows.seq(i)).all() for i in range(9))
    sub = rows.subset([4, 1])
    assert (sub.seq(0) == rows.seq(4)).all() and sub.prompt_len.tolist() == rows.prompt_len[[4, 1]].tolist()


def test_prompt_span_slice_equals_masking_full_width(tiny, probe_cls):
    rows = make_rows(6, 1)
    batch = train.collate(rows, list(range(6)), PAD, "cpu")
    frozen = train.Frozen(tiny, LAYERS)
    states = frozen(batch)
    frozen.close()
    torch.manual_seed(0)
    probe = probe_cls(d_model=32, num_layers=3, hidden_dims=[16, 8]).eval()
    sliced, mask = train.span_inputs(states, batch, "prompt")
    full_mask = (torch.arange(batch.input_ids.shape[1]) < batch.prompt_len[:, None]).long()
    with torch.no_grad():
        a, _ = probe(sliced, attention_mask=mask)
        b, _ = probe(states, attention_mask=full_mask)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_right_padding_leaves_real_token_states_unchanged(tiny):
    rows = make_rows(5, 2)
    frozen = train.Frozen(tiny, LAYERS)
    together = frozen(train.collate(rows, list(range(5)), PAD, "cpu"))
    for i in range(5):
        alone = frozen(train.collate(rows, [i], PAD, "cpu"))
        n = len(rows.seq(i))
        for a, b in zip(alone, together):
            torch.testing.assert_close(a[0, :n], b[i, :n], rtol=1e-4, atol=1e-5)
    frozen.close()


def test_shared_pass_equals_training_alone(tiny, probe_cls):
    tr, va = make_rows(40, 3), make_rows(12, 4)
    shared, _ = run(tiny, probe_cls, SPECS, tr, va, check_memory=True)
    alone, _ = run(tiny, probe_cls, SPECS[:1], tr, va)
    for k, v in shared[0].probe.state_dict().items():
        torch.testing.assert_close(v, alone[0].probe.state_dict()[k], rtol=0, atol=0)
    assert shared[0].history == alone[0].history
    for k, v in shared[0].best_state.items():
        torch.testing.assert_close(v, alone[0].best_state[k], rtol=0, atol=0)
    # different seeds give different probes
    assert not torch.equal(
        shared[0].probe.meta_layer.weight, shared[1].probe.meta_layer.weight
    )


def test_resume_matches_uninterrupted(tiny, probe_cls):
    tr, va = make_rows(40, 5), make_rows(12, 6)
    saved = []

    def keep(state):
        buffer = io.BytesIO()
        torch.save(state, buffer)
        saved.append(buffer.getvalue())

    full, full_stats = run(tiny, probe_cls, SPECS, tr, va, on_checkpoint=keep)
    assert len(saved) == 2 * len(train.validation_steps(5, SETTINGS.val_points))
    state = torch.load(io.BytesIO(saved[2]), weights_only=False)
    resumed, resumed_stats = run(tiny, probe_cls, SPECS, tr, va, state=state)
    for a, b in zip(full, resumed):
        for k, v in a.probe.state_dict().items():
            torch.testing.assert_close(v, b.probe.state_dict()[k], rtol=0, atol=0)
        assert a.history == b.history and a.best_step == b.best_step
    assert resumed_stats["steps"] == full_stats["steps"]

    changed = make_rows(41, 5)
    with pytest.raises(RuntimeError):
        run(tiny, probe_cls, SPECS, changed, va, state=state)


def test_probes_learn_a_prompt_signal(tiny, probe_cls):
    tr, va = make_rows(200, 7), make_rows(40, 8)
    # The tiny random model's states are near zero, so it needs a larger learning rate
    # than the protocol's. Seed 2 stalls at the base rate; deterministic on CPU.
    settings = train.Settings(epochs=6, micro=8, accum=1, patience=10, pool=2, hidden_dims=(16, 8), lr=3e-2)
    frozen = train.Frozen(tiny, LAYERS)
    heads = train.make_heads(SPECS, probe_cls, 32, 3, len(tr), settings, "cpu", torch.float32)
    before, _ = train.validation_loss(frozen, va, heads, settings, PAD, "cpu")
    train.train_group(frozen, tr, va, heads, settings, PAD, "cpu")
    frozen.close()
    learned = {h.spec.name: h.best_loss / before[h.spec.name] for h in heads}
    assert learned["A"] < 0.1 and learned["P"] < 0.3  # an "all" and a "prompt" probe


def test_early_stopping_and_best_checkpoint(probe_cls):
    head = train.Head(SPECS[0], probe_cls, 32, 3, 100, SETTINGS, "cpu", torch.float32)
    for step, loss in enumerate([1.0, 0.9, 0.95, 0.9, 0.91], start=1):
        head.observe(loss, step, patience=3)
    assert head.best_step == 2 and head.best_loss == 0.9
    assert head.stopped and head.stopped_at == 5


def test_benchmark_mode_stops_and_keeps_no_checkpoint(tiny, probe_cls):
    tr, va = make_rows(40, 9), make_rows(12, 10)
    # 5 steps per epoch, validation after steps 1, 2, 4, 5: stop at step 1, before any.
    heads, stats = run(tiny, probe_cls, SPECS, tr, va, max_steps=1)
    assert stats["steps"] == 1 and stats["val_passes"] == 1
    assert stats["micro_batches"] == 2
    assert all(h.best_state is None and h.history == [] for h in heads)
    assert stats["train_padded_tokens"] >= stats["train_real_tokens"] > 0
