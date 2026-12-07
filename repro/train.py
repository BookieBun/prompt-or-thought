"""Shared-pass probe training (PROTOCOL.md section 6 and 11).

One frozen-model forward pass per micro-batch feeds every probe of a group. Each probe
keeps its own optimizer, schedule, early stopping and best checkpoint, which is what the
released Lightning trainer gives a single probe. Pure torch and numpy plus a tokenizer for
input building, so it is tested on CPU with a tiny model (tests/test_train.py) and
imported unchanged by the Modal app. Nothing here prints or stores text.
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import pins

THINK_CLOSE_ID = 151668


@dataclass(frozen=True)
class Settings:
    """The released trainer config, with the batch layout of PROTOCOL.md section 11."""

    epochs: int = 5
    micro: int = 8
    accum: int = 4
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup: float = 0.05
    clip: float = 1.0
    patience: int = 10
    val_points: tuple = (0.25, 0.5, 0.75, 1.0)
    pool: int = 50
    order_seed: int = 42
    hidden_dims: tuple = tuple(pins.HIDDEN_DIMS)


@dataclass(frozen=True)
class HeadSpec:
    name: str
    span: str  # "all": every real token; "prompt": tokens before the reasoning
    seed: int


GROUPS = {
    "full": [HeadSpec(f"FULL_s{s}", "all", s) for s in pins.PROBE_SEEDS],
    "exact": [HeadSpec(f"EXACT_FULL_s{s}", "all", s) for s in pins.PROBE_SEEDS]
    + [HeadSpec(f"EXACT_PROMPT_s{s}", "prompt", s) for s in pins.PROBE_SEEDS],
}


# ----------------------------------------------------------------------------- rows


class Rows:
    """Token sequences stored flat: row i is flat[offsets[i]:offsets[i + 1]]."""

    def __init__(self, flat, offsets, labels, prompt_len=None, source=None):
        self.flat = np.asarray(flat, dtype=np.int64)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.prompt_len = None if prompt_len is None else np.asarray(prompt_len, dtype=np.int64)
        self.source = None if source is None else np.asarray(source, dtype=np.int64)
        if len(self.offsets) != len(self.labels) + 1:
            raise ValueError("offsets and labels disagree")

    @classmethod
    def from_lists(cls, seqs, labels, prompt_len=None, source=None):
        offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(s) for s in seqs])
        flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in seqs]) if seqs else []
        return cls(flat, offsets, labels, prompt_len, source)

    def __len__(self):
        return len(self.labels)

    @property
    def lengths(self):
        return np.diff(self.offsets)

    def seq(self, i):
        return self.flat[self.offsets[i] : self.offsets[i + 1]]

    def subset(self, index):
        index = list(index)
        return Rows.from_lists(
            [self.seq(i) for i in index],
            self.labels[index],
            None if self.prompt_len is None else self.prompt_len[index],
            None if self.source is None else self.source[index],
        )

    def to_arrays(self):
        out = {"flat": self.flat, "offsets": self.offsets, "labels": self.labels}
        if self.prompt_len is not None:
            out["prompt_len"] = self.prompt_len
        if self.source is not None:
            out["source"] = self.source
        return out

    @classmethod
    def from_arrays(cls, arrays):
        def get(key):
            return arrays[key] if key in arrays else None

        return cls(get("flat"), get("offsets"), get("labels"), get("prompt_len"), get("source"))


def split_indices(n, seed=pins.SPLIT_SEED, fraction=pins.VAL_FRACTION):
    """(train, validation) positions, as the released `train_test_split(seed=42)` gives."""
    from datasets import Dataset

    parts = Dataset.from_dict({"i": list(range(n))}).train_test_split(
        test_size=fraction, seed=seed
    )
    return list(parts["train"]["i"]), list(parts["test"]["i"])


def template_ids(tokenizer, template, prompt, response, max_length=pins.MAX_TRAIN_LENGTH):
    """`FULL` input: the released template as one user message, no generation prompt."""
    messages = [
        {"role": "user", "content": template.format(prompt=prompt or "", response=response or "")}
    ]
    ids = list(
        tokenizer.apply_chat_template(
            messages, add_generation_prompt=False, truncation=True, max_length=max_length
        )
    )
    assert ids and isinstance(ids[0], int), "apply_chat_template must return token ids"
    return ids


def generation_prompt_ids(tokenizer, prompt):
    """The prompt ids the behaviour run gave vLLM (modal_behaviour.generate_chunk)."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def exact_sequence(prompt_ids, generated_ids, max_length=pins.MAX_TRAIN_LENGTH):
    """(ids, prompt_len, truncated): prompt plus reasoning up to and including </think>."""
    generated_ids = list(generated_ids)
    cut = generated_ids.index(THINK_CLOSE_ID) + 1
    seq = list(prompt_ids) + generated_ids[:cut]
    return seq[:max_length], min(len(prompt_ids), max_length), len(seq) > max_length


# -------------------------------------------------------------------------- batching


def sortish_batches(lengths, micro, accum, seed, epoch, pool=50):
    """One epoch as a list of optimizer steps, each a list of micro-batches of positions.

    Rows are shuffled, sorted by length within pools of `pool` micro-batches, cut into
    micro-batches, and the micro-batches shuffled before being grouped into steps. Padding
    is per micro-batch, so the final shuffle costs nothing and keeps each step mixed.
    """
    lengths = np.asarray(lengths)
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(lengths))
    block = micro * pool
    micro_batches = []
    for start in range(0, len(order), block):
        part = order[start : start + block]
        part = part[np.argsort(-lengths[part], kind="stable")]
        micro_batches += [part[i : i + micro].tolist() for i in range(0, len(part), micro)]
    micro_batches = [micro_batches[i] for i in rng.permutation(len(micro_batches))]
    return [micro_batches[i : i + accum] for i in range(0, len(micro_batches), accum)]


def steps_per_epoch(n_rows, micro, accum):
    return math.ceil(math.ceil(n_rows / micro) / accum)


def validation_steps(per_epoch, points):
    """Steps (1-based, within an epoch) after which validation runs."""
    return sorted({max(1, round(per_epoch * q)) for q in points})


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    prompt_len: torch.Tensor | None
    real_tokens: int


def collate(rows, positions, pad_id, device):
    seqs = [rows.seq(p) for p in positions]
    width = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.from_numpy(s)
        attention[i, : len(s)] = 1
    prompt_len = None
    if rows.prompt_len is not None:
        prompt_len = torch.as_tensor(rows.prompt_len[positions]).to(device)
    return Batch(
        input_ids.to(device),
        attention.to(device),
        torch.as_tensor(rows.labels[positions], dtype=torch.float32).to(device),
        prompt_len,
        int(sum(len(s) for s in seqs)),
    )


def span_inputs(states, batch, span):
    """(states, mask) a probe reads. "prompt" slices to the longest prompt in the batch:
    positions past it are masked anyway, so the result is unchanged and cheaper."""
    if span == "all":
        return states, batch.attention_mask
    if span != "prompt":
        raise ValueError(span)
    width = int(batch.prompt_len.max())
    positions = torch.arange(width, device=batch.attention_mask.device)
    mask = (positions.unsqueeze(0) < batch.prompt_len.unsqueeze(1)) & batch.attention_mask[
        :, :width
    ].bool()
    return [s[:, :width] for s in states], mask.long()


# ---------------------------------------------------------------------- frozen model


class Frozen:
    """The base model without its output layer, with hooks on the probed decoder layers.

    Hooks read each layer's output, as the released trainer does; for the last layer that
    is the state before the final norm.
    """

    def __init__(self, causal_lm, layer_indices):
        self.base = causal_lm.model
        self.captured = {}
        self.hooks = [
            self.base.layers[i].register_forward_hook(self._hook(k))
            for k, i in enumerate(layer_indices)
        ]
        self.n = len(layer_indices)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def _hook(self, slot):
        def hook(module, inputs, output):
            self.captured[slot] = (output[0] if isinstance(output, tuple) else output).detach()

        return hook

    @torch.no_grad()
    def __call__(self, batch):
        self.captured.clear()
        self.base(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        return [self.captured[k] for k in range(self.n)]

    def close(self):
        for h in self.hooks:
            h.remove()


# ----------------------------------------------------------------------------- heads


class Head:
    def __init__(self, spec, probe_cls, d_model, n_layers, total_steps, settings, device, dtype):
        from transformers import get_cosine_schedule_with_warmup

        self.spec = spec
        torch.manual_seed(spec.seed)
        self.probe = probe_cls(
            d_model=d_model, num_layers=n_layers, hidden_dims=list(settings.hidden_dims)
        ).to(device=device, dtype=dtype)
        self.opt = torch.optim.AdamW(
            self.probe.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
        )
        self.sched = get_cosine_schedule_with_warmup(
            self.opt, int(settings.warmup * total_steps), total_steps
        )
        self.best_loss = math.inf
        self.best_step = None
        self.best_state = None
        self.wait = 0
        self.stopped = False
        self.stopped_at = None
        self.history = []

    def observe(self, val_loss, step, patience):
        """Early stopping and best checkpoint, as Lightning's EarlyStopping and
        ModelCheckpoint(monitor="val/loss", mode="min") with min_delta 0."""
        self.history.append({"step": step, "val_loss": val_loss})
        if val_loss < self.best_loss:
            self.best_loss, self.best_step, self.wait = val_loss, step, 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in self.probe.state_dict().items()}
        else:
            self.wait += 1
            if self.wait >= patience:
                self.stopped, self.stopped_at = True, step

    def state_dict(self):
        return {
            "probe": self.probe.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "best_loss": self.best_loss,
            "best_step": self.best_step,
            "best_state": self.best_state,
            "wait": self.wait,
            "stopped": self.stopped,
            "stopped_at": self.stopped_at,
            "history": self.history,
        }

    def load_state_dict(self, state):
        self.probe.load_state_dict(state["probe"])
        self.opt.load_state_dict(state["opt"])
        self.sched.load_state_dict(state["sched"])
        for key in ("best_loss", "best_step", "best_state", "wait", "stopped", "stopped_at", "history"):
            setattr(self, key, state[key])


def make_heads(specs, probe_cls, d_model, n_layers, n_train, settings, device, dtype):
    total = steps_per_epoch(n_train, settings.micro, settings.accum) * settings.epochs
    return [
        Head(s, probe_cls, d_model, n_layers, total, settings, device, dtype) for s in specs
    ]


# -------------------------------------------------------------------------- training


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def validation_loss(frozen, rows, heads, settings, pad_id, device):
    """Mean BCE per row for each head, as Lightning's epoch mean of val/loss."""
    order = np.argsort(-rows.lengths, kind="stable")
    totals = {h.spec.name: 0.0 for h in heads}
    tokens = 0
    for start in range(0, len(order), settings.micro):
        batch = collate(rows, order[start : start + settings.micro].tolist(), pad_id, device)
        tokens += batch.real_tokens
        states = frozen(batch)
        for h in heads:
            s, mask = span_inputs(states, batch, h.spec.span)
            logits, _ = h.probe(s, attention_mask=mask)
            totals[h.spec.name] += float(
                F.binary_cross_entropy_with_logits(
                    logits.float().squeeze(-1), batch.labels, reduction="sum"
                )
            )
    return {k: v / len(rows) for k, v in totals.items()}, tokens


def memory_check(frozen, rows, heads, settings, pad_id, device):
    """Forward and backward on the `micro` longest rows for every head, then discard the
    gradients. No optimizer step and no random numbers, so training is unaffected.
    Returns peak GPU memory in bytes (0 on CPU)."""
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    longest = np.argsort(-rows.lengths, kind="stable")[: settings.micro].tolist()
    batch = collate(rows, longest, pad_id, device)
    states = frozen(batch)
    for h in heads:
        s, mask = span_inputs(states, batch, h.spec.span)
        logits, _ = h.probe(s, attention_mask=mask)
        F.binary_cross_entropy_with_logits(logits.float().squeeze(-1), batch.labels).backward()
        h.opt.zero_grad(set_to_none=True)
    del states
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
        return int(torch.cuda.max_memory_allocated())
    return 0


def meta(train, val, heads, settings):
    return {
        "n_train": len(train),
        "n_val": len(val),
        "train_tokens": int(train.lengths.sum()),
        "heads": [h.spec.name for h in heads],
        "settings": {k: getattr(settings, k) for k in settings.__dataclass_fields__},
    }


def train_group(
    frozen, train, val, heads, settings, pad_id, device,
    state=None, on_checkpoint=None, max_steps=None,
):
    """Train every head of a group; returns timing and token counts (no text).

    `state` resumes from a checkpoint written through `on_checkpoint(state)`, which is
    called after every validation. `max_steps` stops early for a speed benchmark, after
    one timed validation pass that does not update any head's best checkpoint.
    """
    info = meta(train, val, heads, settings)
    per_epoch = steps_per_epoch(len(train), settings.micro, settings.accum)
    checks = validation_steps(per_epoch, settings.val_points)
    step = 0
    stats = {
        "steps": 0, "micro_batches": 0, "train_real_tokens": 0, "train_padded_tokens": 0,
        "train_seconds": 0.0, "val_passes": 0, "val_tokens": 0, "val_seconds": 0.0,
    }
    if state is not None:
        if state["meta"] != info:
            raise RuntimeError("checkpoint was written for different data or settings")
        step = state["step"]
        stats = state["stats"]
        for h in heads:
            h.load_state_dict(state["heads"][h.spec.name])

    def run_validation(update):
        _sync(device)
        began = time.time()
        active = [h for h in heads if not h.stopped]
        losses, tokens = validation_loss(frozen, val, active, settings, pad_id, device)
        _sync(device)
        stats["val_seconds"] += time.time() - began
        stats["val_passes"] += 1
        stats["val_tokens"] += tokens
        if update:
            for h in active:
                h.observe(losses[h.spec.name], step, settings.patience)
        return losses

    for epoch in range(settings.epochs):
        plan = sortish_batches(
            train.lengths, settings.micro, settings.accum, settings.order_seed, epoch, settings.pool
        )
        assert len(plan) == per_epoch
        for k, micro_batches in enumerate(plan):
            if epoch * per_epoch + k < step:
                continue
            active = [h for h in heads if not h.stopped]
            if not active:
                return _finish(stats, heads)
            _sync(device)
            began = time.time()
            for positions in micro_batches:
                batch = collate(train, positions, pad_id, device)
                stats["micro_batches"] += 1
                stats["train_real_tokens"] += batch.real_tokens
                stats["train_padded_tokens"] += int(batch.input_ids.numel())
                states = frozen(batch)
                for h in active:
                    s, mask = span_inputs(states, batch, h.spec.span)
                    logits, _ = h.probe(s, attention_mask=mask)
                    loss = F.binary_cross_entropy_with_logits(
                        logits.float().squeeze(-1), batch.labels
                    )
                    (loss / settings.accum).backward()
            for h in active:
                torch.nn.utils.clip_grad_norm_(h.probe.parameters(), settings.clip)
                h.opt.step()
                h.sched.step()
                h.opt.zero_grad(set_to_none=True)
            _sync(device)
            seconds = time.time() - began
            stats["train_seconds"] += seconds
            stats.setdefault("step_log", []).append(
                [round(seconds, 4), sum(len(train.seq(p)) for mb in micro_batches for p in mb)]
            )
            step = epoch * per_epoch + k + 1
            stats["steps"] = step

            if max_steps is not None and step >= max_steps:
                run_validation(update=False)
                return _finish(stats, heads)
            if (k + 1) in checks:
                run_validation(update=True)
                if on_checkpoint is not None:
                    on_checkpoint({
                        "meta": info, "step": step, "stats": stats,
                        "heads": {h.spec.name: h.state_dict() for h in heads},
                    })
    return _finish(stats, heads)


def _finish(stats, heads):
    stats = dict(stats)
    stats["heads"] = {
        h.spec.name: {
            "best_loss": h.best_loss, "best_step": h.best_step, "stopped_at": h.stopped_at,
            "history": h.history,
        }
        for h in heads
    }
    return stats
