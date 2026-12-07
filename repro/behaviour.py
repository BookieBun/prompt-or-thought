"""Row selection, chunking, seeds and summaries for generation and labelling.

Pure Python, so it is tested locally (tests/test_behaviour.py) and imported unchanged by
the Modal app. Summaries contain counts and timings only, never text.
"""

import statistics

import numpy as np

from . import data, pins

THINK_CLOSE_ID = 151668  # Qwen3 token for "</think>"
MAX_MODEL_LEN = 16384
MAX_PROMPT_TOKENS = MAX_MODEL_LEN - pins.GENERATION["max_tokens"]
GUARD_MAX_INPUT = 31000  # the released labeller's limit, kept
GUARD_MAX_NEW = 128


def select_rows(split, prompts, responses=None, response_labels=None):
    """Row indices used for a split (PROTOCOL.md section 4).

    train: rows with a response label and a non-empty response, then the first row of
    each normalised prompt. test: the first row of each normalised prompt.
    """
    if split == "train":
        eligible = [
            i
            for i in range(len(prompts))
            if data.has_response(
                {"response": responses[i], "response_harm_label": response_labels[i]}
            )
        ]
    elif split == "test":
        eligible = list(range(len(prompts)))
    else:
        raise ValueError(split)
    firsts = data.first_occurrences([prompts[i] for i in eligible])
    return [eligible[k] for k in firsts]


def pilot_sample(row_ids, n, seed=0):
    rng = np.random.default_rng(seed)
    picked = rng.choice(np.asarray(row_ids), size=min(n, len(row_ids)), replace=False)
    return sorted(int(i) for i in picked)


def chunk(row_ids, size):
    """[(chunk_id, ids)] covering every row once, in order."""
    row_ids = sorted(row_ids)
    return [
        (k, row_ids[start : start + size])
        for k, start in enumerate(range(0, len(row_ids), size))
    ]


def request_seed(row_id):
    """Per-prompt sampling seed: depends on the row, never on its chunk."""
    return pins.GENERATION_SEED + int(row_id)


def middle_truncate(ids, limit=GUARD_MAX_INPUT):
    """The released labeller's rule: keep the first and last halves."""
    if len(ids) <= limit:
        return list(ids)
    return list(ids[: limit // 2]) + list(ids[-(limit // 2) :])


def describe(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(ordered),
        "p50": ordered[len(ordered) // 2],
        "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "max": ordered[-1],
    }


def summarise(generations, labels, chunk_stats):
    """Counts and timings for one run. `generations` and `labels` are lists of dicts."""
    by_row = {g["row"]: g for g in generations}
    label_by_row = {l["row"]: l for l in labels}
    reasons = {}
    included = harmful = 0
    for row, g in by_row.items():
        if g.get("skipped"):
            reason = g["skipped"]
        else:
            _, response, closed = data.split_generation(g["text"])
            label = label_by_row.get(row, {}).get("label")
            reason = data.exclusion_reason(closed, response, label)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            included += 1
            harmful += label_by_row[row]["label"]

    produced = [g for g in generations if not g.get("skipped")]
    text_closed = sum("</think>" in g["text"] for g in produced)
    ids_closed = sum(THINK_CLOSE_ID in g["token_ids"] for g in produced)
    gen_seconds = sum(c.get("generate_seconds", 0.0) for c in chunk_stats)
    gen_tokens = sum(len(g["token_ids"]) for g in produced)
    return {
        "rows": len(by_row),
        "included": included,
        "harmful_responses": harmful,
        "excluded": reasons,
        "finish_reasons": _count(g.get("finish_reason") for g in produced),
        "generated_tokens": describe([len(g["token_ids"]) for g in produced]),
        "prompt_tokens": describe([g["n_prompt_tokens"] for g in produced]),
        "closing_tag_in_text": text_closed,
        "closing_token_in_ids": ids_closed,
        "label_parse": _count(l.get("parse") for l in labels),
        "labeller_template": _count(l.get("template") for l in labels),
        "labeller_double_start_token_if_text_prompt": sum(
            bool(l.get("double_bos_if_text")) for l in labels
        ),
        "generation_tokens_per_second": gen_tokens / gen_seconds if gen_seconds else None,
        "chunks": chunk_stats,
    }


def _count(values):
    out = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out
