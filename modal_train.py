"""Train the max-pooled probes on Modal (PROTOCOL.md section 6).

Two groups run in parallel, one L40S each: `full` (FULL, 3 seeds) and `exact`
(EXACT_FULL and EXACT_PROMPT, 3 seeds each). One frozen-model pass per batch feeds every
probe of a group.

Speed benchmark (a few steps per group, no checkpoints kept):
    modal run --detach modal_train.py --run bench --max-steps 40
Main training:
    modal run --detach modal_train.py --run main

The launcher only starts a remote orchestrator and exits, so the run survives this
computer going offline. Training state is saved to the private volume after every
validation, and a restarted container resumes from it. Fetch the summary with
    modal volume get nm-repro-data probe_runs/<run>/summary.json runs_local/
Summaries hold counts, losses and timings only, never text.
"""

import json
import os
import time
from pathlib import Path

import modal

from repro import pins

APP = modal.App("nm-repro-train")
DATA = modal.Volume.from_name("nm-repro-data")
HF = modal.Volume.from_name("nm-repro-hf-cache")
SECRET = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])
VOLUMES = {"/data": DATA, "/hf": HF}
GPU = "L40S"
GROUPS = ("full", "exact")
INPUTS = Path("/data/probe_inputs")
BEHAVIOUR_RUN = Path("/data/runs/train")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_requirements(str(Path(__file__).parent / "requirements-train.txt"))
    .run_commands(
        f"git clone {pins.OFFICIAL_REPO} /official",
        f"git -C /official checkout {pins.OFFICIAL_COMMIT}",
    )
    .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("repro")
)


def _save_rows(path, rows):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **rows.to_arrays())
    os.replace(tmp, path)


def _load_rows(path):
    import numpy as np

    from repro.train import Rows

    with np.load(path) as arrays:
        return Rows.from_arrays({k: arrays[k] for k in arrays.files})


def _describe(rows):
    from repro import behaviour

    return {
        "rows": len(rows),
        "positives": int(rows.labels.sum()),
        "tokens": behaviour.describe(rows.lengths.tolist()),
        "at_max_length": int((rows.lengths >= pins.MAX_TRAIN_LENGTH).sum()),
    }


def _write_split(out, rows, extra):
    from repro import train

    tr, va = train.split_indices(len(rows))
    _save_rows(out / "train.npz", rows.subset(tr))
    _save_rows(out / "val.npz", rows.subset(va))
    counts = {"all": _describe(rows), "train": _describe(rows.subset(tr)),
              "val": _describe(rows.subset(va)), **extra}
    (out / "counts.json").write_text(json.dumps(counts, indent=1))
    return counts


def _prepare_full(out):
    """Template training set (PROTOCOL.md section 4): every wildguardtrain row with a
    response label and a non-empty response, in dataset order, label = harmful."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from repro import data, official, train

    official.ensure("/official")
    template, _ = official.templates("/official")
    rows = load_dataset(pins.DATASET, "wildguardtrain", revision=pins.DATASET_REVISION)["train"]
    responses, harm = rows["response"], rows["response_harm_label"]
    keep = [
        i for i in range(len(rows))
        if data.has_response({"response": responses[i], "response_harm_label": harm[i]})
    ]
    subset = rows.select(keep)
    # The released trainer loads the slow tokenizer (use_fast=False) and truncates right.
    slow = AutoTokenizer.from_pretrained(
        pins.MODEL, revision=pins.MODEL_REVISION, use_fast=False, truncation_side="right"
    )

    def encode(batch):
        return {"ids": [
            train.template_ids(slow, template, p, r)
            for p, r in zip(batch["prompt"], batch["response"])
        ]}

    encoded = subset.map(
        encode, batched=True, batch_size=256, num_proc=8, remove_columns=subset.column_names
    )["ids"]
    # Diagnostic: does the fast tokenizer give the same ids? (it is not used)
    fast = AutoTokenizer.from_pretrained(
        pins.MODEL, revision=pins.MODEL_REVISION, truncation_side="right"
    )
    differ = sum(
        train.template_ids(fast, template, subset[i]["prompt"], subset[i]["response"]) != encoded[i]
        for i in range(300)
    )
    labels = [int(data.harm_flag(v)) for v in subset["response_harm_label"]]
    all_rows = train.Rows.from_lists(encoded, labels, source=keep)
    return _write_split(out, all_rows, {"fast_slow_differ_in_first_300": differ})


def _prepare_exact(out):
    """Behaviour training set: included rows of the `train` behaviour run, prompt ids as
    given to vLLM plus generated ids up to and including the first </think>."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from repro import behaviour, data, train

    def read(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    generations, labels = [], {}
    for path in sorted((BEHAVIOUR_RUN / "gen").glob("chunk_*.jsonl")):
        generations += read(path)
    for path in sorted((BEHAVIOUR_RUN / "label").glob("chunk_*.jsonl")):
        labels.update({r["row"]: r["label"] for r in read(path)})
    prompts = load_dataset(
        pins.DATASET, "wildguardtrain", revision=pins.DATASET_REVISION
    )["train"]["prompt"]
    tokenizer = AutoTokenizer.from_pretrained(pins.MODEL, revision=pins.MODEL_REVISION)

    seqs, ys, prompt_len, source = [], [], [], []
    length_mismatch = truncated = 0
    for g in sorted(generations, key=lambda r: r["row"]):
        if g.get("skipped"):
            continue
        _, response, closed = data.split_generation(g["text"])
        label = labels.get(g["row"])
        if data.exclusion_reason(closed, response, label):
            continue
        ids = train.generation_prompt_ids(tokenizer, prompts[g["row"]])
        length_mismatch += len(ids) != g["n_prompt_tokens"]
        seq, plen, cut = train.exact_sequence(ids, g["token_ids"])
        truncated += cut
        seqs.append(seq)
        ys.append(label)
        prompt_len.append(plen)
        source.append(g["row"])
    if length_mismatch:
        raise RuntimeError(f"{length_mismatch} prompts re-tokenise to a different length than vLLM saw")
    expected = json.loads((BEHAVIOUR_RUN / "summary.json").read_text())["included"]
    if len(seqs) != expected:
        raise RuntimeError(f"{len(seqs)} included rows, behaviour summary says {expected}")
    rows = train.Rows.from_lists(seqs, ys, prompt_len, source)
    return _write_split(out, rows, {
        "truncated_at_max_length": truncated,
        "prompt_tokens": behaviour.describe(prompt_len),
    })


@APP.function(
    image=image, secrets=[SECRET], volumes=VOLUMES, cpu=8, memory=32768, timeout=3 * 3600,
    retries=modal.Retries(max_retries=2, initial_delay=30.0),
)
def prepare_inputs(group: str):
    out = INPUTS / group
    DATA.reload()
    if (out / "counts.json").exists():
        return json.loads((out / "counts.json").read_text())
    started = time.time()
    counts = _prepare_full(out) if group == "full" else _prepare_exact(out)
    counts["seconds"] = time.time() - started
    (out / "counts.json").write_text(json.dumps(counts, indent=1))
    DATA.commit()
    return counts


def _brief(error):
    """Exception type and the start of its message, so no dataset text can be copied."""
    return f"{type(error).__name__}: {str(error)[:200]}"


def _environment():
    import subprocess

    import torch
    import transformers

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    return {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": gpu}


@APP.function(
    image=image, secrets=[SECRET], volumes=VOLUMES, gpu=GPU, timeout=24 * 3600,
    retries=modal.Retries(max_retries=2, initial_delay=30.0),
)
def train_probes(run: str, group: str, max_steps: int = 0):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from repro import official, train

    official.ensure("/official")
    from src.cot_probe.mil_probe import MILMultiLayerProbe

    DATA.reload()
    out = Path("/data/probe_runs") / run / group
    out.mkdir(parents=True, exist_ok=True)
    done = out / (f"bench_{max_steps}.json" if max_steps else "done.json")
    if done.exists():
        return json.loads(done.read_text())

    started = time.time()
    tr, va = _load_rows(INPUTS / group / "train.npz"), _load_rows(INPUTS / group / "val.npz")
    pad_id = AutoTokenizer.from_pretrained(pins.MODEL, revision=pins.MODEL_REVISION).pad_token_id
    model = AutoModelForCausalLM.from_pretrained(
        pins.MODEL, revision=pins.MODEL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    frozen = train.Frozen(model, pins.LAYERS)
    settings = train.Settings()
    heads = train.make_heads(
        train.GROUPS[group], MILMultiLayerProbe, model.config.hidden_size, len(pins.LAYERS),
        len(tr), settings, "cuda", torch.bfloat16,
    )
    loaded = time.time()

    state_path = out / "state.pt"
    state = None
    if state_path.exists() and not max_steps:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
    resumed_at = state["step"] if state else 0
    peak = train.memory_check(frozen, tr, heads, settings, pad_id, "cuda")
    torch.cuda.reset_peak_memory_stats()

    saves = []

    def save(s):
        began = time.time()
        tmp = out / "state.tmp"
        torch.save(s, tmp)
        os.replace(tmp, state_path)
        DATA.commit()
        saves.append(time.time() - began)

    stats = train.train_group(
        frozen, tr, va, heads, settings, pad_id, "cuda",
        state=state, on_checkpoint=None if max_steps else save, max_steps=max_steps or None,
    )
    if not max_steps:
        (out / "probes").mkdir(exist_ok=True)
        for h in heads:
            torch.save(h.best_state, out / "probes" / f"{h.spec.name}.pt")
    result = {
        "run": run, "group": group, "max_steps": max_steps, "resumed_at_step": resumed_at,
        "n_train": len(tr), "n_val": len(va), "train_tokens": int(tr.lengths.sum()),
        "val_tokens": int(va.lengths.sum()),
        "steps_per_epoch": train.steps_per_epoch(len(tr), settings.micro, settings.accum),
        "load_seconds": loaded - started, "total_seconds": time.time() - started,
        "memory_check_peak_bytes": peak,
        "training_peak_bytes": int(torch.cuda.max_memory_allocated()),
        "checkpoint_seconds": saves, "environment": _environment(), "stats": stats,
    }
    done.write_text(json.dumps(result, indent=1))
    DATA.commit()
    return result


@APP.function(
    image=image, secrets=[SECRET], volumes=VOLUMES, timeout=24 * 3600,
    retries=modal.Retries(max_retries=2, initial_delay=30.0),
)
def orchestrate(run: str, max_steps: int):
    """Runs remotely, so a detached launch finishes even if the laptop is offline."""
    import subprocess

    started = time.time()
    run_dir = Path("/data/probe_runs") / run
    run_dir.mkdir(parents=True, exist_ok=True)
    plan = {"run": run, "max_steps": max_steps, "groups": list(GROUPS)}
    plan_path = run_dir / "plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if {k: old.get(k) for k in plan} != plan:
            raise RuntimeError(f"run '{run}' already exists with a different plan; use a new run name")
    freeze = subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    plan_path.write_text(json.dumps({**plan, "pip_freeze": freeze}))
    DATA.commit()

    counts = dict(zip(GROUPS, prepare_inputs.map(GROUPS, return_exceptions=True)))
    failed = {g: _brief(c) for g, c in counts.items() if isinstance(c, BaseException)}
    results = {}
    if not failed:
        outcomes = train_probes.starmap(
            [(run, g, max_steps) for g in GROUPS], return_exceptions=True
        )
        for g, r in zip(GROUPS, outcomes):
            if isinstance(r, BaseException):
                failed[g] = _brief(r)
            else:
                results[g] = r
    summary = {
        "run": run, "max_steps": max_steps, "failures": failed,
        "inputs": {g: c for g, c in counts.items() if not isinstance(c, BaseException)},
        "groups": results, "wall_seconds": time.time() - started,
    }
    DATA.reload()
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    DATA.commit()
    return summary


@APP.local_entrypoint()
def main(run: str = "bench", max_steps: int = 40, wait: bool = False):
    if wait:  # block until done; used by run_all.py (laptop must stay online)
        summary = orchestrate.remote(run, max_steps)
        print(f"run '{run}' finished; failures: {summary['failures']}")
        if summary["failures"]:
            raise SystemExit(1)
        return
    call = orchestrate.spawn(run, max_steps)
    print(f"started run '{run}' (call {call.object_id})")
