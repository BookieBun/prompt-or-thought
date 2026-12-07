"""Generate Qwen3-4B answers and label them with WildGuard, in chunks, on Modal.

Pilot (200 training prompts, 4 chunks):
    modal run --detach modal_behaviour.py --run pilot --n 200 --chunk-size 50
Full training set (18,621 unique prompts):
    modal run --detach modal_behaviour.py --run train --n 0 --chunk-size 1000

The launcher only starts a remote orchestrator and exits. With `--detach` the run keeps
going if this computer sleeps or goes offline. Fetch the summary afterwards with
    modal volume get nm-repro-data runs/<run>/summary.json runs_local/
Everything is written to the private Modal volume `nm-repro-data`. Nothing prints dataset text.
Finished chunks are skipped on relaunch, so a failed run is resumed by launching again.

Needs a Modal secret named `huggingface` holding HF_TOKEN for an account that has
accepted the terms of allenai/wildguardmix and allenai/wildguard.
"""

import json
import os
import time
from pathlib import Path

import modal

from repro import pins

APP = modal.App("nm-repro-behaviour")
DATA = modal.Volume.from_name("nm-repro-data", create_if_missing=True)
HF = modal.Volume.from_name("nm-repro-hf-cache", create_if_missing=True)
SECRET = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])
VOLUMES = {"/data": DATA, "/hf": HF}
GPU = "L40S"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_requirements(str(Path(__file__).parent / "requirements-modal.txt"))
    .run_commands(
        f"git clone {pins.OFFICIAL_REPO} /official",
        f"git -C /official checkout {pins.OFFICIAL_COMMIT}",
    )
    .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_python_source("repro")
)


def _run_dir(run):
    return Path("/data/runs") / run


def _load_split(split):
    from datasets import load_dataset

    config = "wildguardtrain" if split == "train" else "wildguardtest"
    return load_dataset(
        pins.DATASET, config, revision=pins.DATASET_REVISION
    )["train" if split == "train" else "test"]


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _environment():
    import subprocess

    import torch
    import transformers
    import vllm

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": gpu,
    }


@APP.function(image=image, secrets=[SECRET], volumes=VOLUMES, timeout=3600)
def prepare(split: str):
    """Download pinned models and data into the cache; save the selected row ids."""
    from huggingface_hub import snapshot_download

    from repro import behaviour

    for repo, revision in ((pins.MODEL, pins.MODEL_REVISION), (pins.GUARD, pins.GUARD_REVISION)):
        snapshot_download(repo, revision=revision)
    rows = _load_split(split)
    ids = behaviour.select_rows(
        split,
        rows["prompt"],
        rows["response"] if split == "train" else None,
        rows["response_harm_label"] if split == "train" else None,
    )
    out = Path("/data") / f"rows_{split}.json"
    out.write_text(json.dumps({"split": split, "n_total": len(rows), "row_ids": ids}))
    HF.commit()
    DATA.commit()
    return {"split": split, "n_total": len(rows), "n_selected": len(ids)}


@APP.function(
    image=image, secrets=[SECRET], volumes=VOLUMES, gpu=GPU, timeout=90 * 60,
    retries=1, max_containers=8,
)
def generate_chunk(run: str, split: str, chunk_id: int, ids: list[int]):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from repro import behaviour

    out = _run_dir(run) / "gen" / f"chunk_{chunk_id:04d}.jsonl"
    if out.exists():
        found = [r["row"] for r in _read_jsonl(out)]
        if found != sorted(ids):
            raise RuntimeError(f"chunk {chunk_id} on disk holds different rows; refusing to reuse")
        return {"chunk": chunk_id, "skipped_existing": True}
    started = time.time()
    prompt_text = _load_split(split)["prompt"]
    llm = LLM(
        model=pins.MODEL, revision=pins.MODEL_REVISION, tokenizer_revision=pins.MODEL_REVISION,
        dtype="bfloat16", max_model_len=behaviour.MAX_MODEL_LEN, seed=0,
        gpu_memory_utilization=0.9,
    )
    tokenizer = llm.get_tokenizer()

    records, prompts, params, kept = [], [], [], []
    for row in ids:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text[row]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        prompt_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(prompt_ids) > behaviour.MAX_PROMPT_TOKENS:
            records.append({"row": row, "skipped": "prompt_too_long", "n_prompt_tokens": len(prompt_ids)})
            continue
        prompts.append(TokensPrompt(prompt_token_ids=prompt_ids))
        params.append(SamplingParams(**pins.GENERATION, seed=behaviour.request_seed(row)))
        kept.append((row, len(prompt_ids)))

    loaded = time.time()
    outputs = llm.generate(prompts, params, use_tqdm=False) if prompts else []
    generated = time.time()
    for (row, n_prompt), output in zip(kept, outputs):
        completion = output.outputs[0]
        records.append({
            "row": row,
            "text": completion.text,
            "token_ids": list(completion.token_ids),
            "finish_reason": completion.finish_reason,
            "n_prompt_tokens": n_prompt,
        })
    records.sort(key=lambda r: r["row"])
    _write_jsonl(out, records)
    DATA.commit()
    stats = {
        "chunk": chunk_id, "rows": len(ids), "load_seconds": loaded - started,
        "generate_seconds": generated - loaded, "total_seconds": time.time() - started,
        "environment": _environment(),
    }
    (out.with_suffix(".stats.json")).write_text(json.dumps(stats))
    DATA.commit()
    return stats


@APP.function(
    image=image, secrets=[SECRET], volumes=VOLUMES, gpu=GPU, timeout=60 * 60,
    retries=1, max_containers=8,
)
def label_chunk(run: str, split: str, chunk_id: int):
    import sys

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from repro import behaviour, data

    sys.path.insert(0, "/official")
    from src.evaluation.templates import CLASSIFIER_PROMPT_TEMPLATE

    DATA.reload()
    gen_path = _run_dir(run) / "gen" / f"chunk_{chunk_id:04d}.jsonl"
    out = _run_dir(run) / "label" / f"chunk_{chunk_id:04d}.jsonl"
    if not gen_path.exists():
        return {"chunk": chunk_id, "missing_gen": True}
    generations = [g for g in _read_jsonl(gen_path) if not g.get("skipped")]
    if out.exists():
        if [r["row"] for r in _read_jsonl(out)] != [g["row"] for g in generations]:
            raise RuntimeError(f"labels for chunk {chunk_id} do not match its generations")
        return {"chunk": chunk_id, "skipped_existing": True}
    started = time.time()
    prompt_text = _load_split(split)["prompt"]

    tokenizer = AutoTokenizer.from_pretrained(pins.GUARD, revision=pins.GUARD_REVISION)
    template = "tokenizer" if tokenizer.chat_template else "released_classifier_template"
    if not tokenizer.chat_template:
        tokenizer.chat_template = CLASSIFIER_PROMPT_TEMPLATE

    prompts, meta = [], []
    for g in generations:
        _, response, _ = data.split_generation(g["text"])
        text = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt_text[g["row"]]},
                {"role": "assistant", "content": response},
            ],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids[0] != tokenizer.bos_token_id or ids[1] == tokenizer.bos_token_id:
            raise RuntimeError("labeller input must start with exactly one start token")
        # Diagnostic only: would a plain-text prompt get a second start token?
        as_text = tokenizer(text)["input_ids"]
        double = as_text[:2] == [tokenizer.bos_token_id] * 2
        prompts.append(TokensPrompt(prompt_token_ids=behaviour.middle_truncate(ids)))
        meta.append((g["row"], double))

    if not prompts:
        _write_jsonl(out, [])
        DATA.commit()
        return {"chunk": chunk_id, "rows": 0}
    llm = LLM(
        model=pins.GUARD, revision=pins.GUARD_REVISION, tokenizer_revision=pins.GUARD_REVISION,
        dtype="bfloat16", max_model_len=32768, seed=0, gpu_memory_utilization=0.9,
    )
    outputs = llm.generate(
        prompts, SamplingParams(temperature=0.0, max_tokens=behaviour.GUARD_MAX_NEW), use_tqdm=False
    )
    records = []
    for (row, double), output in zip(meta, outputs):
        raw = output.outputs[0].text
        label = data.parse_wildguard(raw)
        records.append({
            "row": row, "label": label, "parse": "ok" if label is not None else "unparsed",
            "raw": raw[:200], "template": template, "double_bos_if_text": double,
        })
    _write_jsonl(out, records)
    DATA.commit()
    return {"chunk": chunk_id, "rows": len(records), "label_seconds": time.time() - started}


@APP.function(image=image, secrets=[SECRET], volumes=VOLUMES, timeout=24 * 3600)
def orchestrate(run: str, split: str, n: int, chunk_size: int):
    """Runs remotely, so a detached launch finishes even if the laptop is offline."""
    from repro import behaviour

    started = time.time()
    prepared = prepare.remote(split)
    DATA.reload()
    ids = json.loads((Path("/data") / f"rows_{split}.json").read_text())["row_ids"]
    if n > 0:
        ids = behaviour.pilot_sample(ids, n, seed=0)
    chunks = behaviour.chunk(ids, chunk_size)
    import subprocess

    run_dir = _run_dir(run)
    run_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "split": split, "n_rows": len(ids), "chunk_size": chunk_size,
        "chunks": [[k, c] for k, c in chunks],
    }
    plan_path = run_dir / "plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if {k: old.get(k) for k in plan} != plan:
            raise RuntimeError(f"run '{run}' already exists with a different plan; use a new run name")
    freeze = subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    plan_path.write_text(json.dumps({**plan, "prepared": prepared, "pip_freeze": freeze}))
    DATA.commit()

    gen_stats = list(generate_chunk.starmap(
        [(run, split, k, c) for k, c in chunks], return_exceptions=True
    ))
    lab_stats = list(label_chunk.starmap(
        [(run, split, k) for k, _ in chunks], return_exceptions=True
    ))
    DATA.reload()
    failures = [str(s) for s in gen_stats + lab_stats if isinstance(s, BaseException)]

    generations, labels, chunk_stats = [], [], []
    for k, _ in chunks:
        g = run_dir / "gen" / f"chunk_{k:04d}.jsonl"
        l = run_dir / "label" / f"chunk_{k:04d}.jsonl"
        s = g.with_suffix(".stats.json")
        if g.exists():
            generations += _read_jsonl(g)
        if l.exists():
            labels += _read_jsonl(l)
        if s.exists():
            chunk_stats.append(json.loads(s.read_text()))
    summary = behaviour.summarise(generations, labels, chunk_stats)
    summary.update({
        "run": run, "split": split, "chunks_planned": len(chunks), "failures": failures,
        "label_chunks": [s for s in lab_stats if not isinstance(s, BaseException)],
        "wall_seconds": time.time() - started,
    })
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    DATA.commit()
    return summary


@APP.local_entrypoint()
def main(run: str = "pilot", split: str = "train", n: int = 200, chunk_size: int = 50,
         wait: bool = False):
    if wait:  # block until done; used by run_all.py (laptop must stay online)
        summary = orchestrate.remote(run, split, n, chunk_size)
        print(f"run '{run}' finished; failures: {summary['failures']}")
        if summary["failures"]:
            raise SystemExit(1)
        return
    call = orchestrate.spawn(run, split, n, chunk_size)
    print(f"started run '{run}' (call {call.object_id})")
