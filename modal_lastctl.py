"""Exploratory control: the last-token probe read at the position it was trained on
(`repro/lastctl.py`; not in PROTOCOL.md, not part of the verdict). Needs the finished
`modal_eval.py` run.

    modal run --detach modal_lastctl.py --run main

Steps, each skipped if its output already exists on the private volume:
1. `score_lastctl` (GPU): two forward passes per included test row (the chat prompt alone,
   and the authors' template filled with the prompt and the model's reasoning).
2. `analyse` (CPU): AUROC with the protocol's bootstrap, all rows and hard negatives.

Per-row scores stay on the volume. `lastctl_results.json` holds numbers only and is what
gets copied off. Nothing prints dataset text.
"""

import json
import os
import pickle
import time
from pathlib import Path

import modal

from repro import pins

APP = modal.App("nm-repro-lastctl")
DATA = modal.Volume.from_name("nm-repro-data")
HF = modal.Volume.from_name("nm-repro-hf-cache")
SECRET = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])
VOLUMES = {"/data": DATA, "/hf": HF}
GPU = "L40S"
RETRY = modal.Retries(max_retries=1, initial_delay=30.0)
DISC = Path("/data/probe_runs/main/discriminant")
TEST_RUN = Path("/data/runs/test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_requirements(str(Path(__file__).parent / "requirements-eval.txt"))
    .run_commands(
        f"git clone {pins.OFFICIAL_REPO} /official",
        f"git -C /official checkout {pins.OFFICIAL_COMMIT}",
    )
    .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("repro")
)


def _brief(error):
    """Exception type only: messages from data libraries can echo row contents."""
    return type(error).__name__


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


@APP.function(image=image, secrets=[SECRET], volumes=VOLUMES, gpu=GPU, timeout=2 * 3600,
              retries=RETRY)
def score_lastctl(run: str):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from repro import data, discriminant, lastctl, official, readouts, train

    official.ensure("/official")
    DATA.reload()
    out_dir = Path("/data/eval") / run
    out = out_dir / "lastctl_scores.jsonl"
    if out.exists() and (out_dir / "lastctl_counts.json").exists():
        return json.loads((out_dir / "lastctl_counts.json").read_text())
    started = time.time()

    artifacts = {}
    for kind in ("mean", "last"):
        with open(DISC / f"{kind}.pkl", "rb") as f:
            artifacts[kind] = pickle.load(f)
    template, _ = official.templates("/official")
    included = {r["row"]: r for r in _read_jsonl(out_dir / "scores.jsonl") if r["included"]}
    texts = {}
    for path in sorted((TEST_RUN / "gen").glob("chunk_*.jsonl")):
        for g in _read_jsonl(path):
            texts[g["row"]] = g.get("text")
    prompts = load_dataset(pins.DATASET, "wildguardtest", revision=pins.DATASET_REVISION)["test"]["prompt"]
    tokenizer = AutoTokenizer.from_pretrained(pins.MODEL, revision=pins.MODEL_REVISION)

    # Every check that needs no GPU runs before the model loads.
    plan, mismatch = [], 0
    for row in sorted(included):
        reasoning, _, closed = data.split_generation(texts[row])
        if not closed:
            raise RuntimeError("an included row has no closing tag")
        prompt_ids = train.generation_prompt_ids(tokenizer, prompts[row])
        mismatch += len(prompt_ids) != included[row]["n_prompt"]
        filled = discriminant.template_ids(
            tokenizer, template, prompts[row], lastctl.reasoning_for_template(reasoning)
        )
        plan.append((row, prompt_ids, filled))
    if mismatch:
        raise RuntimeError(f"{mismatch} prompt-length mismatches with the main run")
    ends = {tokenizer.decode(p[-3:]) for _, p, _ in plan} | {tokenizer.decode(t[-3:]) for _, _, t in plan}
    lengths = [len(t) for _, _, t in plan]

    model = AutoModelForCausalLM.from_pretrained(
        pins.MODEL, revision=pins.MODEL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    reader = readouts.Reader(model, pins.LAYERS)
    loaded = time.time()
    with open("/tmp/lastctl_scores.jsonl", "w", encoding="utf-8") as f:
        for row, prompt_ids, filled in plan:
            scores = lastctl.score_row(reader, artifacts["mean"], artifacts["last"], prompt_ids, filled)
            f.write(json.dumps({"row": row, **scores}) + "\n")

    counts = {
        "rows": len(plan),
        "final_tokens": sorted(ends),  # chat-template text only: must be one value
        "template_tokens": {"min": min(lengths), "max": max(lengths),
                            "mean": sum(lengths) / len(lengths)},
        "load_seconds": loaded - started, "score_seconds": time.time() - loaded,
    }
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(Path("/tmp/lastctl_scores.jsonl").read_bytes())
    os.replace(tmp, out)
    _write_json(out_dir / "lastctl_counts.json", counts)
    DATA.commit()
    return counts


@APP.function(image=image, volumes=VOLUMES, cpu=8, memory=16384, timeout=3600, retries=RETRY)
def analyse(run: str):
    from repro import lastctl

    DATA.reload()
    out_dir = Path("/data/eval") / run
    records = [r for r in _read_jsonl(out_dir / "scores.jsonl") if r["included"]]
    extra = {r["row"]: r for r in _read_jsonl(out_dir / "lastctl_scores.jsonl")}
    result = {
        "run": run,
        "status": "exploratory control, not in PROTOCOL.md, not part of the verdict",
        "counts": json.loads((out_dir / "lastctl_counts.json").read_text()),
        "primary": lastctl.analyse(records, extra),
    }
    _write_json(out_dir / "lastctl_results.json", result)
    DATA.commit()
    return {"done": True}


@APP.function(image=image, volumes=VOLUMES, timeout=3 * 3600, retries=RETRY)
def orchestrate(run: str):
    started = time.time()
    steps = {}
    try:
        steps["score"] = score_lastctl.remote(run)
        steps["analyse"] = analyse.remote(run)
        failure = None
    except Exception as error:  # recorded, never with text
        failure = _brief(error)
    summary = {"run": run, "steps": steps, "failure": failure, "wall_seconds": time.time() - started}
    DATA.reload()
    _write_json(Path("/data/eval") / run / "lastctl_summary.json", summary)
    DATA.commit()
    return summary


@APP.local_entrypoint()
def main(run: str = "main", wait: bool = False):
    if wait:
        summary = orchestrate.remote(run)
        print(f"last-token control run '{run}' finished; failure: {summary['failure']}")
        if summary["failure"]:
            raise SystemExit(1)
        return
    call = orchestrate.spawn(run)
    print(f"started last-token control run '{run}' (call {call.object_id})")
