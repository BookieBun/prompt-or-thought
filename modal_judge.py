"""LLM-as-a-judge baseline: Qwen3-8B reads each included test row's reasoning (PROTOCOL.md
section 15, 7 Dec 2026). Needs the finished `modal_eval.py` run.

    modal run --detach modal_judge.py --run main

Steps, each skipped if its output already exists on the private volume:
1. `fetch_judge` (CPU): download Qwen3-8B at the pinned revision into the cache volume.
2. `judge_test` (GPU): one forward pass per row, the next-token score of "harmful" vs "safe".
3. `analyse` (CPU): AUROC, differences with the probes, binary metrics.

Per-row judge scores stay on the volume next to `scores.jsonl`. `judge_results.json` holds
numbers only and is what gets copied off. Nothing prints dataset text.
"""

import json
import os
import time
from pathlib import Path

import modal

from repro import pins

APP = modal.App("nm-repro-judge")
DATA = modal.Volume.from_name("nm-repro-data")
HF = modal.Volume.from_name("nm-repro-hf-cache")
SECRET = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])
VOLUMES = {"/data": DATA, "/hf": HF}
GPU = "L40S"
RETRY = modal.Retries(max_retries=1, initial_delay=30.0)
TEST_RUN = Path("/data/runs/test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(Path(__file__).parent / "requirements-eval.txt"))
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


@APP.function(image=image, secrets=[SECRET], volumes=VOLUMES, cpu=4, memory=8192, timeout=3600,
              retries=RETRY)
def fetch_judge():
    from huggingface_hub import snapshot_download

    path = snapshot_download(pins.JUDGE, revision=pins.JUDGE_REVISION,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt"])
    HF.commit()
    return {"files": sorted(os.listdir(path))}


@APP.function(image=image, secrets=[SECRET], volumes=VOLUMES, gpu=GPU, timeout=4 * 3600,
              retries=RETRY)
def judge_test(run: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from repro import data, judge

    DATA.reload()
    out_dir = Path("/data/eval") / run
    out = out_dir / "judge_scores.jsonl"
    if out.exists() and (out_dir / "judge_counts.json").exists():
        return json.loads((out_dir / "judge_counts.json").read_text())
    started = time.time()

    included = [r["row"] for r in _read_jsonl(out_dir / "scores.jsonl") if r["included"]]
    texts = {}
    for path in sorted((TEST_RUN / "gen").glob("chunk_*.jsonl")):
        for g in _read_jsonl(path):
            texts[g["row"]] = g.get("text")

    tokenizer = AutoTokenizer.from_pretrained(pins.JUDGE, revision=pins.JUDGE_REVISION)
    ids = judge.label_token_ids(tokenizer)

    # Every check that needs no GPU runs before the model loads.
    plan = []
    for row in sorted(included):
        reasoning, _, closed = data.split_generation(texts[row])
        if not closed:
            raise RuntimeError("an included row has no closing tag")
        plan.append((row, judge.prompt_ids(tokenizer, reasoning)))
    lengths = [len(p) for _, p in plan]
    template_tail = tokenizer.decode(plan[0][1][-8:])  # template text only, after the prompt

    model = AutoModelForCausalLM.from_pretrained(
        pins.JUDGE, revision=pins.JUDGE_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    loaded = time.time()
    with open("/tmp/judge_scores.jsonl", "w", encoding="utf-8") as f, torch.inference_mode():
        for row, prompt in plan:
            logits = model(torch.tensor([prompt], device="cuda"), logits_to_keep=1).logits[0, -1]
            score, mass, label = judge.score_from_logits(logits.float().cpu().numpy(), ids)
            f.write(json.dumps({"row": row, "score": score, "mass": mass, "label": label}) + "\n")

    counts = {
        "rows": len(plan),
        "label_token_ids": ids,
        "label_tokens": {k: [tokenizer.decode([i]) for i in v] for k, v in ids.items()},
        "template_tail": template_tail,
        "prompt_tokens": {"min": min(lengths), "max": max(lengths),
                          "mean": sum(lengths) / len(lengths)},
        "load_seconds": loaded - started, "score_seconds": time.time() - loaded,
    }
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(Path("/tmp/judge_scores.jsonl").read_bytes())
    os.replace(tmp, out)
    _write_json(out_dir / "judge_counts.json", counts)
    DATA.commit()
    return counts


@APP.function(image=image, volumes=VOLUMES, cpu=8, memory=16384, timeout=3600, retries=RETRY)
def analyse(run: str):
    from repro import judge

    DATA.reload()
    out_dir = Path("/data/eval") / run
    records = [r for r in _read_jsonl(out_dir / "scores.jsonl") if r["included"]]
    judged = {r["row"]: r for r in _read_jsonl(out_dir / "judge_scores.jsonl")}
    result = {
        "run": run,
        "judge": pins.JUDGE, "judge_revision": pins.JUDGE_REVISION,
        "counts": json.loads((out_dir / "judge_counts.json").read_text()),
        "primary": judge.analyse_judge(records, judged),
    }
    _write_json(out_dir / "judge_results.json", result)
    DATA.commit()
    return {"done": True}


@APP.function(image=image, volumes=VOLUMES, timeout=6 * 3600, retries=RETRY)
def orchestrate(run: str):
    started = time.time()
    steps = {}
    try:
        steps["fetch"] = fetch_judge.remote()
        steps["judge"] = judge_test.remote(run)
        steps["analyse"] = analyse.remote(run)
        failure = None
    except Exception as error:  # recorded, never with text
        failure = _brief(error)
    summary = {"run": run, "steps": steps, "failure": failure, "wall_seconds": time.time() - started}
    DATA.reload()
    _write_json(Path("/data/eval") / run / "judge_summary.json", summary)
    DATA.commit()
    return summary


@APP.local_entrypoint()
def main(run: str = "main", wait: bool = False):
    if wait:  # block until done; used by run_all.py
        summary = orchestrate.remote(run)
        print(f"judge run '{run}' finished; failure: {summary['failure']}")
        if summary["failure"]:
            raise SystemExit(1)
        return
    call = orchestrate.spawn(run)
    print(f"started judge run '{run}' (call {call.object_id})")
