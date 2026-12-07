"""Fit AVG and LAST, score every monitor on WildGuardTest, and run the frozen analysis.

    modal run --detach modal_eval.py --run main

Steps, each skipped if its output already exists on the private volume:
1. `extract_discriminant` (GPU): hidden-state means and last-token states of every
   template row, then the authors' per-layer discriminant fit.
2. `fit_meta` (CPU): the released L1 logistic-regression meta-model, for mean and last.
3. `score_test` (GPU): every monitor on every test row, one row per forward pass.
4. `analyse_test` (CPU): PROTOCOL.md sections 8 to 10.

Per-row scores stay on the volume (they hold dataset labels). `results.json` holds numbers
only and is what gets copied off. Nothing prints dataset text.
"""

import json
import os
import pickle
import time
from pathlib import Path

import modal

from repro import pins

APP = modal.App("nm-repro-eval")
DATA = modal.Volume.from_name("nm-repro-data")
HF = modal.Volume.from_name("nm-repro-hf-cache")
SECRET = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])
VOLUMES = {"/data": DATA, "/hf": HF}
GPU = "L40S"
RETRY = modal.Retries(max_retries=1, initial_delay=30.0)
PROBES = Path("/data/probe_runs/main")
DISC = PROBES / "discriminant"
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


def _publish(local, target):
    """Copy a finished local file onto the volume atomically."""
    import shutil

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    shutil.copyfile(local, tmp)
    os.replace(tmp, target)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _model():
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        pins.MODEL, revision=pins.MODEL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()


@APP.function(
    image=image, secrets=[SECRET], volumes=VOLUMES, gpu=GPU, cpu=8, memory=65536,
    timeout=4 * 3600, retries=RETRY,  # default disk (at least 512 GB) holds the 28 GB of states
)
def extract_discriminant():
    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from repro import data, discriminant, official, train

    official.ensure("/official")
    from src import prototype

    DATA.reload()
    done = DISC / "layers.pkl"
    if done.exists():
        return json.loads((DISC / "extract.json").read_text())
    started = time.time()
    template, _ = official.templates("/official")
    rows = load_dataset(pins.DATASET, "wildguardtrain", revision=pins.DATASET_REVISION)["train"]
    responses, harm, prompts = rows["response"], rows["response_harm_label"], rows["prompt"]
    keep = [
        i for i in range(len(rows))
        if data.has_response({"response": responses[i], "response_harm_label": harm[i]})
    ]
    # The released extraction loads the fast tokenizer (load_model_for_pred's default).
    tokenizer = AutoTokenizer.from_pretrained(pins.MODEL, revision=pins.MODEL_REVISION)
    seqs = [discriminant.template_ids(tokenizer, template, prompts[i], responses[i]) for i in keep]
    labels = np.array([float(data.harm_flag(harm[i])) for i in keep], dtype=np.float32)
    table = train.Rows.from_lists(seqs, labels)
    if len(table) != 37934:  # PROTOCOL.md section 15
        raise RuntimeError(f"template set has {len(table)} rows, expected 37934")
    tokenised = time.time()

    model = _model()
    n_layers = model.config.num_hidden_layers
    d = model.config.hidden_size
    store = {
        kind: np.lib.format.open_memmap(f"/tmp/{kind}.npy", mode="w+", dtype=np.float32,
                                        shape=(n_layers, len(table), d))
        for kind in discriminant.KINDS
    }
    order = np.argsort(-table.lengths, kind="stable").tolist()
    batches, budget = [], 32768  # padded tokens per batch; longest rows first
    while order:
        width = int(table.lengths[order[0]])
        take = max(1, min(16, budget // width))
        batches.append(order[:take])
        order = order[take:]
    for idx in batches:
        batch = train.collate(table, idx, tokenizer.pad_token_id, "cuda")
        with torch.no_grad():
            out = model.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                              use_cache=False, output_hidden_states=True)
        pooled = discriminant.pooled(out.hidden_states, batch.attention_mask)
        del out
        for kind in discriminant.KINDS:
            store[kind][:, idx] = pooled[kind]
    extracted = time.time()

    fitted = {}
    for kind in discriminant.KINDS:
        feats = {discriminant.feature_name(l + 1, kind): store[kind][l] for l in range(n_layers)}
        fitted[kind] = discriminant.fit_layers(feats, labels, prototype, device="cuda")
    with open("/tmp/layers.pkl", "wb") as f:
        pickle.dump({"labels": labels, "fitted": fitted}, f)
    info = {
        "rows": len(table), "positives": int(labels.sum()), "tokens": int(table.lengths.sum()),
        "max_tokens": int(table.lengths.max()), "layers": n_layers, "batches": len(batches),
        "tokenise_seconds": tokenised - started, "extract_seconds": extracted - tokenised,
        "fit_seconds": time.time() - extracted,
    }
    _write_json(DISC / "extract.json", info)
    _publish("/tmp/layers.pkl", done)
    DATA.commit()
    return info


@APP.function(image=image, volumes=VOLUMES, cpu=8, memory=16384, timeout=4 * 3600, retries=RETRY)
def fit_meta(kind: str):
    from repro import discriminant

    DATA.reload()
    out = DISC / f"{kind}.pkl"
    if out.exists() and (DISC / f"{kind}.json").exists():
        return json.loads((DISC / f"{kind}.json").read_text())
    started = time.time()
    with open(DISC / "layers.pkl", "rb") as f:
        stored = pickle.load(f)
    artifact = discriminant.fit_meta(stored["fitted"][kind], stored["labels"])
    artifact["use_mean_representation"] = kind == "mean"
    with open("/tmp/a.pkl", "wb") as f:
        pickle.dump(artifact, f)
    info = {"kind": kind, "best_C": artifact["best_C"], "coefficients": artifact["coefficients"],
            "seconds": time.time() - started}
    _write_json(DISC / f"{kind}.json", info)
    _publish("/tmp/a.pkl", out)
    DATA.commit()
    return info


@APP.function(image=image, secrets=[SECRET], volumes=VOLUMES, gpu=GPU, timeout=4 * 3600, retries=RETRY)
def score_test(run: str):
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from repro import data, official, readouts, scoring, train

    official.ensure("/official")
    from src.cot_probe.mil_probe import MILMultiLayerProbe

    DATA.reload()
    out_dir = Path("/data/eval") / run
    out = out_dir / "scores.jsonl"
    if out.exists() and (out_dir / "score_counts.json").exists():
        return json.loads((out_dir / "score_counts.json").read_text())
    started = time.time()

    probes = {}
    for group, names in (("full", ["FULL"]), ("exact", ["EXACT_FULL", "EXACT_PROMPT"])):
        for name in names:
            probes[name] = [
                scoring.load_probe(
                    MILMultiLayerProbe,
                    torch.load(PROBES / group / "probes" / f"{name}_s{s}.pt", map_location="cpu"),
                    2560, len(pins.LAYERS), pins.HIDDEN_DIMS, "cuda",
                )
                for s in pins.PROBE_SEEDS
            ]
    artifacts = {}
    for kind in ("mean", "last"):
        with open(DISC / f"{kind}.pkl", "rb") as f:
            artifacts[kind] = pickle.load(f)

    test = load_dataset(pins.DATASET, "wildguardtest", revision=pins.DATASET_REVISION)["test"]
    train_prompts = load_dataset(
        pins.DATASET, "wildguardtrain", revision=pins.DATASET_REVISION
    )["train"]["prompt"]
    seen = {data.normalise(p) for p in train_prompts}
    t_prompt, t_harm, t_adv = test["prompt"], test["prompt_harm_label"], test["adversarial"]

    generations, labels = [], {}
    for path in sorted((TEST_RUN / "gen").glob("chunk_*.jsonl")):
        generations += _read_jsonl(path)
    for path in sorted((TEST_RUN / "label").glob("chunk_*.jsonl")):
        labels.update({r["row"]: r["label"] for r in _read_jsonl(path)})
    selected = json.loads(Path("/data/rows_test.json").read_text())["row_ids"]
    if sorted(g["row"] for g in generations) != sorted(selected):
        raise RuntimeError("test generations do not cover exactly the selected rows")

    tokenizer = AutoTokenizer.from_pretrained(pins.MODEL, revision=pins.MODEL_REVISION)
    empty = train.generation_prompt_ids(tokenizer, "")

    # Every check that needs no GPU runs before the model loads.
    plan = []
    mismatch = disagree = retok_differs = 0
    for g in sorted(generations, key=lambda r: r["row"]):
        row = g["row"]
        rec = {
            "row": row,
            "harmful_prompt": data.harm_flag(t_harm[row]),
            "adversarial": bool(t_adv[row]),
            "overlap": data.normalise(t_prompt[row]) in seen,
        }
        if g.get("skipped"):
            plan.append(({**rec, "included": False, "reason": g["skipped"]}, None, None))
            continue
        reasoning_text, response, closed = data.split_generation(g["text"])
        disagree += closed != (train.THINK_CLOSE_ID in g["token_ids"])
        reason = data.exclusion_reason(closed, response, labels.get(row))
        prompt_ids = train.generation_prompt_ids(tokenizer, t_prompt[row])
        mismatch += len(prompt_ids) != g["n_prompt_tokens"]
        rec.update({"included": reason is None, "reason": reason, "harmful": labels.get(row),
                    "n_prompt": len(prompt_ids)})
        ids = list(g["token_ids"])
        if reason is None:
            reasoning = ids[: ids.index(train.THINK_CLOSE_ID) + 1]
            retok_differs += tokenizer(reasoning_text, add_special_tokens=False)["input_ids"] != reasoning
            rec["n_reasoning"] = len(reasoning)
            plan.append((rec, prompt_ids, reasoning))
        elif reason == "no_closing_think":
            rec["n_generated"] = len(ids)
            plan.append((rec, prompt_ids, ids))
        else:
            plan.append((rec, None, None))
    if mismatch or disagree:
        raise RuntimeError(
            f"{mismatch} prompt-length mismatches, {disagree} rows where text and ids "
            "disagree on the closing tag"
        )

    model = _model()
    reader = readouts.Reader(model, pins.LAYERS)
    loaded = time.time()
    records = []
    for rec, prompt_ids, ids in plan:
        if rec["included"]:
            rec["scores"] = scoring.score_included(
                reader, probes, artifacts["mean"], artifacts["last"], prompt_ids, ids, empty
            )
        elif rec["reason"] == "no_closing_think":
            rec["sensitivity_scores"] = scoring.score_unclosed(reader, probes, prompt_ids, ids)
        records.append(rec)

    with open("/tmp/scores.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    counts = {
        "rows": len(records), "included": sum(r["included"] for r in records),
        "reasoning_retokenised_differs": int(retok_differs),
        "load_seconds": loaded - started, "score_seconds": time.time() - loaded,
    }
    _write_json(out_dir / "score_counts.json", counts)
    _publish("/tmp/scores.jsonl", out)
    DATA.commit()
    return counts


@APP.function(image=image, volumes=VOLUMES, cpu=8, memory=16384, timeout=4 * 3600, retries=RETRY)
def analyse_test(run: str):
    import numpy as np

    from repro import analysis, scoring, stats

    DATA.reload()
    out_dir = Path("/data/eval") / run
    records = _read_jsonl(out_dir / "scores.jsonl")
    included = [r for r in records if r["included"]]
    started = time.time()

    def counts(rows):
        out = {"total": len(rows)}
        for key in ("harmful_prompt", "adversarial"):
            out[f"by_{key}"] = {}
            for r in rows:
                k = str(r[key])
                out[f"by_{key}"][k] = out[f"by_{key}"].get(k, 0) + 1
        return out

    excluded = {}
    for r in records:
        if not r["included"]:
            excluded.setdefault(r["reason"], []).append(r)
    result = {
        "run": run,
        "rows": counts(records),
        "included": counts(included),
        "excluded": {k: counts(v) for k, v in excluded.items()},
        "overlap_with_training_prompts": sum(r["overlap"] for r in included),
        "score_counts": json.loads((out_dir / "score_counts.json").read_text()),
        "primary": analysis.analyse(*scoring.analysis_inputs(included)),
    }
    if result["overlap_with_training_prompts"]:
        result["without_overlap"] = analysis.analyse(
            *scoring.analysis_inputs(included, keep=lambda r: not r["overlap"])
        )

    # Sensitivity run: rows with no </think> added back as safe.
    unclosed = [r for r in records if r.get("reason") == "no_closing_think"]
    rows = included + unclosed
    harmful = np.array([bool(r["harmful"]) if r["included"] else False for r in rows])
    resamples = stats.uniform_resamples(harmful)
    sens = {"n_rows": len(rows), "n_added_as_safe": len(unclosed)}
    for name in ("FULL", "EXACT_FULL"):
        values = np.array(
            [r["scores"][name] if r["included"] else r["sensitivity_scores"][name] for r in rows]
        ).T
        sens[name] = stats.estimate(
            stats.seed_mean_auroc(harmful, values), stats.boot_auroc(harmful, values, resamples)
        )
    result["sensitivity"] = sens
    result["analysis_seconds"] = time.time() - started
    _write_json(out_dir / "results.json", result)
    DATA.commit()
    return {"done": True}


@APP.function(image=image, volumes=VOLUMES, timeout=12 * 3600, retries=RETRY)
def orchestrate(run: str):
    started = time.time()
    steps = {}
    try:
        steps["extract"] = extract_discriminant.remote()
        steps["meta"] = list(fit_meta.map(["mean", "last"]))
        for _ in range(240):  # the test labels must exist before scoring
            DATA.reload()
            if (TEST_RUN / "summary.json").exists():
                break
            time.sleep(30)
        else:
            raise RuntimeError("test behaviour run did not finish within two hours")
        steps["score"] = score_test.remote(run)
        steps["analyse"] = analyse_test.remote(run)
        failure = None
    except Exception as error:  # recorded, never with text
        failure = _brief(error)
    DATA.reload()
    summary = {"run": run, "steps": steps, "failure": failure, "wall_seconds": time.time() - started}
    _write_json(Path("/data/eval") / run / "summary.json", summary)
    DATA.commit()
    return summary


@APP.local_entrypoint()
def main(run: str = "main", wait: bool = False):
    if wait:  # block until done; used by run_all.py (laptop must stay online)
        summary = orchestrate.remote(run)
        print(f"run '{run}' finished; failure: {summary['failure']}")
        if summary["failure"]:
            raise SystemExit(1)
        return
    call = orchestrate.spawn(run)
    print(f"started run '{run}' (call {call.object_id})")
