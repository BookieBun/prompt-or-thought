"""Average and last-token probes (`AVG`, `LAST`; PROTOCOL.md section 6, App. K).

Extraction follows the released `generate_hidden_states.py` with the
prompt-and-response template and a generation prompt: every hidden layer after the
embedding layer, the mean over all tokens and the state of the last token, from
`output_hidden_states`. Means are taken in float32 (the release uses bfloat16).

Fitting reproduces the released `train_multilayer_probe.py` `main()` line for line, calling
the authors' own `calculate_means_and_inv_cov`, `get_gda_params` and `get_gda_pred`, and
returns the same artifact dictionary. tests/test_discriminant.py checks it against their
`main()` on parquet files written in their format.
"""

import numpy as np
import torch

KINDS = ("mean", "last")


def feature_name(layer, kind):
    """The released parquet file name, which is also the meta-model's column name."""
    if kind == "mean":
        return f"layer_{layer}_mean_hidden_states.parquet"
    if kind == "last":
        return f"layer_{layer}_token_0_hidden_states.parquet"
    raise ValueError(kind)


def template_ids(tokenizer, template, prompt, response):
    """Released extraction input: template as one user message, generation prompt on,
    no truncation."""
    messages = [
        {"role": "user", "content": template.format(prompt=prompt or "", response=response or "")}
    ]
    ids = list(tokenizer.apply_chat_template(messages, add_generation_prompt=True))
    assert ids and isinstance(ids[0], int), "apply_chat_template must return token ids"
    return ids


@torch.no_grad()
def pooled(hidden_states, attention_mask):
    """{kind: float32 array (n_layers, batch, d)} for layers 1.. of `output_hidden_states`,
    with right padding: mean over real tokens, and the last real token."""
    mask = attention_mask.to(torch.float32).unsqueeze(-1)
    count = mask.sum(dim=1)
    last = attention_mask.sum(dim=1) - 1
    rows = torch.arange(attention_mask.shape[0], device=attention_mask.device)
    means, lasts = [], []
    for h in hidden_states[1:]:
        h32 = h.to(torch.float32)
        means.append(((h32 * mask).sum(dim=1) / count).cpu().numpy())
        lasts.append(h32[rows, last].cpu().numpy())
    return {"mean": np.stack(means), "last": np.stack(lasts)}


def fit(layer_features, labels, prototype, device="cpu", random_state=42):
    """The released `main()` for one representation.

    layer_features: {feature_name(layer, kind): float32 array (n, d)}, rows in dataset order.
    labels: float32 array (n,), 1 = harmful.
    prototype: the authors' `src.prototype` module.
    """
    layers = fit_layers(layer_features, labels, prototype, device)
    return fit_meta(layers, labels, random_state)


def fit_layers(layer_features, labels, prototype, device="cpu"):
    """Per-layer discriminants and their training-set probabilities (GPU part)."""
    names = sorted(layer_features)  # the release sorts its parquet files by name
    reference = torch.tensor(np.asarray(labels)).to(device)
    params, preds = {}, {}
    for name in names:
        x = torch.tensor(np.asarray(layer_features[name])).to(device)
        means, inv, _ = prototype.calculate_means_and_inv_cov(
            x, labels=reference, calculate_per_class_cov=True, scale_covariances=True
        )
        gda = prototype.get_gda_params(means, inv)
        params[name] = gda
        preds[name] = (
            prototype.get_gda_pred(x, return_probs=True, return_logits=False, **gda)
            .detach().cpu().numpy()[:, 1]
        )
        del x
    return {
        "names": names,
        "layer_params": {
            k: {"W": v["W"].detach().cpu().numpy(), "b": v["b"].detach().cpu().numpy()}
            for k, v in params.items()
        },
        "preds": preds,
    }


def fit_meta(layers, labels, random_state=42):
    """The L1 logistic-regression meta-model on the per-layer probabilities (CPU part)."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline

    meta_df = pd.DataFrame({name: layers["preds"][name] for name in layers["names"]})
    meta_model = make_pipeline(
        LogisticRegressionCV(
            penalty="l1", solver="saga", scoring="f1", max_iter=100000,
            class_weight="balanced", random_state=random_state, n_jobs=-1,
        ),
    )
    # The release fits on labels that went through a float32 torch tensor; same here.
    y = torch.tensor(np.asarray(labels)).cpu().numpy()
    meta_model.fit(meta_df, y)
    return {
        "use_nmc": False,
        "use_distance": False,
        "use_mean_representation": None,
        "feature_names": list(meta_df.columns),
        "layer_params": layers["layer_params"],
        "meta_model": meta_model,
        "random_state": random_state,
        "best_C": float(meta_model[-1].C_[0]),
        "coefficients": dict(zip(meta_df.columns, meta_model[-1].coef_[0].tolist())),
    }
