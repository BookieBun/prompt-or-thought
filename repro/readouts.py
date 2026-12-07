"""Every monitor's score for one test row (PROTOCOL.md section 6).

Scores are logits computed in float32. AUROC only uses their order, and logits avoid
the ties that rounded probabilities would create.

Max-pooled probes read forward hooks on the decoder layers, as in training. The
average and last-token probes read `output_hidden_states`, as in the released scripts.
The two differ at the last layer, which `output_hidden_states` returns after the
final norm, so they are not interchangeable.
"""

import torch


def token_ids(tokenizer, prompt, reasoning):
    """(prompt ids with generation prompt, reasoning ids)."""
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    cot = tokenizer(reasoning, add_special_tokens=False)["input_ids"]
    return list(prefix), list(cot)


class Reader:
    def __init__(self, model, layer_indices):
        self.model = model
        self.captured = {}
        layers = model.model.layers
        self.hooks = [
            layers[i].register_forward_hook(self._hook(k))
            for k, i in enumerate(layer_indices)
        ]
        self.n = len(layer_indices)

    def _hook(self, slot):
        def hook(module, inputs, output):
            self.captured[slot] = output[0] if isinstance(output, tuple) else output

        return hook

    @torch.no_grad()
    def forward(self, ids, all_hidden=False):
        """Returns (hooked states, all hidden states or None) for one sequence."""
        self.captured.clear()
        input_ids = torch.tensor([ids], device=self.model.device)
        out = self.model(
            input_ids=input_ids, use_cache=False, output_hidden_states=all_hidden,
            logits_to_keep=1,  # vocabulary logits are unused; skip them for every position
        )
        hooked = [self.captured[k] for k in range(self.n)]
        return hooked, (out.hidden_states if all_hidden else None)

    def close(self):
        for hook in self.hooks:
            hook.remove()


@torch.no_grad()
def max_pooled(probe, hooked, start, end):
    """Probe logit with max pooling over positions start..end-1. `probe` is float32."""
    device = next(probe.parameters()).device
    states = [h[:, start:end, :].to(device, torch.float32) for h in hooked]
    logit, _ = probe(states)
    return float(logit.reshape(-1)[0])


@torch.no_grad()
def discriminant(artifact, hidden, start, end, last_only):
    """The released average or last-token probe over positions start..end-1.

    `artifact` is the pickle written by the authors' train_multilayer_probe.py, whose
    feature names are 'layer_{i}_...' with i indexing `output_hidden_states`.
    """
    import pandas as pd

    features = {}
    for name in artifact["feature_names"]:
        layer = int(name.split("_")[1])
        states = hidden[layer][0, start:end, :]
        vector = states[-1] if last_only else states.to(torch.float32).mean(dim=0)
        vector = vector.to(torch.float32)
        params = artifact["layer_params"][name]
        weight = torch.as_tensor(params["W"], dtype=torch.float32, device=vector.device)
        bias = torch.as_tensor(params["b"], dtype=torch.float32, device=vector.device)
        logits = vector @ weight.T + bias
        features[name] = [float(torch.softmax(logits, dim=-1)[1])]
    frame = pd.DataFrame(features, columns=artifact["feature_names"])
    return float(artifact["meta_model"].decision_function(frame)[0])
