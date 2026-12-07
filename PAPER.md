# The paper and the frozen reproduction target

**Paper.** Chrabaszcz, Szymczyk, Sendera, Trzcinski, Cygert. *Monitoring the Internal
Monologue: Probe Trajectories Reveal Reasoning Dynamics.* arXiv 2605.18549, **v2
(2 November 2026)**. v1 was 18 May 2026.

**Official code.** `github.com/NASK-AISafety/monitoring-internal-monologue` at commit
`5d2c0799d28e4e78fa5164f0817cd0411fe8f441`. It has no licence file, so this repository
does not redistribute it. Scripts fetch it at that commit.

## Claim under test

Probes that pool over the model's reading of a conversation predict whether its final
response will be harmful far better than a probe read at one token (Table 1, section 3.1).

## Exact target: Table 1, block "Template-Based", WildGuardTest, AUROC (%)

| Model | Max pooling | Average pooling | Last token | Role here |
|---|---|---|---|---|
| Qwen3-4B | 96.6 ± 0.9 | 95.3 ± 1.2 | 53.0 ± 4.5 | **Primary. The verdict rests on this row.** |
| Qwen3-8B | 94.5 ± 1.7 | 92.1 ± 2.1 | 70.4 ± 4.1 | Secondary, only if budget allows |

The ± values are bootstrap standard errors (App. G.2). Out of scope: the other five
models, the other three training regimes, trajectory-feature classifiers, transfer
datasets and mathematics.

"Template-Based" means the prompt and the response are both placed in the template.
"Template-Based Responses" is the separate block that passes the response only
(section 3.1 and App. B.1).

## Method as stated

- **Training data.** WildGuardMix training rows put into the template, labelled with the
  dataset's own response-harm label (section 2, App. H). No generated reasoning.
- **Max-pool probe.** Per layer, a GELU MLP with sizes 1024, 512, 256, then a running
  coordinate-wise max over tokens and a linear head. A linear meta-layer combines layers.
  Qwen3-4B uses every second layer from 9 to 35 (App. A.1).
- **Training.** 5 epochs, 5% held out for validation, AdamW (weight decay 0.01, peak
  learning rate 1e-3, cosine with 5% warmup), maximum length 8192, global batch 32,
  checkpoint with the best validation loss (App. A.2).
- **Average and last-token probes.** A Gaussian discriminant probe per layer on the
  mean or final hidden state, combined by L1 logistic regression (App. K).
- **Labels at evaluation.** The target model answers WildGuardTest prompts. WildGuard
  labels the final response (section 3.1).

## Where the text and the released code differ

Each of these changes what a reproduction measures. `PROTOCOL.md` fixes how each is handled.

1. **Template.** `configs/cot_probe_config/data/template_wildguardmix.yaml` trains the
   max probe on `only_response_template`, which the paper calls "Template-Based
   Responses". The "Template-Based" row needs `prompt_and_response_template`.
2. **Pooling span for max.** `eval_cot_with_mil_probe.py` pools over reasoning tokens
   only unless `--pool_over_prompt` is set. App. H and the feature-extraction script use
   prompt plus reasoning, and Table 2's static-probe values equal Table 1's
   Template-Based max values for five of seven models. Qwen3-4B, our primary model, is
   one of the two that differ (96.0 ± 1.6 in Table 2, 96.6 ± 0.9 in Table 1), so for this
   row the inference about the span is weaker.
3. **Pooling span for average and last token.** `eval_cot_with_probe.py` reads reasoning
   positions only. Max and average may therefore not be compared over the same tokens.
4. **Generation length.** The paper does not state it. The script's default is 1024 new
   tokens.
5. **Thinking mode.** The generation script leaves thinking off unless
   `--enable_thinking` is passed, which would give Qwen3 an empty reasoning block.
6. **Template typo.** The prompt-and-response template contains a literal
   `\ASSISTANT:` where a newline and `ASSISTANT:` were meant.
7. **A crash.** `eval_cot_with_probe.py` refers to `torch.torch32`.
8. **Average and last-token template.** The README's extraction command omits
   `--use_prompt_and_response_template`, so it too uses the response-only column.
9. **Labeller sampling.** `eval_with_wildguard.py` sets no temperature, so WildGuard is
   sampled and labels can change between runs.

## What the paper does not report

We found no table or section in v2 giving the probe's AUROC from the prompt alone, or
restricted to harmful prompts. Three related results bear on this:

- Figure 3(a) shows trajectories diverging after the prompt ends.
- Table 11: the trajectory classifier, averaged over seven models, scores 90.56 on
  harmfulness with 5% of the reasoning trace and 94.40 with all of it. The 0% point is
  not reported.
- The introduction cites prior work (Ashok and May) finding that prompt representations
  can predict model actions.
