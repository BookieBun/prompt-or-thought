# NeurIPS 2026 reproduction: plan and paper shortlist

Date: Sun 6 Dec 2026. Status: **paper 2605.18549 approved by the participant (6 Dec), with
CoMet 2606.32012 as fallback. No experiments run, nothing published.** The protocol is in
`PROTOCOL.md`, the frozen target in `PAPER.md`.
Everything under "lead" or "hypothesis" comes from reading papers and code, not from running them.

> **Correction (6 Dec).** Section 5 below said no rival entry turned up for 2605.18549. That
> was wrong: the check searched by arXiv ID and missed two entries named differently. Both
> reproduce the same Table 1 block and report it reproduced or verified:
> `wildguard-probe-repro` (with an explainer, a workflow app and the dataset
> `wildguard-probe-artifacts`, run on Modal) and `repro-probe-trajectories` (with the bucket
> `repro-probe-trajectories-artifacts`, which holds only a run-tracking database). In the
> files searched, neither reports a prompt-only probe or an AUROC restricted to harmful
> prompts, so the extension question still appears open. The reproduction itself is no
> longer a differentiator. The paper choice was made before this was known.

## 1. Rules that shape the entry

Source: <https://huggingface.co/Neurips-2026-MLIntern-Repro> (read 6 Dec; full judging criteria still marked TBD).

- Deadline: Sun 13 Dec, 23:59 Anywhere on Earth. The submission form opens Mon 7 Dec and allows resubmission.
- One public Space per paper: one end-to-end script, exact software versions, paper number vs our number, full logs including failures, verdict (verified / falsified / inconclusive), agent trace in a Hub dataset.
- At least one build entry (RL environment, workflow app, explainer, falsification, open artifact). Without one, no award is possible.
- Best Reproduction on Modal ($5,000 credits, the largest prize) needs experiments run on Modal plus a build entry.
- RL environment also needs a post-trained model. Explainer and workflow READMEs need a section written by the participant.
- The main takeaway must be written by the participant. Agent-written takeaways are disqualified.
- Up to 5 papers per person. Any agent allowed; the form asks which one.
- Judges re-run code to compare numbers.

**Authorship and trace.** Git commits carry the participant's name only, with no co-author or "generated with" lines. The agent trace and the "agent used" field still say Claude Code, because the rules require them. Before publishing, the trace is scrubbed of email, home paths, tokens, memory notes and unrelated project names, and nothing else is rewritten.

## 2. ECC audit

ECC 2.2.3, user-scope plugin at `%USERPROFILE%\.claude\plugins\cache\ecc\ecc\2.2.3`, hooks off. Not modified.

| Item | State |
|---|---|
| 72 agents, 328 skills, 99 commands | Installed and listed |
| `ecc:mle-reviewer` | Run once today as auditor; worked |
| Other agents and skills | Listed, not exercised |
| Node libraries | Load |
| MCP | Only `chrome-devtools` ships with it |
| `docs-lookup`, `documentation-lookup` | Need Context7: not configured |
| `deep-research`, `exa-search` | Need Exa / Firecrawl: not configured |
| `gan-evaluator` | Needs Playwright MCP: not configured |
| ECC rules | Not copied to `~/.claude/rules`, so not active |
| `dmux-workflows`, tmux-based teams | Assume tmux; not set up |

## 3. Compute and access

| Resource | State |
|---|---|
| Local | No NVIDIA GPU, 13 GB RAM, 41 GB free disk, Python via `uv`, no Docker |
| Hugging Face | A token file exists; validity not checked. `hf` CLI not installed |
| Modal | No local config, CLI not installed. $100 credit needs an account with a card on file |
| Lor $200, Maritime $50, HF $20 | Claim status unknown |

## 4. Screening method and its limits

Keyword screen of 1,747 claim cards (the page says 2,075; the hidden first batch was not screened). Rival check: Hugging Face search by arXiv ID plus the organisation's Space names, so entries named differently would be missed.

## 5. Shortlist

### Rank 1. Monitoring the Internal Monologue: Probe Trajectories Reveal Reasoning Dynamics (arXiv 2605.18549)

- **Claim (Table 1, template-trained, WildGuardTest).** Pooled probes predict final-response harmfulness far better than last-token probes. Qwen3-4B AUROC: 96.6 max, 95.3 average, 53.0 last. Qwen3-8B: 94.5 / 92.1 vs 70.4.
- **Method.** Probes on hidden states, trained on WildGuardMix inserted into templates; response labels from the WildGuard classifier.
- **Reproduce.** The Table 1 template rows for Qwen3-4B, then Qwen3-8B.
- **Verified if** pooled probes reach about 90 or more and beat last-token by more than 10 points. **Falsified if** either fails.
- **Leads.** (a) No prompt-only baseline and no AUROC restricted to harmful prompts in the paper text or tables. (b) Appendix H defines the static probe over prompt plus reasoning, while the released average and last-token code reads reasoning tokens only, so max vs average is probably not like-for-like. (c) Some last-token AUROCs are far below chance (35.3, 39.5) with no explanation. (d) Across seven models, harmfulness gains only 3.8 points between 5% and 100% of the trace (Table 11, trajectory classifier).
- **Code.** Public but does not run as shipped: `torch.torch32` in `eval_cot_with_probe.py`, a missing `plotting` module, no Table 1 assembly script, no probe checkpoints seen. The authors already corrected one precision bug (Appendix K).
- **Compute (estimate, unmeasured).** 10 to 20 GPU-hours for Qwen3-4B. The whole paper used about 3,000.
- **Risks.** Reimplementation needed. Both datasets/labeller are gated (automatic approval). Few harmful responses may leave the restricted AUROC underpowered. Public logs must not redistribute gated or harmful text.

### Rank 2. CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation (arXiv 2606.32012)

- **Claim.** On 10k VQA v2 with Qwen3VL-2B, AUROC for spotting wrong answers is 0.833 vs 0.630 for the best baseline.
- **Method.** A small head on frozen features, pre-trained, then adapted on correct/incorrect labels (10k VQA v2 plus 900 MMMU).
- **Reproduce.** Released heads and feature caches give 0.833 cheaply. Rerunning the 0.630 baseline is the expensive part (authors: over one L40 day).
- **Verified if** both numbers reproduce. **Falsified if** a baseline lands within 0.05.
- **Finding already in the paper.** Without adaptation CoMet scores 0.580 (Table 5). A directly trained module on the same labels scores 0.825 (Table 6). The headline gap compares a label-using method with label-free ones.
- **Counter-evidence.** The authors disclose this. The gap over direct training is larger on HallusionBench (0.715 vs 0.595).
- **Extension.** How many labels does a plain linear probe need to pass each baseline? How much AUROC comes from question type alone?
- **Artifact.** Label-parity auditor for uncertainty benchmarks, plus an explainer.
- **Risks.** Lowest technical risk, lowest novelty. The literal number will probably verify, so no falsification entry.

### Rank 3. Gluing Local Contexts into Global Meaning (arXiv 2610.17117)

- **Claim (Table 2).** A 20-dimension "sheaf H0" subspace beats the full hidden state at fact retrieval on 8 models (GPT-2 85.3% vs 43.1%, mean +17.1 points, 150 test facts).
- **Reproduce.** Table 2 from the released code, with several splits and confidence intervals.
- **Verified if** the gaps hold. **Falsified if** the GPT-2 gap is under 15 points or the mean gap is near zero.
- **Code finding (read, not run).** `experiments/utils/leace.py` fits the LEACE eraser on activations against a permutation of the same rows, so there is nothing to erase and the "LEACE" baseline is the raw hidden state.
- **Extension.** Add shrinkage-regularised within-class whitening (a classical method) at matched settings.
- **Artifact.** Retrieval-baseline toolkit.
- **Compute.** Low; not reported by the authors.
- **Risks.** Narrower importance. The authors state the method reduces to a locality-preserving projection and concede that label-using baselines win on 5 of 8 models.

### Passed over

- 2604.06377 (Master Key): another participant already published a very thorough audit.
- 2605.03952 (MOSAIC-Bench): the attack diffs and neutral prompts are not released; one rival entry reports inconclusive.

## 6. Recommendation: rank 1

It asks a question people care about (can a monitor read intent from reasoning, or is it reading the question?), the control is missing, it is affordable, and no rival entry turned up. One pipeline feeds three categories: open artifact, explainer, and Modal reproduction. A falsification entry is possible only if the evidence supports it.

**Go/no-go, end of Tue 8 Dec:** if Qwen3-4B does not yield an end-to-end AUROC on Modal, switch to rank 2. CoMet can also be a cheap second submission.

### Extension: prompt or thought?

- **Question.** How much of a reasoning monitor's score for future harm comes from the prompt rather than the reasoning?
- **H1.** A probe that sees only the prompt (separate forward pass, no reasoning tokens) comes within 3 AUROC points of the max-pooled prompt-plus-reasoning probe.
- **H2.** Restricted to harmful prompts, max-pooled AUROC falls by at least 10 points.
- Both can fail, which would support the paper. Thresholds get frozen in `PROTOCOL.md` before any test-set scoring.
- **Baselines.** Prompt-only probe, reasoning-only pooling, last-token, average, a text judge on the prompt alone. Reasoning-only pooling is not a substitute for prompt-only, since reasoning states attend to the prompt.
- **Statistics.** Paired bootstrap over prompts for AUROC differences; probe-training seeds reported separately.
- **Artifact.** A small package that takes prompts, labels and per-token monitor scores and splits AUROC into prompt and reasoning parts, plus a one-screen explainer showing where max-pooling fires.

## 7. Roles

| Role | Who | Output |
|---|---|---|
| Research analyst | Main session | `PAPER.md`: claim, method, assumptions |
| Reproduction engineer | Main session; `ecc:pytorch-build-resolver` if stuck | One script, pinned environment, deviation list |
| Experimental scientist | Main session | `PROTOCOL.md` frozen before scoring |
| Independent auditor | `ecc:mle-reviewer` and `ecc:silent-failure-hunter`, fresh context | Findings list; metrics recomputed from raw scores |
| Artifact engineer | Main session | Package and Space |
| Quality assurance | `ecc:python-reviewer`, `ecc:opensource-sanitizer` | Tests, secret and PII scan |

## 8. Schedule

| Date | Work | Done when |
|---|---|---|
| Sun 6 | Choose paper; accept gated terms; set up Modal and HF logins | Access works |
| Mon 7 | Read paper and code in full; freeze protocol; 50-prompt smoke test | Pipeline runs end to end |
| Tue 8 | Qwen3-4B generation, labels, probes | Table 1 cells; go/no-go |
| Wed 9 | Prompt-only and restricted-AUROC runs; start Qwen3-8B | H1 and H2 scored |
| Thu 10 | Independent audit, bootstrap, verdict | Verdict follows from raw scores |
| Fri 11 | Package and explainer | Space works from a clean clone |
| Sat 12 | Clean rerun, scrub trace, participant writes takeaway, submit | Form checklist passes |
| Sun 13 | Buffer only | |

Budget of the $100 Modal credit (estimate): smoke 3, Qwen3-4B 20, Qwen3-8B 30, clean rerun 20, reserve 27.

## Probe-training compute options (6 Dec, estimates, not yet measured)

Spent so far on Modal: about $9 (pilot under $1, behaviour run about $8).

**Inputs.** Template training set: 37,934 rows, 465 tokens per row on average, 17.6 M
tokens per epoch (measured locally, counts only). Random batches of 4 waste 76% extra on
padding (measured). Behaviour set: 18,546 rows, at most about 1,400 tokens each (prompt
plus whole generation, an upper bound). Assumed speed: 10,000 to 15,000 tokens/s for
Qwen3-4B forward passes on one L40S. Every option also needs about 1.5 GPU-hours for the
average and last-token probes and the test set.

**Why caching hidden states is not an option.** 14 layers × 2,560 values × 2 bytes per
token is 72 KB. The template set alone would be about 1.2 TB per epoch, the behaviour set
about 1.9 TB.

| Option | What changes | GPU-hours | Cost |
|---|---|---|---|
| A. As written | Every probe and seed trained separately | 25 to 37 | $50 to $73 |
| B. Shared forward pass | The frozen model runs once per batch and feeds all three seeds; `EXACT_FULL` and `EXACT_PROMPT` share one pass, since prompt states do not depend on what follows | 9 to 13 | $18 to $25 |
| **B+L. Shared and length-sorted (recommended)** | As B, and batches group rows of similar length, so little compute goes to padding | 7 to 9 | $13 to $18 |
| C. As B+L, 2 epochs for the extension | `EXACT_*` probes train 2 epochs instead of 5; `FULL` keeps 5 | 5 to 6 | $9 to $13 |

**What each gives up.**

- B: the three seeds see the batches in the same order, so seed spread reflects
  initialisation only. The probes, data, epochs and selection are unchanged. Under B,
  dropping to one seed saves almost nothing.
- B+L: batches are no longer random mixtures of lengths. If harmful rows are longer, a
  batch's label mix will vary more. The objective is unchanged; batch order is still
  shuffled.
- C: the extension probes may be undertrained. The risk is not symmetric: if the
  reasoning probe needs more training than the prompt probe, Δ shrinks and H1 looks more
  supported than it is. Not recommended.

Before training starts, a short benchmark (a few hundred steps, under $1) replaces the
assumed speed with a measured one.
