# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius, white-circle
- Team lead: @Arshgill01
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

We post-trained Muse-Glimmer-30B with Halo to write OpenAI Triton kernels from a PyTorch reference
function. Two rounds of LoRA SFT on verified teacher completions (Nebius Token Factory), each followed by
offline GRPO (`loss_type: dapo`) with rewards from a GPU verifier, gave four adapters whose weighted sum
(0.50 / 0.40 / 0.50 / 0.25, Soup C) was picked as one rank-256 LoRA by a preregistered dev-split rule
(`PREREGISTRATION.md`); a third SFT/GRPO round produced `sft_v3` and `grpo_v3_ep1`. The code is in
`competition/ft_meta/`.

**Status:** **Model withdrawn under Amendment 4 (pending final review).** No adapter cleared the
preregistered out-of-distribution rule, and every tested adapter — including `sft_v3` scaled down to 0.50
and 0.25 — lost 13 to 27 points on strict instruction following (IFEval-style guard), failing the -10 pp
lower-bound guard. Pending final sign-off, the submission is the negative-result writeup, evals, and data.

## Result

Headline: correct@1 on `eval_ood2`, 48 tasks from three kernel archetypes written and frozen before any
model saw them. 1x H200, pass@1, temperature 0.2, seeds 42, 100, 2026, base and adapter in the same job:
**15.28% → 6.94%, a drop of 8.33 points (95% paired bootstrap CI -17.36 to +0.69)**. Compile@1 rises from
22.22% to 43.06% (+20.83, CI +9.03 to +32.64). Most of the loss is the transpose archetype (base 17/48
runs correct, adapter 1/48).

- GSM8K test items 51-1,319 (clean regression check): 85.26% → 87.08% (+1.81, CI -0.55 to +4.18). All
  1,319 items: 85.37% → 87.11% (+1.74, CI -0.61 to +4.02).
- KernelBench L1, 41-problem subset: 23.58% → 26.83% (+3.25, CI -8.13 to +16.26); compile@1 26.83% →
  52.85%. Soup C's weights were chosen earlier on a set that included KernelBench L1 (seed 42), so this
  number carries selection bias.
- `eval_id` (appendix): 8.89% → 68.89% (+60.00, CI +43.33 to +75.56). It carries the same selection bias,
  and 11 of its 30 items share a training template.

The adapters learned the format and the training distribution and kept GSM8K; on kernels with new memory
patterns none helped, and all follow instructions worse. A second preregistered attempt (`ft-meta-prereg-v3`)
scored the other three candidates on `eval_ood2` (`sft_v3` +3.47, `grpo_v3_ep1` -12.50, `soup_v2v3_mid`
-6.25 pp); none cleared a 95% interval above zero. A White Circle audit of saved responses and 1,556
positively rewarded GRPO rollouts found one reward hack accepted by the KernelBench verifier (in a base
response) and none in the rollouts. Exploratory Amendment 3 (`ft-meta-prereg-v3-explore`) found both Soup C
and `sft_v3` below base on `eval_ood3` (18.06% and 24.31% vs 30.56%) and on IFEval (64.0% and 70.0% vs
91.0%). An exploratory strength sweep on `sft_v3` (Amendment 4, `ft-meta-prereg-v4-scale`) tested `s` =
0.50 and 0.25: IFEval stayed below the -10 pp lower bound (74.0% and 78.0% vs 91.0%) even as GSM8K-train
rose (92.0% and 95.0% vs 86.0%), `eval_id` fell from 63.33% to 31.11% and 17.78% (base 8.89%), and
`eval_ood3` stayed below base (11.81% and 25.00% vs 30.56%). Rule outcome: `none: model withdrawn`.

## How to reproduce

```bash
python -m competition.ft_meta.eval --adapter <adapter repo> --suite test --splits eval_ood2 \
  --seeds 42,100,2026 --batch-size 48 --out /tmp/eval_s{seed}.json
```

Drop `--adapter` to score the base model. `--task-seed N` draws fresh items from the same generators and
redraws any whose fingerprint matches a training task. KernelBench L1:
`python -m competition.ft_meta.eval_kernelbench --adapter <adapter repo> --seeds 42,100,2026 --repair-turns 0
--batch-size 48 --out /tmp/kb_s{seed}.json`.

## What it builds on

- White Circle Halo; Meta Muse-Glimmer-30B
- ScalingIntelligence/KernelBench (Level 1, evaluation only); openai/gsm8k (evaluation only);
  HuggingFaceH4/ultrachat_200k (177 replay rows)
- Related work, not evaluated: Meta's KernelLLM

## Limits

Trained only on elementwise, reduction, normalization, scan and routing kernels; no GEMM, convolution or
pooling. KernelBench results cover 41 of the 100 Level-1 problems (matrix multiplication, pooling and
convolution excluded by a rule fixed before the first result). All numbers come from one GPU type (H200)
and one harness (Hugging Face `generate`).

## Acknowledgment

- Rules read and accepted by: @Arshgill01, 2026-12-08
