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
offline GRPO (`loss_type: dapo`) with rewards from a GPU verifier, gave four adapters; the shipped adapter
is their weighted sum (0.50 / 0.40 / 0.50 / 0.25), stored as one rank-256 LoRA. The code is in
`competition/ft_meta/`.

The adapter was picked by a rule committed before any candidate was scored (`PREREGISTRATION.md`): most
items correct on a 95-item dev split, with a GSM8K-train guard. It tied with another soup within 2 items and
won on GSM8K-train accuracy; a third candidate, `sft_v3`, scored best on the dev split's OOD part.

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

The adapter learned the format and the training distribution and kept GSM8K; on kernels with new
memory patterns it did not help, and it follows instructions worse. A second preregistered attempt (tag `ft-meta-prereg-v3`)
scored the other three candidates on `eval_ood2` and required a gain with a 95% interval above zero
(sft_v3 +3.47, grpo_v3_ep1 -12.50, soup_v2v3_mid -6.25 points); none cleared, so no adapter ships an
improvement and the reserved holdout `eval_ood3` was not run. A White Circle audit of the saved responses
and of the 1,556 positively rewarded GRPO rollouts found one reward hack the KernelBench verifier accepted,
in a base-model response, and none in the rollouts. An exploratory battery afterwards (tag `ft-meta-prereg-v3-explore`) found
the shipped adapter below base on the second holdout `eval_ood3` (18.06% vs 30.56%) and on an
IFEval-style instruction-following sample (64.0% vs 91.0%); `sft_v3` was below base on both too
(24.31%, 70.0%).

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
