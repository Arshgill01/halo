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

I post-trained Muse-Glimmer-30B with Halo to write OpenAI Triton kernels from a PyTorch reference function (`competition/ft_meta/`). Across three rounds of LoRA SFT on verified teacher completions (Nebius Token Factory) and offline GRPO (`loss_type: dapo`), no adapter cleared my preregistered out-of-distribution selection rules, and every tested adapter lost 13 to 27 points on strict instruction following.

**Submitted artifact (Amendment 5, tag `ft-meta-prereg-v5-artifact`):** full-strength `sft_v3` (rank-64 LoRA SFT, 2 epochs on 2,227 rows of `sft_triton_v3.jsonl`, `seed=42`, `lr=1.2e-04`, exported as one scaling-1.0 adapter at `BrightyBrainiac/Glimmer-Triton-30B`). Amendment 4 withdrew the model, which conflicts with the Post-training guide's requirement that a submission include a checkpoint or adapter. I chose full-strength `sft_v3` after all results were known; **it is not claimed as an improvement**. All earlier rule outcomes stand unchanged (v2 Soup C failed `eval_ood2`, v3 cleared nothing, v4 withdrew).

## Result

![Unseen kernel archetypes and adapter strength trade-off](figures/archetype-and-strength-tradeoff.png)

All numbers on 1x NVIDIA H200, base and adapter with the same settings (kernel evals: pass@1, temperature 0.2, seeds 42, 100, 2026; GSM8K and IFEval: greedy). For the submitted adapter (`sft_v3`):

- **IFEval-style instruction following (100 prompts, strict, exploratory):** **91.0% -> 70.0%** (-21.0 pp, 95% CI -31.0 to -12.0).
- **`eval_ood3` (48 frozen OOD tasks, submitted `eval_command`, post-selection):** **30.56% -> 24.31%** correct@1 (-6.25 pp, CI -17.36 to +4.17); compile@1 32.64% -> 53.47% (+20.83 pp, CI +8.33 to +33.33). Whole-tensor reductions drop (2/48 vs base 17/48) while 2D stencils rise (21/48 vs 10/48).
- **GSM8K test:** all 1,319 items 85.37% -> 86.05% (+0.68 pp, CI -1.59 to +2.96); items 51-1,319 85.26% -> 86.21% (+0.95 pp, CI -1.42 to +3.23).
- **`eval_ood2` (48 tasks, v3 selection set):** 15.28% -> 18.75% correct@1 (+3.47 pp, CI -8.33 to +15.28); compile@1 22.22% -> 43.75%.
- **`eval_id` (30 tasks, appendix, in-distribution, near-duplicate of training):** 8.89% -> 63.33% correct@1 (+54.44 pp, CI +37.78 to +70.00); compile@1 11.11% -> 74.44%.

Strength sweep on `sft_v3` (Amendment 4, exploratory): at `s = 0.50` and `0.25`, IFEval stays below the -10 pp bound (74.0% and 78.0% vs 91.0%) even as GSM8K `train[:200]` rises (92.0% and 95.0% vs 86.0%), `eval_id` falls (31.11% and 17.78%), and `eval_ood3` stays below base (11.81% and 25.00%). Earlier v2 pick (Soup C): `eval_ood2` 15.28% -> 6.94% (-8.33 pp, CI -17.36 to +0.69), `eval_ood3` 18.06%, IFEval 64.0%, GSM8K items 51-1,319 87.08%, KernelBench L1 (41-problem subset, selection bias) 23.58% -> 26.83%. A White Circle audit (3,428 checks, $0.00) found one reward hack accepted by my own KernelBench grader, not KernelBench's official checker (a base response) and none in the 1,556 positively rewarded v1/v2 GRPO rollouts or `eval_ood3` responses.

## How to reproduce

Eval (`eval_ood3`, 3 seeds; run base from the same checkout by dropping `--adapter` and writing to `/tmp/base_s{seed}.json`):

```bash
python -m competition.ft_meta.eval --adapter BrightyBrainiac/Glimmer-Triton-30B --suite test --splits eval_ood3 \
  --seeds 42,100,2026 --batch-size 48 --out /tmp/eval_s{seed}.json
```

Train `sft_v3` (exact recipe, Halo 1.3.0, seed 42):

```bash
mkdir -p /tmp/glimmer_triton_data
hf download BrightyBrainiac/glimmer-triton-30b-data v3/sft_triton_v3.jsonl --repo-type dataset --local-dir /tmp/glimmer_triton_dl
cp /tmp/glimmer_triton_dl/v3/sft_triton_v3.jsonl /tmp/glimmer_triton_data/sft_triton_verified.jsonl
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py \
  competition/ft_meta/configs/sft_muse_glimmer_triton.yaml --num_train_epochs=2.0 --learning_rate=1.2e-04 \
  --seed=42 --data_seed=42 --output_dir=/tmp/sft_v3_out
```

## What it builds on

- White Circle Halo; Meta Muse-Glimmer-30B
- ScalingIntelligence/KernelBench (Level 1, evaluation only); openai/gsm8k (test and `train[:200]` guard, evaluation only); google/IFEval (first 100 implemented prompts, evaluation only); HuggingFaceH4/ultrachat_200k (277 replay rows in `sft_v3`, 177 in v2)
- Related work, not evaluated: Meta's KernelLLM

## Limits

Drops 21 points on IFEval and scores below base on `eval_ood3`. Trained on 17 procedural Triton archetypes (including a causal 3-tap depthwise conv and 3D channel pooling) plus 160 synthetic `ModelNew` wrappers, without GEMM, 2D conv, or general cross-program reductions/transposes/scatters (KernelBench L1 evaluation excluded matmul, conv, and pooling by preregistered rule). All numbers come from one GPU type (H200) and one harness (Hugging Face `generate`).

## Acknowledgment

- Rules read and accepted by: @Arshgill01, 2026-12-08
