# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius, lovable
- Team lead: @Arshgill01
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

We post-trained `meta-models/Muse-Glimmer-30B` with White Circle Halo into **Glimmer-Triton-30B**, a PyTorch-to-OpenAI-Triton GPU kernel compiler. We built a zero-contamination procedural benchmark (`GlimmerKernelBench`: 13 training archetypes, 30 unseen in-distribution compositions, and 30 out-of-distribution tasks from 6 completely unseen archetypes), synthesized 1,211 GPU-verified single- and multi-turn repair trajectories via Nebius Token Factory verified on a 20-container Modal L40S fleet, and trained two rounds of Halo SFT + Execution/Speedup Offline GRPO (`loss_type: dapo`). Finally, we merged the four Halo LoRA adapters via linear weight-space model souping (`0.50 v1_SFT + 0.40 v1_GRPO + 0.50 v2_SFT + 0.25 v2_GRPO`) into a standalone BF16 checkpoint to maximize kernel accuracy while eliminating general-capability regression.

## Result

Headline metric: **GlimmerKernelBench `correct@1` (`pass@1`)** on 1× NVIDIA H200 (`seeds 42, 100, 2026`, `reasoning_effort="low"`, `max_new_tokens=3072`, `temperature=0.2`, AST + runtime `JITFunction.run` anti-cheat, 3-shape `assert_close` including non-power-of-2 tails): **13.33% → 58.89%** (+45.56 pp).

- GlimmerKernelBench `pass@1` overall (60 tasks, 3-seed mean): `13.33% → 58.89%`
- GlimmerKernelBench `compile@1` overall (60 tasks, 3-seed mean): `16.11% → 79.44%`
- GlimmerKernelBench `eval_id` `correct@1` (30 tasks, 3-seed mean): `17.78% → 74.44%`
- GlimmerKernelBench `eval_ood` `correct@1` (30 unseen-archetype tasks, 3-seed mean): `8.89% → 43.33%`
- GlimmerKernelBench `fast_1.2x@1` overall (60 tasks, 3-seed mean): `12.78% → 57.22%`
- GlimmerKernelBench `repair@2` overall (60 tasks, 1-turn compiler feedback, H200): `28.33% → 62.78%`
- GlimmerKernelBench `repair@2` `eval_ood` (30 unseen-archetype tasks, H200): `36.67% → 48.89%`
- External Stanford `KernelBench` Level 1 `compile@1` (41 unseen `ModelNew` ops, H200, seed 42): `26.83% → 58.54%`
- External Stanford `KernelBench` Level 1 `correct@1` (41 unseen `ModelNew` ops, H200, seed 42): `24.39% → 34.15%`
- External Stanford `KernelBench` Level 1 `fast_1.0x@1` (41 ops, H200, seed 42): `4.88% → 9.76%`
- External Stanford `KernelBench` Level 1 geo speedup (correct ops, H200, seed 42): `0.668× → 1.329×`
- GSM8K general capability retention (50 test items, 3-seed mean): `88.0% → 88.0%`

## How to reproduce

```bash
python -m competition.ft_meta.eval --model meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --reasoning-effort low --max-new-tokens 3072 --seed 42 --batch-size 16 --gsm8k-n 50 --repair-turns 1 --out /tmp/glimmer_triton_eval.json
```

Needs 1× NVIDIA H200 (80+ GiB VRAM), ~17 minutes per seed. Swap `--model` to the published `Glimmer-Triton-30B` checkpoint (with `--revision none`) to score the post-trained model. External Stanford `KernelBench` Level 1 runs via `python -m competition.ft_meta.eval_kernelbench --model <MODEL_ID> --revision none --seed 42 --batch-size 16 --repair-turns 1 --out /tmp/kb_l1.json`.

## What it builds on

- White Circle Halo (https://github.com/whitecircle/halo)
- Meta Muse-Glimmer-30B (https://huggingface.co/meta-models/Muse-Glimmer-30B)
- ScalingIntelligence/KernelBench Level 1 (https://huggingface.co/datasets/ScalingIntelligence/KernelBench)
- HuggingFaceH4/ultrachat_200k (https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
- openai/gsm8k (https://huggingface.co/datasets/openai/gsm8k)

## Limits

Trained on fused elementwise, reduction, normalization, scan, and routing Triton kernels (`def solve(...)`), not tiled GEMM/Conv/Pool tensor-core kernels (which are excluded from the 41-op external `KernelBench` Level 1 slice). Zero-shot external `KernelBench` `repair@2` (`34.15%`) is bounded by the unseen stateful `class ModelNew(nn.Module)` format and 40s per-kernel subprocess timeout.

## Acknowledgment

- Rules read and accepted by: @Arshgill01, 2026-12-08
