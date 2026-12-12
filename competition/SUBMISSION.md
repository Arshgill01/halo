# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category: sft-step-time
- Reference row: muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Interactive explorer: https://halo-performance-atlas.lovable.app
- Team lead: @Arshgill01
- Branch of the public fork that holds the final code: opt-meta-submission

## What changed and why

This submission speeds up single-GPU bf16 LoRA SFT for Muse Glimmer 30B in `halo/kernels/muse_glimmer.py` and `halo/models/families/muse_glimmer.py`, registered during model preparation in `halo/model_loading/model_preparation.py`. Fused Triton kernels replace separate elementwise ops for RMSNorm, CenteredRMSNorm, PostResidualPreNorm, QK-norm with inverted-RoPE backward, and attention gating. Fused LoRA projections regenerate dropout masks in backward with stateless Triton Philox-4x32 (seven rounds) and recompute slim norms in backward, avoiding seven retained dropout input copies and byte masks per live layer (168 KiB per token per live layer). Valid tokens are compacted before Liger fused linear cross-entropy with logit softcapping.

A dynamic submodule checkpoint planner replaces uniform layer checkpointing. When all 52 layers fit in GPU HBM up to 8,192 tokens, the decoder stack captures into a CUDA graph; on short-context max-batch shapes that exceed HBM, the planner adds cgroup-bounded async PCIe MLP offload (up to 28 gate/up pairs). The planner, CUDA graph, offload, and fused head switch off outside single-GPU training; DTensor-sharded norms/linears/head and CPU/fp64 runs fall back to upstream, while weightless kernels and plain-CUDA RMS norms may still run.

![How Halo decides what to recompute](figures/architecture-before-after-astra.png)

## Result

Throughput on `muse-glimmer-30b-sft-lora-1gpu` improves from 3,780.9 to 7,689.0 tokens/s/GPU, a 2.0337x geometric-mean speedup (+103.37%). The run used 1x NVIDIA B200 on base `d18283633f241412d888c2d9a3c3858698be38bd`, 25 steps, 1 discarded warm-up launch per side, 3 interleaved repeats per side, and seed 42. All 11 distinct points passed all 7 checks across 3 repeats per side: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

![Official 1x B200 sweep and H200 component ablation](figures/b200-speedup-and-ablation.png)

| Point | Base (tokens/s/GPU) | Patched (tokens/s/GPU) | Base / Patched Peak GiB |
|---|---:|---:|---:|
| seq 1k, batch 1 | 1,860.9 | 6,585.6 | 61.0 / 67.8 |
| seq 1k, largest batch that fits (32) | 4,101.4 | 8,072.6 | 165.9 / 150.3 |
| seq 2k, batch 1 | 3,576.6 | 7,781.7 | 64.4 / 77.3 |
| seq 2k, largest batch that fits (16) | 4,099.6 | 7,943.2 | 165.9 / 150.3 |
| seq 4k, batch 1 | 3,981.5 | 8,569.4 | 71.2 / 96.2 |
| seq 4k, largest batch that fits (8) | 4,095.8 | 7,783.2 | 165.9 / 150.3 |
| seq 8k, batch 1 | 4,131.7 | 8,870.7 | 84.7 / 134.1 |
| seq 8k, largest batch that fits (4) | 4,226.2 | 7,649.3 | 165.9 / 150.3 |
| seq 16k, batch 1 | 4,163.1 | 8,071.7 | 111.8 / 162.1 |
| seq 16k, largest batch that fits (2) | 4,195.2 | 6,942.6 | 165.9 / 165.4 |
| seq 32k, batch 1 (and largest batch: 1) | 4,055.1 | 6,664.1 | 165.9 / 165.4 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

This command needs 1x NVIDIA B200 inside the public Halo 1.3.0 Blackwell image. I chose `4096x1` because all 52 layers fit in B200 HBM at 96.2 GiB peak without async PCIe MLP offload. Host-RAM and cgroup differences on rerun machines therefore do not affect the run. On a clean B200 clone from an empty cache and scratch root with no tokens, the cold first launch takes 5.9 minutes including model download and data build. Warm launches take 1.30 minutes on base and 1.13 minutes on head, and all 4 launches finish in 10.64 minutes.

## What it builds on

- Halo 1.3.0 (`https://github.com/whitecircle/halo`)
- Liger-Kernel `fused_linear_cross_entropy` (`https://github.com/linkedin/Liger-Kernel`)
- Triton Philox-4x32 counter-based PRNG, seven rounds (`https://github.com/triton-lang/triton`, Salmon et al. SC '11)
- HuggingFace Transformers `modeling_muse_glimmer`, PEFT `LoraLinear`, and FlashAttention-4

## Limits

This patch targets single-GPU bf16 LoRA SFT only. The planner, CUDA graph, offload, and fused head switch off outside single-GPU training; DTensor-sharded norms/linears/head and CPU/fp64 runs fall back to upstream, while weightless kernels and plain-CUDA RMS norms may still run. Batch-1 points through 16k use more GPU memory than base (such as 111.8 to 162.1 GiB at 16k batch 1) to avoid activation recomputation (32k batch 1 drops 0.5 GiB). The four short-context max-batch points at 1k batch 32, 2k batch 16, 4k batch 8, and 8k batch 4 engage async PCIe MLP offload bounded by host RAM and cgroup v2 `memory.max`. The banked `cc19cf05` diff spans 4,622 insertions across 10 files and keeps two `UPPER_SNAKE` mutable offload globals that fail `tests/cpu/conventions::test_mutable_module_state_names`. CUDA graph capture in `cc19cf05` does not wrap `autocast(..., cache_enabled=False)`. That does not affect this row because autocast is off, though callers enabling `autocast(cache_enabled=True)` fall back to eager execution.

## Acknowledgment

- Rules read and accepted by: @Arshgill01, 2026-12-08
