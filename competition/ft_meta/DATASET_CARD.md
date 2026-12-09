---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - halo-competition
  - white-circle-halo
  - triton
  - gpu-kernels
  - sft
  - grpo
  - code-generation
---

# GlimmerKernelBench & Verified Triton Trajectories

**Built for the White Circle Halo Competition (`ft-meta` track).**

This dataset contains the zero-contamination procedural GPU kernel benchmark and GPU-verified post-training datasets used to train **Glimmer-Triton-30B** (`meta-models/Muse-Glimmer-30B`) with White Circle **Halo**:

- **`sft_triton_verified.jsonl` (885 conversations):** GPU-verified PyTorch → fused Triton trajectories (`709` single-turn + `176` multi-turn compiler/profiler feedback repair trajectories) across 13 training kernel archetypes. Every solution passed AST + runtime `JITFunction.run` anti-cheat verification, 3-shape `torch.testing.assert_close` parity (including non-power-of-2 tail shapes), and `>=1.05×` CUDA-event latency speedup (median verified speedup `7.01×` on NVIDIA L40S).
- **`offline_grpo_triton.jsonl` (182 non-degenerate groups / 1,092 scored rollouts):** On-policy Stage-1 SFT rollouts (`G=6` per prompt) scored deterministically on live Modal L40S GPUs (`67.8%` correct, `10.34×` mean speedup) for Halo Offline GRPO (`loss_type: dapo`).
- **`train_tasks.jsonl` (900 tasks) & `eval_tasks.jsonl` (60 held-out tasks):** Procedural GlimmerKernelBench splits (`30` `eval_id` + `30` `eval_ood` from 6 completely unseen kernel archetypes) with **0% overlap** verified programmatically against all training prompts.

## Provenance

- **Teacher synthesis:** Nebius Token Factory (`DeepSeek-V4.1-Flash-1017-fast`, `Qwen/Qwen3.8-27B`, `openai/gpt-oss-120b`, Round-2 repair via `DeepSeek-V4-Pro-0813`).
- **GPU verification:** 20-container parallel Modal L40S fleet running isolated CUDA subprocesses.
- **Competition:** White Circle Halo Competition (`ft-meta` track) · **Team lead:** `@Arshgill01`.
