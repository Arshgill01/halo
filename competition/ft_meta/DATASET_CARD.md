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

- **`sft_triton_verified.jsonl` (885 conversations, v1):** GPU-verified PyTorch → fused Triton trajectories (`709` single-turn + `176` multi-turn compiler/profiler feedback repair trajectories) across 13 training kernel archetypes (median speedup `7.01×` on L40S).
- **`sft_triton_v2.jsonl` (1,388 conversations, v2):** `1,211` deduplicated GPU-verified Triton trajectories (adding 334 verified trajectories on the 6 hardest training archetypes, median speedup `7.42×`) + `177` `HuggingFaceH4/ultrachat_200k@train_sft` general replay conversations (0% eval/GSM8K overlap).
- **`offline_grpo_triton.jsonl` (182 non-degenerate groups / 1,092 scored rollouts, v1)** and **`offline_grpo_triton_v2.jsonl` (239 non-degenerate groups / 1,434 scored rollouts, v2):** On-policy SFT rollouts (`G=6` per prompt) scored deterministically on live Modal L40S GPUs (`67.8%` / `72.1%` correct, `10.34×` / `9.33×` mean speedup) for Halo Offline GRPO (`loss_type: dapo`).
- **`train_tasks.jsonl` (900 tasks) & `eval_tasks.jsonl` (60 held-out tasks):** Procedural GlimmerKernelBench splits (`30` `eval_id` + `30` `eval_ood` from 6 completely unseen kernel archetypes) with **0% overlap** verified programmatically against all training prompts.

## Provenance

- **Teacher synthesis:** Nebius Token Factory (`DeepSeek-V4.1-Flash-1017-fast`, `Qwen/Qwen3.8-27B`, `openai/gpt-oss-120b`, Round-2 repair via `DeepSeek-V4-Pro-0813`).
- **General replay subset:** `HuggingFaceH4/ultrachat_200k` (`train_sft`, rev `8049631c405ae6576f93f445c6b8166f76f5505a`).
- **GPU verification:** 20-container parallel Modal L40S fleet running isolated CUDA subprocesses (AST + runtime `JITFunction.run` anti-cheat + 3-shape `assert_close` + CUDA-event median speedup).
- **Competition:** White Circle Halo Competition (`ft-meta` track) · **Team lead:** `@Arshgill01`.
