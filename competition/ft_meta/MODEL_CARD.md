---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
base_model_revision: 1297fd7dfeac4598948a5d15886968435c81c2b7
tags:
  - halo-competition
  - white-circle-halo
  - triton
  - gpu-kernels
  - post-training
  - sft
  - grpo
  - dapo
  - muse-glimmer
library_name: transformers
---

# Glimmer-Triton-30B

**Built for the White Circle Halo Competition (`ft-meta` track).**

`Glimmer-Triton-30B` is a post-trained **Meta `Muse-Glimmer-30B`** specialist that compiles arbitrary PyTorch reference functions (`ref_fn`) into fused, boundary-safe OpenAI Triton GPU kernels (`triton_fn`), trained end-to-end with **Halo** via:

1. **Stage 1 — GPU-Verified Supervised Fine-Tuning (Halo SFT, LoRA `r=64`, 2 epochs):**
   Trained on 885 execution-verified Triton trajectories (`709` single-turn + `176` multi-turn compiler/profiler repair trajectories, median verified speedup `7.01×` over PyTorch eager) synthesized via **Nebius Token Factory** (`DeepSeek-V4.1-Flash`, `Qwen3.8-27B`, `gpt-oss-120b`, Round-2 repair via `DeepSeek-V4-Pro-0813`) and verified on a 20-GPU **Modal L40S** fleet.
2. **Stage 2 — Execution & Speedup Reinforcement Learning (Halo Offline GRPO, `loss_type: dapo`, `kl_beta: 0.04`):**
   Trained on 1,350 on-policy Stage-1 rollouts (`182` non-degenerate groups) scored deterministically on live Modal GPUs for Triton JIT compilation, anti-cheat AST/runtime verification, 3-shape numerical parity (`torch.testing.assert_close`, including non-power-of-2 tail shapes), and CUDA-event median latency speedup (`best_completion_emphasis: 1.5`).

## Held-Out Benchmark (`GlimmerKernelBench`, 0% Overlap)

Evaluated across 60 held-out tasks (`30` unseen in-distribution compositions + `30` out-of-distribution tasks from **6 completely unseen kernel archetypes**: centered post-residual-pre-norm, GroupNorm+act, MoE Top-2 softmax router, Huber/Focal loss, causal gated linear recurrence scan, and cosine similarity with temperature/margin) plus a 50-item GSM8K general-capability check (`reasoning_effort="low"`, `seeds 42, 100, 2026`):

*(Final 3-seed mean ± std table populated immediately upon completion of seeds 100 & 2026.)*

## Usage

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

model_id = "<HF_REPO_ID>"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="cuda"
)
```

## Competition & Attribution

- **Competition:** White Circle Halo Competition (`ft-meta` track, `partner_tracks: [modal, nebius, lovable]`)
- **Base model:** `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Framework:** [White Circle Halo](https://github.com/whitecircle/halo)
- **Team lead:** `@Arshgill01`
