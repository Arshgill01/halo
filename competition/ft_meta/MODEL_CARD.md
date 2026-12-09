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

`Glimmer-Triton-30B` is a post-trained **Meta `Muse-Glimmer-30B`** specialist that compiles arbitrary PyTorch reference functions into fused, boundary-safe OpenAI Triton GPU kernels. It was trained end-to-end with **White Circle Halo** via a two-round SFT + Execution/Speedup Offline GRPO (`loss_type: dapo`) pipeline followed by weight-space LoRA model souping (`0.50 v1_SFT + 0.40 v1_GRPO + 0.50 v2_SFT + 0.25 v2_GRPO`) for zero general-capability regression:

1. **v1 Halo SFT + Offline GRPO (`dapo`):**
   - Stage 1 SFT (`LoRA r=64`, 2 epochs) on `885` GPU-verified Triton trajectories (`709` single-turn + `176` multi-turn compiler/profiler repair trajectories; median speedup `7.01×` on L40S) synthesized via **Nebius Token Factory** (`DeepSeek-V4.1-Flash-1017-fast`, `Qwen/Qwen3.8-27B`, `openai/gpt-oss-120b`, Round-2 repair via `DeepSeek-V4-Pro-0813`) and verified on a 20-container **Modal L40S** fleet.
   - Stage 2 Offline GRPO (`loss_type: dapo`, `kl_beta: 0.04`, `best_completion_emphasis: 1.5`, 1 epoch) on `182` non-degenerate GPU-scored rollout groups (`1,092` rollouts, `67.8%` correct, `10.34×` mean speedup).
2. **v2 Hard-Archetype Expansion + Replay SFT + Offline GRPO (`dapo`):**
   - Stage 1 v2 SFT (`1,388` rows: `1,211` deduplicated GPU-verified Triton trajectories + `177` `HuggingFaceH4/ultrachat_200k@train_sft` general replay rows, 0% eval/GSM8K overlap).
   - Stage 2 v2 Offline GRPO (`kl_beta: 0.06`, 1 epoch) on `239` non-degenerate GPU-scored rollout groups (`1,434` rollouts, `72.1%` correct, `9.33×` mean speedup).
3. **Final Model Soup (`merge_soup.py`):**
   - Linear weight-space merge of the four Halo LoRA adapters (`0.50 v1_SFT + 0.40 v1_GRPO + 0.50 v2_SFT + 0.25 v2_GRPO`) into a standalone BF16 checkpoint.

## Held-Out Benchmark Results (3-Seed Mean ± Std, `seeds 42, 100, 2026`, `reasoning_effort="low"`)

### 1. GlimmerKernelBench (60 held-out tasks: 30 `eval_id` + 30 `eval_ood` from 6 completely unseen archetypes, 0% train overlap) + GSM8K (50 items)

| Model / Stage | `compile@1` | **`pass@1`** (`ID` / `OOD`) | **`repair@2`** (`comp` / `ID` / `OOD`) | Geo. Speedup (`All` / `OOD`) | **GSM8K** |
|---|---:|---:|---:|---:|---:|
| **Base `Muse-Glimmer-30B`** | `16.11% ± 3.47%` | `13.33% ± 4.41%` (`17.8%` / `8.9%`) | `28.3%` (`20.0%` / `36.7%`, s42) | `4.78×` / `4.70×` | `88.0%` |
| **Stage 1: Halo SFT v1 (Ep 2)** | `66.11% ± 4.19%` | `47.78% ± 4.20%` (`50.0%` / `45.6%`) | — | `4.93×` / `6.12×` | `86.0%` |
| **Stage 2: Halo Offline GRPO v1** | `75.00% ± 1.67%` | `58.89% ± 0.96%` (`72.2%` / `45.6%`) | `63.3%` (`73.3%` / `53.3%`, s42) | `5.38×` / `7.06×` | `78.0%` |
| **`Glimmer-Triton-30B` (Final Soup)** | **`79.44% ± 1.93%`** | **`58.89% ± 0.96%`** (**`74.4%`** / `43.3%`) | **`62.78% ± 1.92%`** (`85.0%` / **`76.7%`** / `48.9%`) | **`5.43×` / `7.62×`** (`repair@2`) | **`88.00% ± 0.00%`** |

### 2. Zero-Shot External Stanford `KernelBench` Level 1 (41 unseen `class ModelNew(nn.Module)` non-GEMM/Conv/Pool ops, H200, Seed 42)

| Model | `compile@1` | **`correct@1`** | `fast_1.0x@1` | Geo. Speedup (correct) | `compile@2` | `correct@2` |
|---|---:|---:|---:|---:|---:|---:|
| **Base `Muse-Glimmer-30B`** | `26.83%` | `24.39%` (10/41) | `4.88%` (2/41) | `0.668×` | `41.46%` | `36.59%` (`0.604×`) |
| **`Glimmer-Triton-30B` (Final Soup)** | **`58.54%`** (+31.7 pp) | **`34.15%`** (+9.8 pp, 14/41) | **`9.76%`** (2.0× Base) | **`1.329×`** (2.0× Base) | **`60.98%`** | `34.15%` (`1.329×`) |

## Usage

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

model_id = "BrightyBrainiac/Glimmer-Triton-30B"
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
