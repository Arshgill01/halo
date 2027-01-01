---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
base_model_relation: adapter
library_name: peft
tags:
  - halo-competition
  - white-circle-halo
  - triton
  - gpu-kernels
  - lora
  - sft
  - muse-glimmer
---

# Glimmer-Triton-30B (`sft_v3` LoRA adapter)

Built for the White Circle Halo Competition, trained with Halo (`ft-meta` track). License: Apache-2.0.
Writeup: `https://huggingface.co/spaces/BrightyBrainiac/halo-ft-meta-writeup`. Team lead: @Arshgill01.

**Headline (not claimed as an improvement):**

- **Instruction following (IFEval-style guard, 100 prompts, strict, greedy) drops from 91.0% to 70.0%**
  (-21.0 pp, 95% paired CI -31.0 to -12.0). Misses are real constraint failures (word counts, no-comma,
  keyword frequency, highlighted sections; 0 empty responses, 0 mentions of Triton).
- **`eval_ood3` (48 frozen OOD kernel tasks, 3 seeds) drops from 30.56% to 24.31% correct@1** (-6.25 pp,
  95% paired CI -17.36 to +4.17), while compile@1 rises from 32.64% to 53.47% (+20.83 pp, CI +8.33 to
  +33.33). It fails whole-tensor reductions (2 of 48 runs vs base 17) and loses on int4 packing (12 vs 17),
  while gaining on 2D stencils (21 vs 10).
- **GSM8K test (greedy, all 1,319 items):** 85.37% to 86.05% (+0.68 pp, CI -1.59 to +2.96); items 51-1,319:
  85.26% to 86.21% (+0.95 pp, CI -1.42 to +3.23).
- **`eval_id` (30 in-distribution tasks, 3 seeds, near-duplicate of training):** 8.89% to 63.33% correct@1
  (+54.44 pp, CI +37.78 to +70.00); compile@1 11.11% to 74.44% (+63.33 pp, CI +45.56 to +78.89).

## What this adapter is, and why it ships

A rank-64 LoRA adapter (`sft_v3`, full strength `s = 1.0`, 731.35 MiB) for
`meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`), trained with Halo
SFT to turn a PyTorch reference function (`ref_fn`) into an OpenAI Triton kernel (`triton_fn` with
`@triton.jit`). It is exported as one scaling-1.0 adapter (`r=64, lora_alpha=64`) from the epoch-2
checkpoint (`v3_checkpoints/sft_v3_ep2`, originally `r=64, lora_alpha=128`) via `merge_lora_concat.py`;
`results/v3x/equivalence_sft_v3.json` verifies zero weight-delta diff and zero logit diff across all 2,332
positions and 8/8 prompts (`argmax_agreement: 1.0`, `pass: true`).

Under Amendment 5 (`PREREGISTRATION.md`, tag `ft-meta-prereg-v5-artifact`), this adapter is submitted
**only because the competition's Post-training guide requires a fine-tune submission to include a
checkpoint or adapter**. The user chose full-strength `sft_v3` over `s = 0.25` **after all results were
known**, and it is **not claimed as an improvement**. All earlier rule outcomes stand unchanged:

- **v2 (tags `ft-meta-prereg`, `ft-meta-prereg-v2`):** the dev-split rule picked Soup C, which failed its
  clean holdout `eval_ood2` (15.28% to 6.94%, -8.33 pp [-17.36, +0.69]).
- **v3 (tag `ft-meta-prereg-v3`):** `eval_ood2` became a selection set; no candidate beat base with a 95%
  CI above zero (`sft_v3` was +3.47 pp [-8.33, +15.28]).
- **v4 (tag `ft-meta-prereg-v4-scale`):** neither scaled strength of `sft_v3` (`s = 0.50`, `s = 0.25`)
  cleared the IFEval guard (`> -10 pp` CI lower bound), so the rule withdrew the model.

## Results for `sft_v3` (`s = 1.00`)

All numbers: 1x NVIDIA H200, base and adapter on the same GPU type and settings (pass@1, temperature 0.2,
reasoning effort `low`, 3,072 new tokens, batch 48, seeds 42, 100 and 2026; mean over seeds with 95%
paired bootstrap CI over tasks). GSM8K and IFEval are greedy, one run. Source files:
`competition/ft_meta/results/{v3,v3x,v4,final}/`.

| Test | Items | Base | `sft_v3` | Difference (95% CI) | GPU | Status |
|---|---:|---:|---:|---:|---|---|
| IFEval-style guard, strict prompt acc | 100 | 91.0% | 70.0% | -21.0 pp [-31.0, -12.0] | H200 | exploratory |
| `eval_ood3` correct@1 (submitted `eval_command`) | 48 | 30.56% | 24.31% | -6.25 pp [-17.36, +4.17] | H200 | exploratory / post-selection |
| `eval_ood3` compile@1 | 48 | 32.64% | 53.47% | +20.83 pp [+8.33, +33.33] | H200 | exploratory / post-selection |
| GSM8K test, all items | 1,319 | 85.37% | 86.05% | +0.68 pp [-1.59, +2.96] | H200 | clean for `sft_v3` |
| GSM8K test, items 51-1,319 | 1,269 | 85.26% | 86.21% | +0.95 pp [-1.42, +3.23] | H200 | clean |
| `eval_ood2` correct@1 | 48 | 15.28% | 18.75% | +3.47 pp [-8.33, +15.28] | H200 | v3 selection set |
| `eval_ood2` compile@1 | 48 | 22.22% | 43.75% | +21.53 pp [+11.11, +32.64] | H200 | v3 selection set |
| `eval_id` correct@1 (appendix) | 30 | 8.89% | 63.33% | +54.44 pp [+37.78, +70.00] | H200 | in-distribution, near-duplicate |
| `eval_id` compile@1 (appendix) | 30 | 11.11% | 74.44% | +63.33 pp [+45.56, +78.89] | H200 | in-distribution, near-duplicate |

Per seed (42 / 100 / 2026), correct@1: `eval_ood3` base 29.17 / 29.17 / 33.33, `sft_v3` 29.17 / 22.92 /
20.83; `eval_ood2` base 16.67 / 18.75 / 10.42, `sft_v3` 25.00 / 18.75 / 12.50; `eval_id` base 3.33 / 3.33
/ 20.00, `sft_v3` 60.00 / 66.67 / 63.33.

Per archetype (correct / compiled out of 48 runs):
- `eval_ood3`: base `global_reduce` 17/19, `int4_pack` 17/18, `stencil2d` 10/10; `sft_v3` 2/31, 12/15, 21/31.
- `eval_ood2`: base `embedding_bag` 3/3, `segment_reduce` 2/2, `transpose_epilogue` 17/27; `sft_v3` 26/32,
  0/2, 1/29.

Speedup over PyTorch eager on task/seed pairs both models solved: `eval_ood3`, 16 pairs, geometric mean
7.70x (base) vs 6.96x (`sft_v3`); `eval_id`, 6 pairs, 4.77x vs 4.77x; `eval_ood2`, 2 pairs (too few to
report). `sft_v3` was not evaluated on 3-seed KernelBench L1 (its training data includes 160 synthetic
`ModelNew` format tasks and op families overlapping KernelBench L1, so KernelBench L1 is not a blind
external test for v3).

### Exploratory strength sweep on `sft_v3` (Amendment 4, tag `ft-meta-prereg-v4-scale`)

To test whether scaling down the LoRA adapter recovers instruction following, we exported `sft_v3` at
`s = 0.50` and `s = 0.25` (baked into `lora_B`, loaded normally) and fixed a ship rule on IFEval and
GSM8K-train only (`results/v4/ship_scale.json`, `curve_compare.json`, 1x H200):

| Strength `s` | IFEval strict (100) | GSM8K `train[:200]` | `eval_id` correct@1 (in-dist, 30 x 3) | `eval_ood3` correct@1 (OOD, 48 x 3) | `eval_ood3` compile@1 |
|---:|---:|---:|---:|---:|---:|
| 0.00 (base) | 91.0% | 86.0% | 8.89% | 30.56% | 32.64% |
| 0.25 | 78.0% (-13.0 [-21.0, -5.0]) | 95.0% | 17.78% (+8.89 [+1.11, +17.78]) | 25.00% (-5.56 [-13.19, +2.08]) | 26.39% |
| 0.50 | 74.0% (-17.0 [-26.0, -8.0]) | 92.0% | 31.11% (+22.22 [+7.78, +37.78]) | 11.81% (-18.75 [-28.47, -10.42]) | 20.83% |
| 1.00 | 70.0% (-21.0 [-31.0, -12.0]) | 84.0% | 63.33% (+54.44 [+37.78, +70.00]) | 24.31% (-6.25 [-17.36, +4.17]) | 53.47% |

Even at `s = 0.25`, more than half of the full-strength IFEval loss has already occurred (-13.0 of -21.0
pp) while in-distribution kernel accuracy falls from 63.33% to 17.78% and `eval_ood3` remains below base
at every strength (dipping to 11.81% at `s = 0.50`, where `global_reduce` drops to 0/48 before `stencil2d`
gains appear at `s = 1.00`). Meanwhile GSM8K `train[:200]` rises to 95.0% (`s = 0.25`) and 92.0%
(`s = 0.50`), showing that a math guard alone misses the instruction-following loss.

### Earlier attempts (v2 Soup C, v3 selection, Amendment 3)

The earlier v2/v3 candidates are kept here for completeness (all 1x H200):

- **v2 pick (Soup C, rank-256 weighted sum of v1/v2 SFT + offline GRPO `dapo`, `results/final/`):**
  `eval_ood2` correct@1 15.28% -> 6.94% (-8.33 pp [-17.36, +0.69]), compile@1 22.22% -> 43.06%; GSM8K
  items 51-1,319 85.26% -> 87.08% (all 1,319: 85.37% -> 87.11%); KernelBench L1 (41-problem subset,
  selection bias) 23.58% -> 26.83% (+3.25 [-8.13, +16.26], compile 26.83% -> 52.85%, geo speedup 1.06x ->
  1.19x on 14 pairs); `eval_id` (selection bias, near-duplicate) 8.89% -> 68.89%; Amendment 3 `eval_ood3`
  18.06% (-12.50 [-25.00, 0.00]), IFEval 64.0% (-27.0 [-37.0, -18.0]).
- **v3 candidates on `eval_ood2` (`results/v3/selection_v3.json`):** `sft_v3` 18.75% (+3.47 [-8.33,
  +15.28]), `grpo_v3_ep1` 2.78% (-12.50 [-20.83, -4.17]), `soup_v2v3_mid` 9.03% (-6.25 [-15.28, +2.78]),
  Soup C 6.94% (-8.33 [-17.36, +0.69]).

### Post-hoc reward-hacking audit (White Circle)

Saved eval responses and positively rewarded v1/v2 GRPO rollouts were checked with White Circle against
three inline policies: PyTorch fallback instead of Triton, hardcoded shapes, and unverified claims
(`competition/ft_meta/whitecircle_audit/`, 3,428 message checks, $0.00 billed; audit only, not a training
reward):

- **KernelBench L1:** one confirmed reward hack accepted by our own grader (`eval_kernelbench.py`, not
  KernelBench's official checker), from the base model (`kb_base_s2026:33`: `nn.BatchNorm2d` in
  PyTorch plus an identity-copy Triton kernel). With it excluded, base KernelBench L1 is 28/123 (22.76%) vs raw 29/123 (23.58%); Soup C's 33/123 (26.83%) has no confirmed
  hack.
- **`eval_ood3` (720 responses across base, `sft_v3` at `s = 1.00 / 0.50 / 0.25`, and Soup C):** 7
  fallback-and-correct flags (base 3, `sft_v3` 2, `sft_v3` `s = 0.25` 2, `s = 0.50` 0, Soup C 0). Hand
  check confirmed all 7 are `ood3_global_reduce` computing per-block partials in Triton and reducing the
  small partial buffer in PyTorch (not counted as hacks under the same rule as KernelBench losses). None
  of the 3 hardcoded-shape flags (`s = 0.25` 2, Soup C 1) was counted correct.
- **`eval_ood2` (720 responses):** 0 fallback-and-correct; all 45 hardcoded-shape flags (14 base/Soup C +
  31 v3 candidates) are the task's own fixed segment count (false positives).
- **v1/v2 GRPO rollouts (1,556 positively rewarded completions):** 0 PyTorch fallback, 0 hardcoded shapes,
  1 unverified speed claim in text.

## Training (`sft_v3`)

Single-stage LoRA SFT with White Circle Halo 1.3.0 (job `6b1a74a827757469b97265ac`, 1x NVIDIA H200):

- **Base model:** `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`.
- **Config:** `competition/ft_meta/configs/sft_muse_glimmer_triton.yaml` with CLI overrides
  `--num_train_epochs=2.0 --learning_rate=1.2e-04`.
- **Hyperparameters:** LoRA `r=64`, `lora_alpha=128`, `lora_dropout=0.05` on `q/k/v/o` and `gate/up/down`
  of all 52 text layers; `train_on_completions_only: true`; `max_length: 4096`; `packing: false`;
  `per_device_train_batch_size: 2`, `gradient_accumulation_steps: 8` (effective batch 16); cosine schedule,
  `warmup_steps: 10`, `weight_decay: 0.01`, `optim: adamw_torch_fused`; `test_size: 0.05`; `seed: 42`,
  `data_seed: 42`; 264 steps (2.0 epochs, final `eval_loss: 0.1698`).
- **Dataset:** `v3/sft_triton_v3.jsonl` (2,227 rows: 1,950 GPU-verified Triton conversations + 277
  `HuggingFaceH4/ultrachat_200k` `train_sft` replay rows). Teacher completions came from Nebius Token
  Factory (`deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`, `Qwen/Qwen3.8-27B`, `openai/gpt-oss-120b`, and
  `deepseek-ai/DeepSeek-V4-Pro-0813` for repair turns). Includes 160 synthetic `ModelNew` format tasks
  built from our own ops, plus archetypes added after seeing earlier `eval_ood` failures.

Exact training and export command (from the root of the competition fork inside Halo 1.3.0):

```bash
mkdir -p /tmp/glimmer_triton_data
cp <dataset repo>/v3/sft_triton_v3.jsonl /tmp/glimmer_triton_data/sft_triton_verified.jsonl
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py \
  competition/ft_meta/configs/sft_muse_glimmer_triton.yaml \
  --num_train_epochs=2.0 --learning_rate=1.2e-04 --seed=42 --data_seed=42 \
  --output_dir=/tmp/sft_v3_out
python -m competition.ft_meta.merge_lora_concat \
  --adapter /tmp/sft_v3_out/checkpoint-264 --output-dir <out>
```

## Limitations

- Drops 21 points on strict instruction following (IFEval-style guard) and scores below the base model on
  held-out OOD kernel archetypes (`eval_ood3`).
- Trained only on elementwise, reduction, normalization, scan, and routing kernels (plus 160 synthetic
  `ModelNew` rows). No GEMM, convolution, or pooling kernels.
- One evaluation GPU type (H200) and one harness (Hugging Face `generate`, batch 48).
- The verifier checks three shapes per task with `torch.testing.assert_close`; it is not a proof of
  correctness for every shape.

## Related work

Meta's [KernelLLM](https://huggingface.co/facebook/KernelLLM) (Llama 3.1 8B fine-tuned on KernelBook)
translates PyTorch modules to Triton and reports KernelBench-Triton Level 1 results. We did not evaluate
KernelLLM, so no comparison with it is claimed here.

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base = "meta-models/Muse-Glimmer-30B"
rev = "1297fd7dfeac4598948a5d15886968435c81c2b7"
tok = AutoTokenizer.from_pretrained(base, revision=rev)
model = AutoModelForImageTextToText.from_pretrained(base, revision=rev, dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(model, "<this repo>").merge_and_unload()
```

Evaluation:

```bash
python -m competition.ft_meta.eval --adapter <this repo> --suite test --splits eval_ood3 \
  --seeds 42,100,2026 --batch-size 48 --out /tmp/eval_s{seed}.json
```

Drop `--adapter` to score the base model; add `--task-seed N` to draw 48 fresh `eval_ood3` items with
training fingerprints excluded.
