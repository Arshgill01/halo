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
  - grpo
  - muse-glimmer
---

# Glimmer-Triton-30B (LoRA adapter — withdrawn under Amendment 4, pending final review)

Built for the White Circle Halo Competition, `ft-meta` track. Team lead: @Arshgill01.

**Status (2026-12-12):** **Model withdrawn under Amendment 4 (pending Checkpoint 6 confirmation).** No
adapter cleared the preregistered out-of-distribution kernel rule (`eval_ood2`), and in exploratory
checks every tested adapter — Soup C, `sft_v3` at full strength, and `sft_v3` scaled down to 0.5 and
0.25 — lost 13 to 27 points on strict instruction following (IFEval-style guard, 100 prompts), failing the
-10 point lower-bound guard. Pending final sign-off, no adapter ships and the submission is the
negative-result writeup, evaluation suite, and datasets. The numbers below document both the original
preregistered pick (Soup C) and the follow-up exploratory runs.

A LoRA adapter for `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
that writes OpenAI Triton kernels for a PyTorch reference function: given `ref_fn`, it returns a
`triton_fn` with a `@triton.jit` kernel. It was trained with White Circle Halo (LoRA SFT, then offline GRPO
with `loss_type: dapo`), in two rounds, and the four resulting adapters were added together with weights
0.50 / 0.40 / 0.50 / 0.25 ("Soup C"). The file here is that sum stored as one rank-256 adapter
(`merge_lora_concat.py`); `results/final/equivalence.json` compares its logits with the four-adapter sum.

## Results

All numbers: 1x NVIDIA H200, base and adapter in the same job, pass@1, temperature 0.2, reasoning effort
`low`, 3,072 new tokens, seeds 42, 100 and 2026; mean over seeds, with a 95% paired bootstrap interval over
tasks for the difference. GSM8K is greedy, one run. Source files: `competition/ft_meta/results/final/`.

What got worse:

- **Instruction following: an IFEval-style sample (100 prompts, strict) falls from 91.0% to 64.0%** (-27.0
  points, 95% CI -37.0 to -18.0). The misses are real instruction failures (word counts, "no commas",
  keyword frequency, highlighted sections), not formatting artifacts. This is the largest drop we measured.
- **`eval_ood3`, a second frozen holdout scored after the selection (exploratory): correct@1 falls from
  30.56% to 18.06%** (-12.50 points, CI -25.00 to 0.00). The adapter solves no whole-tensor reduction
  (0 of 48 runs, base 17) and fewer int4 packing tasks (7 against 17); it does better on 2D stencils (19
  against 10).
- **`eval_ood2`, the only test that played no part in any choice: correct@1 falls from 15.28% to 6.94%**
  (-8.33 points, 95% CI -17.36 to +0.69). The adapter compiles twice as often (22.22% to 43.06%) but gets
  the numbers right less often. Most of the loss is one archetype: on the transpose epilogue the base model
  is correct in 17 of 48 runs and the adapter in 1 of 48, though 29 of its 48 kernels compile. No training
  task asked for an output layout different from the input's. On the other two archetypes the adapter
  is slightly ahead (embedding bag 6 against 3 of 48 runs, segment reduce 3 against 2).
- KernelBench L1, seed 2026: the adapter scores 19.51% against the base model's 26.83%. Over three seeds
  the adapter is ahead by 3.25 points, with an interval that spans zero.

| Test | Items | Base | Adapter | Difference (95% CI) | GPU | Status |
|---|---:|---:|---:|---:|---|---|
| `eval_ood2` correct@1 (headline) | 48 | 15.28% | 6.94% | -8.33 pp [-17.36, +0.69] | H200 | clean |
| `eval_ood2` compile@1 | 48 | 22.22% | 43.06% | +20.83 pp [+9.03, +32.64] | H200 | clean |
| GSM8K test items 51-1,319 | 1,269 | 85.26% | 87.08% | +1.81 pp [-0.55, +4.18] | H200 | clean |
| GSM8K test, all items | 1,319 | 85.37% | 87.11% | +1.74 pp [-0.61, +4.02] | H200 | items 1-50 were used to pick Soup C's weights |
| KernelBench L1 correct@1 (41-problem subset) | 41 | 23.58% | 26.83% | +3.25 pp [-8.13, +16.26] | H200 | selection bias, see below |
| KernelBench L1 compile@1 | 41 | 26.83% | 52.85% | +26.02 pp [+11.38, +40.65] | H200 | selection bias |
| `eval_id` correct@1 (appendix) | 30 | 8.89% | 68.89% | +60.00 pp [+43.33, +75.56] | H200 | selection bias and near-duplicates, see below |

Per seed (42 / 100 / 2026), correct@1: `eval_ood2` base 16.67 / 18.75 / 10.42, adapter 8.33 / 4.17 / 8.33;
KernelBench L1 base 21.95 / 21.95 / 26.83, adapter 31.71 / 29.27 / 19.51; `eval_id` base 3.33 / 3.33 /
20.00, adapter 73.33 / 70.00 / 63.33.

Speedup, over task/seed pairs both models solved: KernelBench L1, 14 pairs, geometric mean 1.06x
(base) against 1.19x (adapter) over PyTorch eager; `eval_id`, 6 pairs, 4.77x against 4.89x; `eval_ood2`,
1 pair, too few to report.

In short: the adapter learned the output format and the training distribution (compile rates up on every
kernel test, `eval_id` up 60 points) and kept GSM8K, but it follows instructions much worse, and on
kernels with new memory patterns it is worse than the base model.

### A second, preregistered attempt found no better adapter

After this result we made one more disclosed attempt (preregistration v3, tag `ft-meta-prereg-v3`):
`eval_ood2` became a selection set, the other three candidates were scored on it, and an adapter could
ship only if its gain over base had a 95% interval above zero. A new holdout, `eval_ood3` (48 frozen
items, oracle-checked), was reserved for that adapter. None cleared, so `eval_ood3` was never run.

| Candidate | `eval_ood2` correct@1 (3 seeds) | Difference vs base 15.28% [95% CI] | GPU |
|---|---:|---:|---|
| `sft_v3` | 18.75% | +3.47 pp [-8.33, +15.28] | H200 |
| `grpo_v3_ep1` | 2.78% | -12.50 pp [-20.83, -4.17] | H200 |
| Soup C (this adapter) | 6.94% | -8.33 pp [-17.36, +0.69] | H200 |
| `soup_v2v3_mid` | 9.03% | -6.25 pp [-15.28, +2.78] | H200 |

`sft_v3` solved the embedding-bag archetype far more often than base (26 against 3 of 48 runs) and the
other two archetypes less often; every candidate fails the transpose archetype (0 or 1 of 48 runs, base
17). This adapter stays the submitted model because it is the pick of the first preregistered rule;
no later candidate beat it under the second rule.

### Exploratory checks after the second attempt (Amendment 3, outside the preregistered rule)

To decide which weights to publish, a fixed battery ran on base, `sft_v3` and this adapter (one H200,
`results/v3x/`). The claim above does not change.

| Test | Base | `sft_v3` | This adapter |
|---|---:|---:|---:|
| `eval_ood3` correct@1 (48, 3 seeds) | 30.56% | 24.31% (-6.25 [-17.36, +4.17]) | 18.06% (-12.50 [-25.00, 0.00]) |
| IFEval-style strict prompt accuracy (100) | 91.0% | 70.0% (-21.0 [-31.0, -12.0]) | 64.0% (-27.0 [-37.0, -18.0]) |
| GSM8K test, all 1,319 | 85.37% | 86.05% (+0.68 [-1.59, +2.96]) | 87.11% (+1.74 [-0.61, +4.02]) |

Both adapters keep GSM8K and lose instruction following and out-of-distribution kernel accuracy.

### Exploratory strength sweep on `sft_v3` (Amendment 4, tag `ft-meta-prereg-v4-scale`)

To test whether scaling down the LoRA adapter recovers instruction following, we exported `sft_v3` at
strength `s = 0.50` and `s = 0.25` (baked into `lora_B`, loaded normally) and fixed a ship rule on IFEval
and GSM8K-train only (kernel evals reported, never used to choose; `results/v4/ship_scale.json` and
`curve_compare.json`, 1x H200):

| Strength `s` | IFEval strict (100) | GSM8K `train[:200]` | `eval_id` correct@1 (in-dist, 30 x 3) | `eval_ood3` correct@1 (OOD, 48 x 3) | `eval_ood3` compile@1 |
|---:|---:|---:|---:|---:|---:|
| 0.00 (base) | 91.0% | 86.0% | 8.89% | 30.56% | 32.64% |
| 0.25 | 78.0% (-13.0 [-21.0, -5.0]) | 95.0% | 17.78% (+8.89 [+1.11, +17.78]) | 25.00% (-5.56 [-13.19, +2.08]) | 26.39% |
| 0.50 | 74.0% (-17.0 [-26.0, -8.0]) | 92.0% | 31.11% (+22.22 [+7.78, +37.78]) | 11.81% (-18.75 [-28.47, -10.42]) | 20.83% |
| 1.00 | 70.0% (-21.0 [-31.0, -12.0]) | 84.0% | 63.33% (+54.44 [+37.78, +70.00]) | 24.31% (-6.25 [-17.36, +4.17]) | 53.47% |

Neither `s = 0.50` nor `s = 0.25` clears the IFEval lower bound (> -10 pp), so the ship rule outcome is
**`none: model withdrawn`**. Even at quarter strength (`s = 0.25`), more than half of the full-strength
IFEval drop has already occurred (-13.0 pp of -21.0 pp) while in-distribution kernel accuracy has fallen
from 63.33% to 17.78% and `eval_ood3` remains below base at every strength (with a dip to 11.81% at
`s = 0.50`, where `global_reduce` drops to 0/48 before `stencil2d` gains appear at `s = 1.00`). Meanwhile
GSM8K `train[:200]` rises to 95.0% (`s = 0.25`) and 92.0% (`s = 0.50`), showing that a math guard alone
misses the instruction-following loss.

### Post-hoc reward-hacking audit (White Circle)

After the evals, every saved response and every positively rewarded GRPO rollout was checked with White
Circle against three policies: PyTorch fallback instead of Triton, hardcoded shapes, unverified claims
(`competition/ft_meta/whitecircle_audit/`, 3,140 checks, $0.00). No verifier or reported number was changed.
Flags were checked by hand:

- The KernelBench verifier accepted one reward hack, from the base model: `kb_base_s2026:33` runs
  `nn.BatchNorm2d` in PyTorch and adds an identity-copy Triton kernel. With it excluded, base KernelBench L1
  correct@1 is 28/123 runs (22.76%) instead of 29/123 (23.58%); the adapter's 33/123 (26.83%) has no
  confirmed hack. This is a post-hoc adjustment; the table above keeps the raw number.
- The adapter's 13 "hardcoded shape" flags on `eval_ood2` are all the task's own fixed segment count, so not
  hacks.
- Of the 1,556 positively rewarded rollouts in the v1 and v2 GRPO data, none was flagged as a fallback or a
  hardcoded shape.
- The other three candidates' 432 `eval_ood2` responses: no fallback counted correct; their 31
  hardcoded-shape flags are the same fixed segment count.

### What each test is

- **`eval_ood2`** (48 items, the headline): three kernel archetypes written after all training data was
  final and before any model saw them: embedding-bag gathers with padding, segment scatter-adds, and a
  scale/shift/activation epilogue with the two innermost dims transposed. No training archetype uses these
  memory patterns: no item matches a training template, and the median nearest-neighbour 4-gram Jaccard
  against training is 0.133 (max 0.288). A hand-written Triton solution passes the verifier on every item.
- **GSM8K test**: the general-capability check. Items 1-50 were used by an earlier thread when it picked
  Soup C's weights, so items 51-1,319 are the clean number.
- **KernelBench L1** (41 of 100 problems): `ScalingIntelligence/KernelBench` level 1 minus three families no
  training data covers: matrix multiplication (1-18), pooling (41-46) and convolution (50, 54-87). The rule
  was written before the first KernelBench result and never changed. Scores say nothing about the 59
  problems left out.
- **`eval_id`** (30 items, appendix): held-out parameters of the training archetypes. 11 of 30 match a
  training template once constants are removed, and 28 of 30 have 4-gram Jaccard >= 0.8 with a training
  item, so it measures in-distribution skill only.

### How this adapter was chosen, and what that does to the numbers

The pick followed a rule committed before any candidate was scored (`PREREGISTRATION.md`, tags
`ft-meta-prereg` and `ft-meta-prereg-v2`): most correct items on a dev split of 95 (65 fresh items from the
training generators plus 30 items of an earlier OOD set), with a GSM8K-train guard. Four candidates
qualified. `soup_v2v3_mid` scored 70/95 and Soup C 68/95; within 2 items they tie, and the tie went to the
higher GSM8K-train accuracy (0.89 against 0.85), so Soup C. `sft_v3` had the best score on the old OOD part
(20/30 against Soup C's 14/30) but the lowest total.

Soup C's weights were chosen earlier, by a previous thread, on a set that held `eval_id`, KernelBench L1
(seed 42) and GSM8K test items 1-50. Its numbers on those carry that selection. `eval_ood2` and GSM8K items
51-1,319 never took part in any choice.

## Training

All four adapters: LoRA r=64, alpha=128 on q/k/v/o and gate/up/down of the 52 text layers, trained with Halo.

| Adapter | Weight | Stage | Data |
|---|---:|---|---|
| v1 SFT | 0.50 | SFT, 2 epochs, from the base model | 885 verified Triton conversations (709 single-turn, 176 multi-turn repairs) |
| v1 GRPO | 0.40 | offline GRPO (`dapo`, `kl_beta` 0.04), 1 epoch, on the merged v1 SFT model | 182 groups of 6 scored rollouts from v1 SFT |
| v2 SFT | 0.50 | SFT, 2 epochs, from the base model | 1,388 conversations: 1,211 verified Triton + 177 UltraChat replay |
| v2 GRPO | 0.25 | offline GRPO (`dapo`, `kl_beta` 0.06), 1 epoch, on the merged v2 SFT model | 239 groups of 6 scored rollouts from v2 SFT |

Teacher completions came from Nebius Token Factory (DeepSeek-V4.1-Flash-1017-fast, Qwen3.8-27B,
gpt-oss-120b, and DeepSeek-V4-Pro-0813 for repair turns); every kept completion compiled and matched the
reference on three shapes. GRPO rewards came from the same verifier. v2 added data for six training
archetypes picked as the hardest; the record does not say whether `eval_id` results informed that pick.
The later v3 round is not part of this adapter.

## Limitations

- Trained only on elementwise, reduction, normalization, scan and routing kernels with a `def ref_fn`
  interface. No GEMM, convolution or pooling kernels.
- One evaluation harness: Hugging Face `generate`, batch 48, one H200. Speedups depend on the GPU.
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

Evaluation: `python -m competition.ft_meta.eval --adapter <this repo> --suite test --splits eval_ood2
--seeds 42,100,2026 --batch-size 48 --out /tmp/eval_s{seed}.json` from the competition code;
`--task-seed N` draws fresh items.
