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

# Glimmer-Triton-30B (LoRA adapter)

Built for the White Circle Halo Competition, `ft-meta` track. Team lead: @Arshgill01.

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

What got worse: [pending: filled from the final evals, worst first]

| Test | Items | Base | Adapter | Difference (95% CI) | Status |
|---|---:|---:|---:|---:|---|
| `eval_ood2` correct@1 (headline) | 48 | pending | pending | pending | clean |
| `eval_ood2` compile@1 | 48 | pending | pending | pending | clean |
| GSM8K test items 51-1,319 | 1,269 | pending | pending | pending | clean |
| GSM8K test, all items | 1,319 | pending | pending | pending | items 1-50 were used to pick Soup C's weights |
| KernelBench L1 correct@1 (41-op subset) | 41 | pending | pending | pending | selection bias, see below |
| `eval_id` correct@1 (appendix) | 30 | pending | pending | pending | selection bias and near-duplicates, see below |

Speedups are reported only over task/seed pairs that both models solved: pending.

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
