---
title: Glimmer-Triton-30B
emoji: "🔧"
colorFrom: gray
colorTo: blue
sdk: static
pinned: false
---

# Glimmer-Triton-30B: what post-training Muse-Glimmer-30B to write Triton kernels did, and did not, do

White Circle Halo Competition, `ft-meta` track. Team lead: @Arshgill01.

DRAFT, not published. Every number below has a result file in `competition/ft_meta/results/` of the
public fork, and all of them come from one NVIDIA H200 with the base model and the adapter in the same job.

## Summary

We trained LoRA adapters for `meta-models/Muse-Glimmer-30B` with Halo to turn a PyTorch reference function
into an OpenAI Triton kernel, then picked one by a rule we committed before scoring any candidate. On
the only test set that played no part in any choice, 48 kernel tasks from three archetypes we wrote and
froze before any model saw them, **the adapter is worse than the base model**: correct@1 falls from
15.3% to 6.9% (difference -8.3 points, 95% CI -17.4 to +0.7, 3 seeds). It compiles twice as often (22% to
43%) but gets the numbers right less often, and it almost never solves the archetype that swaps the two
innermost dimensions, which the base model solves a third of the time.

[pending: KernelBench L1, GSM8K, eval_id one-line results]

## What we did

1. **Data.** Procedural tasks from 13 kernel archetypes (fused norms, activations, softmax variants,
   losses, optimizer steps, quantization, scans). Teacher models on Nebius Token Factory wrote Triton
   solutions; a GPU verifier kept only those that compiled, ran a `@triton.jit` kernel and matched the
   reference on three shapes, including a non-power-of-2 one. Failed attempts got the compiler or
   mismatch message back for a repair turn.
2. **Training with Halo**, two rounds: LoRA SFT (r=64) on the verified conversations, then offline GRPO
   (`loss_type: dapo`) on 6 rollouts per prompt from the SFT model, scored by the same verifier. Round 2
   added harder archetypes and 177 UltraChat replay rows.
3. **Soup.** The four adapters added with weights 0.50 / 0.40 / 0.50 / 0.25, stored as one rank-256 LoRA.
   A third round (v3) trained candidates that were not picked.

## How we kept the evaluation honest, late

An earlier pass at this project reported a +45.6 point gain on our own 60-task benchmark. A review found
that it could not stand: the v3 training archetypes were designed after looking at which "OOD" test
archetypes failed, the soups were picked on the test set, base and trained models were measured on
different GPUs, and GSM8K used 50 items. We threw those numbers out and, on 2026-12-10, before scoring
anything again, committed (`PREREGISTRATION.md`, tags `ft-meta-prereg` and `ft-meta-prereg-v2`):

- a new OOD set (`eval_ood2`, 48 items) for memory patterns no training archetype uses (row gathers,
  segment scatter-adds, inner-dim transposes), with a hand-written Triton solution for every item to
  prove each is solvable;
- a dev split for choosing the model, and the rule: most dev items correct, with a GSM8K-train guard;
- the test order, every split reported, and paired bootstrap intervals over tasks.

An overlap check found that our in-distribution test (`eval_id`) is close to a copy of training: 11 of 30
items share a training template once constants are removed. It is reported in an appendix only.

The rule picked Soup C, on a tie-break (68 of 95 dev items against 70 for a v2/v3 mix; Soup C had the
higher GSM8K-train accuracy). A third candidate, `sft_v3`, had the best score on the dev split's OOD part.
We kept the rule's pick. Soup C's weights had been chosen by the earlier pass on a set that held
`eval_id`, KernelBench L1 seed 42 and GSM8K test items 1-50, so those numbers carry selection bias.

## Results

| Test | Items | Base | Adapter | Difference (95% CI) | GPU |
|---|---:|---:|---:|---:|---|
| `eval_ood2` correct@1 (headline) | 48 | 15.28% | 6.94% | -8.33 pp [-17.36, +0.69] | H200 |
| `eval_ood2` compile@1 | 48 | 22.22% | 43.06% | +20.83 pp [+9.03, +32.64] | H200 |
| GSM8K test items 51-1,319 | 1,269 | pending | pending | pending | H200 |
| GSM8K test, all | 1,319 | pending | pending | pending | H200 |
| KernelBench L1 correct@1 (41-problem subset; selection bias) | 41 | pending | pending | pending | H200 |
| `eval_id` correct@1 (appendix; selection bias, near-duplicate) | 30 | pending | pending | pending | H200 |

Per-seed values, per-archetype counts and every model output are in the result files.

### What got worse, and why we think so

- `eval_ood2`, transpose archetype: base 17 of 48 runs correct, adapter 1 of 48, though the adapter's
  kernels compile (29 of 48). Training never asked for an output layout different from the input's.
- [pending: GSM8K, KernelBench]

## Reproduce

```bash
python -m competition.ft_meta.eval --adapter <adapter repo> --suite test --splits eval_ood2 \
  --seeds 42,100,2026 --batch-size 48 --out /tmp/eval_s{seed}.json      # drop --adapter for the base model
python -m competition.ft_meta.eval_kernelbench --adapter <adapter repo> --seeds 42,100,2026 \
  --repair-turns 0 --batch-size 48 --out /tmp/kb_s{seed}.json
python -m competition.ft_meta.eval --adapter <adapter repo> --suite none --gsm8k-n -1 --gsm8k-batch-size 100 \
  --out /tmp/gsm8k.json
python -m competition.ft_meta.summarize compare --kind gkb --a <base files> --b <adapter files>
```

`--task-seed N` draws fresh items from the same generators and redraws any that match a training task.

## Third-party materials

- Base model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7` (Apache-2.0).
- Teachers, via Nebius Token Factory: `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`, `Qwen/Qwen3.8-27B`,
  `openai/gpt-oss-120b`, `deepseek-ai/DeepSeek-V4-Pro-0813`.
- `HuggingFaceH4/ultrachat_200k` (`train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`), 177 rows.
- Evaluation only: `ScalingIntelligence/KernelBench` level 1 (41 problems: matrix multiplication, pooling
  and convolution left out by a rule fixed before the first result), `openai/gsm8k` test.
- Framework: White Circle Halo 1.3.0.

## Related work

Meta's KernelLLM (`facebook/KernelLLM`, Llama 3.1 8B fine-tuned on KernelBook) translates PyTorch modules to
Triton and reports KernelBench-Triton Level 1 results. We did not evaluate it, for budget, so we make no
comparison with it.

## Platforms used

[pending, needs the team lead's figures: what ran where and what it cost]

- **Modal**: [v1 SFT/GRPO training on B200, the L40S verification fleet, early evals; metered cost]
- **Nebius Token Factory**: teacher completions and repair turns; [token counts and cost]
- **Hugging Face Jobs**: v2/v3 training, rollouts, and every evaluation reported here (H200); [cost]

Team lead: @Arshgill01
