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

GSM8K shows no regression (85.3% to 87.1% on the 1,269 items no choice touched). On KernelBench L1
(41 problems) the adapter moves from 23.6% to 26.8%, an interval that spans zero, and that number carries
selection bias. On our in-distribution set it rises from 8.9% to 68.9%, but that set is close to a copy of
training. The adapter learned the format and the training distribution; it did not learn to write kernels
with memory patterns it had not seen.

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
| GSM8K test items 51-1,319 | 1,269 | 85.26% | 87.08% | +1.81 pp [-0.55, +4.18] | H200 |
| GSM8K test, all | 1,319 | 85.37% | 87.11% | +1.74 pp [-0.61, +4.02] | H200 |
| KernelBench L1 correct@1 (41-problem subset; selection bias) | 41 | 23.58% | 26.83% | +3.25 pp [-8.13, +16.26] | H200 |
| KernelBench L1 compile@1 | 41 | 26.83% | 52.85% | +26.02 pp [+11.38, +40.65] | H200 |
| `eval_id` correct@1 (appendix; selection bias, near-duplicate) | 30 | 8.89% | 68.89% | +60.00 pp [+43.33, +75.56] | H200 |

Per-seed values, per-archetype counts and every model output are in the result files.

### What got worse, and why we think so

- `eval_ood2`, transpose archetype: base 17 of 48 runs correct, adapter 1 of 48, though the adapter's
  kernels compile (29 of 48). Training never asked for an output layout different from the input's.
- KernelBench L1, seed 2026: adapter 19.5% against base 26.8%. The other two seeds favour the adapter
  (31.7 and 29.3 against 22.0 and 22.0); the three-seed interval spans zero.
- Speedups are not a result here: on `eval_ood2` the two models solved the same task in the same seed
  once; on KernelBench L1, over the 14 pairs both solved, the geometric-mean speedup over PyTorch eager is
  1.06x (base) and 1.19x (adapter).
- What did not get worse: GSM8K, and compile rates, which rose on every test.

## A second attempt, and what it found

We made one more attempt and preregistered it first (tag `ft-meta-prereg-v3`): `eval_ood2` became a
selection set, the other three candidates were scored on it, and an adapter could ship only if its gain
over the base model had a 95% interval above zero. We froze a new holdout, `eval_ood3` (48 items: whole-tensor
reductions, 2D stencils, int4 packing), for whichever adapter cleared. None did:

| Candidate | `eval_ood2` correct@1 | vs base 15.28% [95% CI] |
|---|---:|---:|
| `sft_v3` | 18.75% | +3.47 pp [-8.33, +15.28] |
| `grpo_v3_ep1` | 2.78% | -12.50 pp [-20.83, -4.17] |
| Soup C | 6.94% | -8.33 pp [-17.36, +0.69] |
| `soup_v2v3_mid` | 9.03% | -6.25 pp [-15.28, +2.78] |

So `eval_ood3` was never run; it stays frozen for anyone who wants to test a better model. The pattern
across candidates: SFT on its own learned the embedding-bag gather well (26 of 48 runs against base's
3), offline GRPO on top lost most of that, and no candidate learned the transpose (0 or 1 of 48 against
base's 17).

## Exploratory checks before choosing what to publish

Outside the preregistered rule (tag `ft-meta-prereg-v3-explore`, committed before the run), we scored base,
`sft_v3` and Soup C on the frozen second holdout `eval_ood3`, on GSM8K and on a 100-prompt IFEval-style
instruction-following sample (one H200):

| Test | Base | `sft_v3` | Soup C |
|---|---:|---:|---:|
| `eval_ood3` correct@1 (48, 3 seeds) | 30.56% | 24.31% (-6.25 [-17.36, +4.17]) | 18.06% (-12.50 [-25.00, 0.00]) |
| IFEval-style strict prompt accuracy | 91.0% | 70.0% (-21.0 [-31.0, -12.0]) | 64.0% (-27.0 [-37.0, -18.0]) |
| GSM8K test, all 1,319 | 85.37% | 86.05% | 87.11% |

Both adapters keep GSM8K, and both are worse than the base model at following instructions and on new
kernel patterns.

### Exploratory strength sweep on `sft_v3` (Amendment 4)

To check whether reducing LoRA strength recovers instruction following, we exported `sft_v3` at strength
`s = 0.50` and `s = 0.25` (baked into `lora_B`, loaded normally) under a rule committed before scoring
(tag `ft-meta-prereg-v4-scale`): ship the largest strength whose IFEval 95% paired CI lower bound is above
-10 pp and whose GSM8K `train[:200]` accuracy is at least base - 5 pp; kernel evals are reported only and
never used to choose. All numbers are on one H200 (`results/v4/ship_scale.json` and `curve_compare.json`):

| Strength `s` | IFEval strict (100) | GSM8K `train[:200]` | `eval_id` correct@1 (in-dist, 30 x 3) | `eval_ood3` correct@1 (OOD, 48 x 3) | `eval_ood3` compile@1 |
|---:|---:|---:|---:|---:|---:|
| 0.00 (base) | 91.0% | 86.0% | 8.89% | 30.56% | 32.64% |
| 0.25 | 78.0% (-13.0 [-21.0, -5.0]) | 95.0% | 17.78% (+8.89 [+1.11, +17.78]) | 25.00% (-5.56 [-13.19, +2.08]) | 26.39% |
| 0.50 | 74.0% (-17.0 [-26.0, -8.0]) | 92.0% | 31.11% (+22.22 [+7.78, +37.78]) | 11.81% (-18.75 [-28.47, -10.42]) | 20.83% |
| 1.00 | 70.0% (-21.0 [-31.0, -12.0]) | 84.0% | 63.33% (+54.44 [+37.78, +70.00]) | 24.31% (-6.25 [-17.36, +4.17]) | 53.47% |

Neither `s = 0.50` nor `s = 0.25` passes the IFEval bound, so the rule withdraws the model (`none: model
withdrawn`). Even at `s = 0.25`, more than half of the full-strength IFEval loss has already occurred
(-13.0 of -21.0 pp, 0 empty responses, 0 Triton mentions) while in-distribution kernel accuracy falls from
63.33% to 17.78%. On `eval_ood3`, every strength stays below base, with a dip to 11.81% at `s = 0.50`
where whole-tensor reductions drop from 17/48 (base) to 0/48 before 2D stencil gains appear at `s = 1.00`
(21/48 vs base 10/48). GSM8K `train[:200]` rises at `s = 0.25` and `s = 0.50` (95.0%, 92.0% vs base
86.0%), showing that GSM8K alone misses the instruction-following degradation. [Decision on finalizing
withdrawal and what to publish: pending.]

## Auditing for reward hacking with White Circle

We sent every saved eval response and every positively rewarded GRPO rollout to White Circle with three
policies (PyTorch fallback instead of Triton, hardcoded shapes, unverified claims): 3,140 checks, $0.00.
Flags were checked by hand. Our own KernelBench grader (`eval_kernelbench.py`, not KernelBench's official
checker) had accepted one reward hack, from the base model:
`nn.BatchNorm2d` in PyTorch followed by an identity-copy Triton kernel "to satisfy the fused-kernel
requirement". None of the 1,556 rollouts that offline GRPO trained toward was flagged as a fallback or a
hardcoded shape. Every hardcoded-shape flag on `eval_ood2` turned out to be the task's own segment count, a
false positive. We used White Circle only to audit, not as a reward.

## Reproduce

```bash
python -m competition.ft_meta.eval --adapter <adapter repo> --suite test --splits eval_ood2 \
  --seeds 42,100,2026 --batch-size 48 --out /tmp/eval_s{seed}.json      # drop --adapter for the base model
python -m competition.ft_meta.eval --suite test --splits eval_ood3 ...  # the v3 holdout (scored exploratorily in Amendments 3-4)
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

| Platform | What ran there | Hours | Tokens / calls | Spend | Code |
|---|---|---:|---:|---:|---|
| Hugging Face Jobs | v2 and v3 training and rollouts; model selection and every evaluation reported here (1x H200) | H200 for this writeup's evals: [total from LEDGER.md]; training: TODO | | evals and selection: [total from LEDGER.md]; training: TODO | `competition/ft_meta/eval.py`, `results/*/` job scripts |
| Modal | v1 SFT and offline GRPO on B200, early evals (app `halo-ft-meta-train`); the L40S verifier fleet for teacher completions and GRPO rewards (app `halo-ft-meta-verifier`) | 6.7 B200 h, 6.1 L40S h | | $60.51 + $14.13 | `competition/ft_meta/modal_verifier.py` |
| Nebius Token Factory | every teacher completion and repair turn (DeepSeek-V4.1-Flash, Qwen3.8-27B, gpt-oss-120b, DeepSeek-V4-Pro) | | TODO | TODO | `competition/ft_meta/generate_data.py`, `generate_data_v3.py` |
| White Circle | post-hoc reward-hacking audit of eval responses and GRPO rollouts (not a training reward) | | 3,140 message checks, 3 policies | $0.00 | `competition/ft_meta/whitecircle_audit/` |

Modal figures are from `modal billing report`, Dec 1-12, for the ft-meta apps only.

Team lead: @Arshgill01
