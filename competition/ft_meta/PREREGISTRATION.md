# ft-meta: evaluation plan, fixed before the final evals

Committed on 2026-12-10, before any model was scored on the dev split or on `eval_ood2`. The App's record of
when it first saw this commit is the timestamp. Nothing below changes after the first dev-split result; a
change is a new commit that says what changed and why.

## What was wrong with the earlier numbers

- The v3 training archetypes were designed after reading which `eval_ood` archetypes failed
  (`v3_causal_prefix_scan` after `ood_gated_linear_recurrence`, among others). `eval_ood` is no longer a clean
  out-of-distribution set. It is still reported, labelled "informed the v3 data design".
- The v2 soups (A, B, C) were picked on the 60-task test set, KernelBench L1 and GSM8K test.
- v3 also added a `class ModelNew(nn.Module)` training slice (160 SFT tasks, our own ops in KernelBench's
  format) and archetypes whose op families overlap KernelBench L1 (argmax/argmin, instance-style norms,
  softplus/ELU, prefix scans). No KernelBench code is in training (`overlap_report.py`: highest 4-gram
  Jaccard of any L1 problem against any training item is 0.18), but KernelBench L1 is no longer a blind
  external test for the v3 models.
- Base numbers came from a B200 and trained-model numbers from an H200; GSM8K used 50 items.

## Overlap of each split with training

`python -m competition.ft_meta.overlap_report` against the four training task files (1,848 fingerprints):

| Split | Items | Exact match | Same template (constants differ) | Median nearest 4-gram Jaccard | Items with Jaccard >= 0.8 |
|---|---:|---:|---:|---:|---:|
| `eval_id` | 30 | 0 | 11 | 0.916 | 28 |
| `eval_ood` | 30 | 0 | 0 | 0.265 | 0 |
| `eval_ood2` | 24 | 0 | 0 | 0.133 | 0 |
| KernelBench L1 (41 ops) | 41 | 0 | 0 | 0.093 | 0 |
| `dev_id` (selection only) | 65 | 0 | 33 | 1.000 | 64 |

`eval_id` is held-out parameters of the training templates: by a near-duplicate check it is near-duplicate,
and it is reported as in-distribution only.

## Splits

- **Test suite** (`--suite test`, 84 tasks): `eval_id` (30) + `eval_ood` (30), unchanged from the canonical
  seed 202612, and `eval_ood2` (24, new).
- **`eval_ood2`**: 3 archetypes x 8 items, written after all training data was final and before any model
  saw them: `ood2_embedding_bag` (indirect row gathers with padding), `ood2_segment_reduce` (scatter-add into
  segments), `ood2_transpose_epilogue` (scale/shift/activation with the two innermost dims swapped). No
  training archetype uses these memory patterns. `check_ood2_solvable.py` runs a hand-written Triton solution
  for every item through the verifier, with no model. No model output on these items is read until the
  final eval. Frozen items: `data/eval_ood2_frozen.jsonl`.
- **Dev split** (`--suite dev`, 65 tasks): the 13 original archetypes x 5, held-out (eval_mode) parameters,
  seed 20261211, excluding every training and test fingerprint. It is used only to pick the model and is
  never reported as a result. The 4 v3 archetypes are left out: they have no held-out parameters, every
  dev item drawn from them repeats a v3 training template, and they would favour the v3 candidates over
  Soup C, which never trained on them. Like `eval_id`, the dev split repeats training templates, so it
  rewards fit to the training distribution and says nothing about out-of-distribution skill; no
  out-of-distribution set is used for selection, by design. Frozen items: `data/dev_split.jsonl`.
- **GSM8K**: `train[:200]` (greedy) is the regression guard during selection; the full `test` split (1,319,
  greedy) is the reported check.
- **Fresh items**: `--task-seed N` draws all three test splits again from the same generators. Items whose
  fingerprint matches a training task (`data/train_fingerprints.txt`) are redrawn.

## Selection (data/candidates.json)

Candidates: `sft_v3`, `grpo_v3_half`, `grpo_v3_ep1`, `soup_v3_damped` (SFT v3 + 0.5 x GRPO v3 ep1),
`soup_c_v2` (the earlier v2 pick), `soup_v2v3_mid` (half of `grpo_v3_ep1` + half of Soup C in weight space).
No candidate is added after the first dev result.

1. Score each candidate on the dev split (seed 42, temperature 0.2, reasoning effort low, 3,072 new tokens,
   pass@1) and on GSM8K `train[:200]`; score the base model on GSM8K `train[:200]`.
2. A candidate whose GSM8K-train accuracy is more than 5 points below the base model's is not eligible.
3. Pick the eligible candidate with the most dev items correct. Candidates within 2 items of the top are
   tied; among them the higher GSM8K-train accuracy wins, then the simpler candidate (earlier in the list).
4. If no candidate is eligible, stop and report; there is no fallback.

`python -m competition.ft_meta.summarize select` applies the rule to the result files.

## Final evals (run once, after the pick)

All on HF Jobs `h200` (1x H200), image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, base model
`meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7` and the picked model in the same
setup:

- Test suite, seeds 42, 100 and 2026, pass@1, batch 16.
- KernelBench L1 (41 non-GEMM/Conv/Pool ops), seeds 42, 100 and 2026, pass@1.
- GSM8K test, all 1,319 items, greedy (seed-independent, so one run per model).
- Reported: correct@1 and compile@1 per split as the 3-seed mean and standard deviation, and the
  difference with a 95% paired bootstrap interval over tasks (`summarize compare`). Speedup only over
  task/seed pairs that both models solved. Every split is reported, losses included.
- repair@2 is not part of the headline. If it is run, it is run on all three seeds for both models.
- KernelLLM (`facebook/KernelLLM`) is a reference point if the budget allows, on KernelBench L1 with its
  own prompt format; any number from it says which prompt it used.
