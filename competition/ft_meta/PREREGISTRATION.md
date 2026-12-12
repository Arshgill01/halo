# ft-meta: evaluation plan, fixed before the final evals

## Amendment 5 (2026-12-12): submitted artifact decision (`ft-meta-prereg-v5-artifact`)

**Why.** Amendment 4's rule returned `none: model withdrawn` because neither `s = 0.50` nor `s = 0.25`
cleared the IFEval instruction-following guard (`> -10 pp` lower bound). However, the competition's
Post-training guide lists "The checkpoint or adapter" as a required part of a fine-tune submission, so
withdrawing the model would leave the submission incomplete.

1. **Submitted artifact:** full-strength `sft_v3` (`s = 1.0`, exported single LoRA adapter from
   `v3_checkpoints/sft_v3_ep2`, verified identical to the source checkpoint in
   `results/v3x/equivalence_sft_v3.json`). The user chose full-strength `sft_v3` over `s = 0.25` **after
   all results were known**.
2. **Claim:** `sft_v3` is **not claimed as an improvement**. The cards and manifest lead with its drops
   on strict instruction following (IFEval-style guard: 91.0% -> 70.0%, -21.0 pp [-31.0, -12.0]) and on
   `eval_ood3` (30.56% -> 24.31%, -6.25 pp [-17.36, +4.17]), followed by GSM8K test (85.37% -> 86.05%) and
   in-distribution `eval_id` (8.89% -> 63.33%, near-duplicate of training).
3. **Earlier rule outcomes stand unchanged:**
   - v2 (tags `ft-meta-prereg`, `ft-meta-prereg-v2`): Soup C failed its clean holdout `eval_ood2`
     (15.28% -> 6.94%, -8.33 pp [-17.36, +0.69]);
   - v3 (tag `ft-meta-prereg-v3`): no candidate cleared `eval_ood2` with a 95% CI above zero;
   - v4 (tag `ft-meta-prereg-v4-scale`): neither scaled strength of `sft_v3` cleared the IFEval guard, and
     the rule withdrew the model.
4. **`eval_command`** points at `sft_v3` scored on `eval_ood3` (3 seeds 42/100/2026; `--task-seed N` for
   fresh items). Because `sft_v3` was chosen after seeing `eval_ood3`, those numbers are reported as
   exploratory / post-selection, not a blind holdout.

## Amendment 4 (2026-12-12): exploratory strength sweep. Committed and tagged (`ft-meta-prereg-v4-scale`)
## before any scaled adapter is scored

**Why.** Amendment 3 found both adapters 21-27 points below base on the IFEval-style guard (base 91.0%,
`sft_v3` 70.0%, Soup C 64.0%). The question is whether a weaker `sft_v3` keeps instruction following.
This is not a search for a kernel win: the selection signal is IFEval and the GSM8K guard only; the kernel
evals are reported and never used to choose. The headline stays "no adapter cleared the preregistered
rule"; every number from this sweep is exploratory.

1. **Candidates:** `sft_v3` at LoRA strength s = 0.5 and s = 0.25, exported as single adapter files with the
   strength baked into `lora_B` (`merge_lora_concat.py --adapter <sft_v3_ep2>:<s>`; with alpha/r = 2 the
   factors are 1.0 and 0.5, exact in bf16). Each file is loaded the normal way (`--adapter <dir>`, no
   strength suffix), the path `eval_command` uses.
2. **Battery, one job, 1x H200, with a timeout,** in this order (a cut drops the last item first):
   IFEval guard (100 prompts, strict) s = 0.5 and 0.25; GSM8K `train[:200]` (greedy, batch 100) s = 0.5
   and 0.25; `eval_ood3` s = 0.5; `eval_id` s = 1.0, 0.5, 0.25; `eval_ood3` s = 0.25. Kernel evals use
   seeds 42, 100, 2026 and the step-1 settings. Reused numbers: base IFEval 91.0% and s = 1.0 IFEval
   70.0% (job `6b1d24d2`), base and s = 1.0 GSM8K-train 0.86 / 0.84 (job `6b1af316`), base and s = 1.0
   `eval_ood3` (job `6b1d24d2`), base `eval_id` 8.89% (job `6b1bbcbd`, same settings).
3. **Ship rule** (`summarize ship-scale`): ship the largest s in {0.5, 0.25} whose IFEval paired 95% interval
   (s - base) has a lower bound above -10 pp and whose GSM8K-train accuracy is at least base - 0.05.
   **If neither passes, no model ships;** the submission becomes the negative-result writeup with the
   evals and data, after a review.
4. **Reporting:** the trade-off curve s = 0, 0.25, 0.5, 1.0 against IFEval, `eval_id` (in-distribution) and
   `eval_ood3`, whatever it shows. `eval_command` scores the shipped adapter on `eval_ood3`.
5. **Budget:** at most $10.35; the job's timeout keeps its worst case under it.

**Outcome (recorded 2026-12-12 after the run; the rule above is unchanged).** Job `6b1d7e55cc12545d6565d107`
(1x H200, 1h 0m 26s, `results/v4/ship_scale.json` and `curve_compare.json`): neither strength passes the
IFEval guard (base 91.0%; `s = 0.5` 74.0%, -17.0 pp [-26.0, -8.0], GSM8K-train 92.0%; `s = 0.25` 78.0%,
-13.0 pp [-21.0, -5.0], GSM8K-train 95.0%). Rule outcome: **`none: model withdrawn`** (pending Checkpoint 6
review). Trade-off curve (exploratory): `eval_id` correct@1 rises with strength (base 8.89%, `s = 0.25`
17.78%, `s = 0.5` 31.11%, `s = 1.0` 63.33%), while `eval_ood3` stays below base at every strength (base
30.56%, `s = 0.25` 25.00%, `s = 0.5` 11.81%, `s = 1.0` 24.31%).

## Amendment 3 (2026-12-12): exploratory, outside the preregistered rule. Committed and tagged
## (`ft-meta-prereg-v3-explore`) before any model is scored on `eval_ood3`

The claim does not change: **no adapter cleared the preregistered rule** (Amendment 2). This amendment only
decides which weights go in the model repo, because the v3 rule says what can be claimed, not what ships.
Every `eval_ood3` number below is reported as exploratory, for every model in the job, whichever way it
goes.

1. **Battery, one job, 1x H200, with a timeout:**
   - export `sft_v3` as one adapter (`merge_lora_concat.py`) and run the equivalence check with the
     amended criterion;
   - `eval_ood3` (48 items) for base, `sft_v3` and `soup_c_v2` (the rank-256 adapter that was evaluated
     before), seeds 42, 100, 2026, step-1 settings (batch 48, one task verified at a time, 25 benchmark
     iterations, 35 s timeout);
   - GSM8K test, all 1,319 items, greedy, for `sft_v3`; base reuses job `6b1bb6011d2c2e31c0b5d36a`;
     items 51-1,319 also reported;
   - the frozen IFEval guard (`ifeval_guard.py`, 100 prompts, greedy) for base, `sft_v3` and `soup_c_v2`.

   Order inside the job, so that a budget cut drops the last item first: equivalence, `eval_ood3` base,
   `eval_ood3` `sft_v3`, GSM8K `sft_v3`, IFEval base / `sft_v3` / `soup_c_v2`, `eval_ood3` `soup_c_v2`.
2. **Ship rule** (`summarize ship-explore`): ship `sft_v3` only if all three hold, otherwise ship
   `soup_c_v2`:
   - `sft_v3`'s `eval_ood3` 3-seed mean correct@1 >= base's;
   - `sft_v3`'s GSM8K test accuracy (all 1,319) >= base's - 2 pp;
   - the lower bound of the 95% paired interval of `sft_v3` - base on IFEval strict prompt accuracy is
     above -10 pp.

   Soup C's IFEval result goes in its card either way. If Soup C's IFEval point difference is -10 pp or
   worse, that is reported and the work stops for review before anything ships.
3. **Selection bias, stated now:** if `sft_v3` ships because of its `eval_ood3` number, that number was
   used for a two-way choice and is no longer a clean holdout for it. The cards say so.
4. **`eval_command`** points at `eval_ood3` with the shipped adapter. The `eval_ood2` results stay in the card.
5. **Budget:** at most the $10.36 left of the $15 phase cap; the job's timeout keeps its worst case under it.

## Amendment 2 / preregistration v3 (2026-12-12), committed before any model was scored on `eval_ood3`
## and before `sft_v3`, `grpo_v3_ep1` and `soup_v2v3_mid` were scored on `eval_ood2`

**Why.** The v2 pick failed on its holdout. On `eval_ood2` (48 items, 3 seeds, 1x H200, job
`6b1ba1bd1d2c2e31c0b5614b`), Soup C scored 6.94% correct@1 against the base model's 15.28% (-8.33 pp,
95% paired bootstrap CI -17.36 to +0.69). That result stays in the cards as reported.

1. **`eval_ood2` becomes a selection set.** From this commit on it is not a test. Its numbers above are
   the v2 holdout result and are reported as such.
2. **`eval_ood3`, the new holdout** (48 items, 3 archetypes x 16, seed 20261212, `data/eval_ood3_frozen.jsonl`):
   - `ood3_global_reduce`: a reduction over every element of the tensor (across programs) to a scalar:
     whole-tensor L2 rescale, scalar mean |a-b|^p loss, whole-tensor abs-max and sum;
   - `ood3_stencil2d`: a 5- or 9-point 2D stencil over [B, H, W] with zero or edge-replicate padding;
   - `ood3_int4_pack`: per-row int4 quantize and pack two nibbles per byte, or unpack and dequantize,
     checked bit-exactly.

   Chosen by distance from training and from every earlier eval set, not by what any candidate is good
   at. Every training archetype reduces within a row or a fixed window and writes one output element
   per input element; these need a reduction across programs, a 2D neighbourhood, or integer bit
   layout. I knew when choosing that the v2 adapter failed the transpose archetype of `eval_ood2`;
   none of the three is a layout permutation, which tests that weakness less, so the choice is
   disclosed here. Overlap with training (`overlap_report.py`): 0 exact, 0 template matches, median
   nearest 4-gram Jaccard 0.202, max 0.314; against the earlier eval sets median 0.188, max 0.244. A
   hand-written Triton solution passes the verifier on all 48 frozen and 48 fresh (`--task-seed 777`)
   items (`check_ood2_solvable.py --split eval_ood3`). No model output on `eval_ood3` is read before
   step 5.
3. **Selection rule v3** (`data/candidates_v3.json`, `summarize select-v3`):
   - candidates: `sft_v3`, `grpo_v3_ep1`, `soup_c_v2`, `soup_v2v3_mid`, and the base model;
   - score: `eval_ood2` correct@1 over seeds 42, 100, 2026, with the settings of job `6b1ba1bd` (batch 48,
     one task verified at a time, 25 benchmark iterations, 35 s timeout); `soup_c_v2` and base reuse that
     job's numbers;
   - noise margin: an adapter clears only if the 95% paired bootstrap interval of (adapter - base) has a
     lower bound above 0, and its GSM8K `train[:200]` accuracy is at least base - 0.05 (measured in the
     dev-selection job);
   - pick: the clearing adapter with the highest mean; adapters within 2.08 pp (one task) of it tie,
     and the tie goes to the higher GSM8K-train accuracy, then the earlier candidate;
   - **if no adapter clears, the outcome is "no adapter ships an improvement"**: `eval_ood3` is not run
     and the submission is the negative result.
4. **If an adapter clears:** export it as one adapter (`merge_lora_concat.py`) and run the equivalence
   check against the fp32 reference (pass: agreement with the reference at least the four-adapter
   path's, last token equal on all prompts); then, in one job, `eval_ood3` base vs pick at seeds 42,
   100, 2026 with the step-1 settings; GSM8K test, all 1,319 items, for the pick (base reuses its
   greedy result from job `6b1bb6011d2c2e31c0b5d36a`), with items 51-1,319 reported as the clean number;
   and an instruction-following guard: the first 100 `google/IFEval` prompts whose every instruction is
   one `ifeval_guard.py` checks, greedy, base vs pick, strict prompt-level accuracy with a paired
   interval. KernelBench L1 and `eval_id` are not run again; their earlier numbers stand for `soup_c_v2`
   only, with their caveats.
5. **Reporting:** the cards report the v2 holdout failure on `eval_ood2` and the v3 outcome, whatever it
   is. `eval_command` points at the split that is the headline at submission.
6. **Budget:** $15 of HF credit for this phase, every job with a timeout.

**Outcome (recorded 2026-12-12 after the run; the rule above is unchanged).** Job `6b1d07a2cc12545d6564dd81`
(1x H200): `sft_v3` 18.75% vs base 15.28% (+3.47 pp [-8.33, +15.28]), `grpo_v3_ep1` 2.78% (-12.50
[-20.83, -4.17]), `soup_v2v3_mid` 9.03% (-6.25 [-15.28, +2.78]), `soup_c_v2` 6.94% (-8.33 [-17.36,
+0.69]). No interval has a lower bound above 0, so no adapter ships an improvement. Per step 3,
`eval_ood3` was not run; it stays frozen and unscored. The submitted model stays the v2 pick, Soup C,
reported with its negative `eval_ood2` result.

## Amendment 1 (2026-12-11), committed before any model was scored on the dev split or on eval_ood2

Made after the first review. Where it disagrees with the original plan below, the amendment holds.

1. **Selection gets a generalization signal.** The dev split is `dev_id` (65, as frozen) plus the canonical
   `eval_ood` (30). `eval_ood` informed the v3 data design, so it is demoted from a reported test to the
   dev split, where it costs nothing. The dev score is the number of the 95 items correct; the GSM8K guard
   and the tie rules are unchanged. `--suite dev` holds both.
2. **`eval_ood2` grows to 48** (16 per archetype) from the same generators and seed. The first 24 items are
   byte-identical to the original freeze (`git show ft-meta-prereg:competition/ft_meta/data/eval_ood2_frozen.jsonl`).
   The oracle check runs again on all 48. The overlap numbers hold for the 48: 0 exact, 0 template
   matches, median nearest 4-gram Jaccard 0.133, max 0.288.
3. **Reported test results**, in this priority order (a budget shortfall cuts from the bottom):
   1. `eval_ood2` (48), seeds 42, 100, 2026, base vs final;
   2. KernelBench L1 (41), seeds 42, 100, 2026, base vs final;
   3. GSM8K test, base vs final: all 1,319 items, or the first 500 with a confidence interval if the
      budget left before this step does not cover all of them (decided before it runs);
   4. `eval_id` (30), seeds 42, 100, 2026, base vs final, labelled in-distribution and near-duplicate
      of training.

   `--suite test` is `eval_ood2` + `eval_id` (78 items); `--splits` runs one of them.
4. **Candidates cut to four** (budget): `sft_v3`, `grpo_v3_ep1`, `soup_c_v2`, `soup_v2v3_mid`.
5. **Budget:** at most $38 of HF Jobs credit through submission, every job with a timeout. KernelLLM is
   not run; it is cited as related work, and the writeup says it was not evaluated.
6. **Speed settings, the same for every model:** batch 48 for kernel generation and 100 for GSM8K, and
   all seeds of one model scored from one model load (`--seeds`). Selection runs skip the speedup
   benchmark and verify with 6 parallel workers and a 60 s timeout (`--bench-iters 0 --verify-workers 6`),
   since selection uses correctness only. The final evals verify one task at a time with the speedup
   benchmark, as before.
7. **KernelBench L1 subset**, fixed since it was written (commit `2de0dd79`, before the first KernelBench
   result) and not changed after any result: the 41 Level-1 problems outside three families our
   training never covered, which are tiled tensor-core or windowed kernels: matrix multiplication
   (problems 1-18, including 5, matrix-scalar multiplication, which the family label covers),
   pooling (41-46) and convolution (50, 54-87). Problem 97 (scaled dot-product attention) is kept
   though it contains matrix products. The kept problems are activations (19-32, 88), normalizations
   (33-40), reductions (47-49, 51-53), scans (89-93) and losses and attention (94-100). Our scores do not
   speak for the 59 problems left out.
8. **Final artifact:** if the pick can ship as a LoRA adapter, the adapter is published and no BF16
   export is made.

## Original plan (2026-12-10, tag `ft-meta-prereg`)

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
