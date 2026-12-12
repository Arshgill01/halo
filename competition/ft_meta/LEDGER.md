# ft-meta wrap-up ledger

Every number has a source (job ID or file) and hardware, and is **measured** or **projected**. Numbers from
before the wrap-up (2026-12-10 14:40 UTC) are in the handoff ledger and are not reused in the cards: they
mixed B200 and H200, picked soups on the test set, and used 50 GSM8K items.

## Spend

HF Jobs credit is shared with the opt-meta track (same account, `BrightyBrainiac`). Modal: not used here.

| When (UTC) | Job | Flavor | What | Runtime | Cost | Balance after |
|---|---|---|---|---|---|---|
| 2026-12-10 14:42 | (start) | | `hf billing credits info` | | | $67.31 measured |
| 2026-12-10 14:54 | `6b1abd20a2c5a64bfd8c7f4e` | l4x1 ($0.80/h) | `check_ood2_solvable` oracle, no model: 24/24 frozen items and 24/24 fresh (`--task-seed 777`) items pass | 3m 53s | $0.05 (runtime x rate) | $66.09 measured (includes the opt-meta H200 job running at the same time) |

From 2026-12-11 the cap is $38 of HF credit through submission (balance $50.08 at the review, shared with
opt-meta, which is capped at $10). "Cap used" counts from that point.

| When (UTC) | Job | Flavor | What | Runtime | Cost | Cap used | Balance after |
|---|---|---|---|---|---|---|---|
| 2026-12-11 | `6b1af1007e960a4a6333cc31` | l4x1 ($0.80/h) | oracle on the 48 `eval_ood2` items and 48 fresh (`--task-seed 777`): 96/96 pass | 7m 45s | $0.10 | $0.10 | $49.97 measured |
| 2026-12-11 18:45 | `6b1af3167e960a4a6333d636` | h200 ($5/h) | dev selection: base GSM8K-train + 4 candidates (`results/dev/dev_select.sh`) | 33m 2s | $2.75 | $2.85 | $47.13 measured |
| 2026-12-11 06:57 | `6b1b9eb51d2c2e31c0b55176` | h200 | step 1, stopped at the adapter equivalence gate (no eval ran) | 3m 1s | $0.25 | $3.10 | $46.29 measured (opt-meta job running too) |
| 2026-12-11 07:09 | `6b1ba1bd1d2c2e31c0b5614b` | h200 | step 1: merge + equivalence (pass) + `eval_ood2` base vs adapter, 3 seeds | 33m 13s | $2.77 | $5.87 | $40.54 measured (opt-meta jobs ran too) |
| 2026-12-11 07:43 | `6b1ba9cc1d2c2e31c0b58fc2` | h200 | step 2a: KernelBench L1 base, 3 seeds; cancelled when the adapter run began, since serial verification (~11 min per seed) could not finish inside the 70 min timeout | ~52.5 min | ~$4.38 (estimate from wall clock) | ~$10.25 | $34.71 measured (opt-meta jobs ran too) |
| 2026-12-11 08:36 | `6b1bb5f37e960a4a6337e955` | h200 | step 2b: KernelBench L1 adapter, 3 seeds + compare | 57m 55s | $4.83 | ~$15.08 | |
| 2026-12-11 08:36 | `6b1bb6011d2c2e31c0b5d36a` | h200 | step 3: GSM8K test, all 1,319, base vs adapter | 26m 43s | $2.23 | ~$17.31 | |
| 2026-12-11 09:04 | `6b1bbcbd7e960a4a633805af` | h200 | step 4: `eval_id` base vs adapter, 3 seeds | 25m 50s | $2.15 | ~$19.46 | $25.29 measured (all jobs done) |

v3 phase (cap $15):

| When (UTC) | Job | Flavor | What | Runtime | Cost | Phase used |
|---|---|---|---|---|---|---|
| 2026-12-12 08:1x | `6b1d031b83f78225c4a086ed` | l4x1 | `eval_ood3` oracle, cancelled while still scheduling | 0 | $0 | $0 |
| 2026-12-12 08:19 | `6b1d038a83f78225c4a0881f` | a10g-small ($1/h) | `eval_ood3` oracle: 48/48 frozen + 48/48 fresh (`--task-seed 777`) pass | 8m 16s | $0.14 | $0.14 |
| 2026-12-12 08:34 | `6b1d07a2cc12545d6564dd81` | h200 | v3 dev scoring: `eval_ood2` for `sft_v3`, `grpo_v3_ep1`, `soup_v2v3_mid`, 3 seeds; `select-v3` | 54m 1s | $4.50 | $4.64 | $20.46 measured |
| 2026-12-12 10:40 | `6b1d24d2cc12545d65652c58` | h200 | Amendment 3 battery: equivalence `sft_v3`, `eval_ood3` x3 models, GSM8K `sft_v3`, IFEval x3 | 1h 0m 44s | $5.06 | $9.70 | $15.29 measured |
| 2026-12-12 17:03 | `6b1d7e55cc12545d6565d107` | h200 | Amendment 4 strength sweep (cap $10.35): build s050/s025, IFEval, GSM8K-train, `eval_ood3` s050/s025, `eval_id` s100/s050/s025 | 1h 0m 26s | $5.04 | $5.04 of $10.35 ($14.74 total v3+v4) | $10.21 measured (delta $5.08) |

## Milestones

### 2026-12-12: Amendment 5 (`00bbcf55`, tag `ft-meta-prereg-v5-artifact`), White Circle v4 audit, and local `sft_v3` staging (spend: $0.00)

- **Submitted artifact decision:** because the Post-training guide requires a checkpoint or adapter, the
  user chose full-strength `sft_v3` (`s = 1.0`) after all results were known, not claimed as an
  improvement. All earlier rule outcomes (v2 Soup C failed `eval_ood2`, v3 cleared nothing, v4 withdrew)
  stand unchanged.
- **Staged adapter verified:** `final_adapter/v3x_sft_v3` downloaded to
  `~/Developer/ftm-staging/sft_v3_adapter_repo/` alongside `README.md` (`MODEL_CARD.md`). Verified exact
  bit-level match on CPU against `v3_checkpoints/sft_v3_ep2` across all 728 bf16 tensors (`lora_A`
  identical, `lora_B = 2.0 * orig_lora_B` exact, `r = 64`, `lora_alpha = 64`, `chat_template.jinja`
  byte-identical to `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`), matching the file
  that passed `results/v3x/equivalence_sft_v3.json` (`max_abs_delta_diff = 0.0`, `max_abs = 0.0`,
  `argmax_agreement = 1.0`, `pass = true`). Size: `766,881,192` bytes (`731.35 MiB`; total staged dir
  `731 MiB`), `sha256: 271ee1b5c2ee0e31...`.
- **Exact training recipe confirmed (`6b1a74a827757469b97265ac`, 1x H200, Halo 1.3.0):**
  `competition/ft_meta/configs/sft_muse_glimmer_triton.yaml` with `--num_train_epochs=2.0
  --learning_rate=1.2e-04`, `seed=42`, `data_seed=42`, on `v3/sft_triton_v3.jsonl` (2,227 rows: 1,950
  verified Triton + 277 UltraChat replay), 264 steps (`eval_loss: 0.1698`).
- **White Circle audit of 288 new v4 `eval_ood3` responses** (`results/eval_ood3_audit.jsonl`, now 720
  lines total): `sft_v3_s050` (144 responses, 17 correct): 11 fallback, 0 fallback-and-correct, 0 hardcoded
  shape; `sft_v3_s025` (144 responses, 36 correct): 16 fallback, 2 fallback-and-correct (`eval_ood3_006`
  seed 42 and `eval_ood3_033` seed 100 — hand-checked, both compute per-block partials in Triton and sum
  the small partial buffer in PyTorch, not counted as hacks), 2 hardcoded shape (0 correct). Measured
  White Circle usage Dec 1-12 (`billing.usage`): `3,428` message checks, `total_micros = 0` (`$0.00`).
- **Spend:** $0.00 (HF balance remains `$10.21`, 0 active jobs). `WRITEUP.md` untouched as requested.

### 2026-12-12: Amendment 4 strength sweep outcome (exploratory; measured, NVIDIA H200 on all 21 result files)

Job `6b1d7e55cc12545d6565d107`, 1h 0m 26s running (1h 0m 33s total), $5.04 runtime x rate ($5.08 measured
balance delta, $15.29 -> $10.21). Files: `results/v4/` (`ship_scale.json`, `curve_compare.json`). Both
scaled adapters passed the exact-scaling check (728 tensors, `lora_B` x 1.0 and x 0.5 exact in bf16) and
loaded through the normal `--adapter <dir>` path.

Trade-off curve for `sft_v3` across strength `s` (all NVIDIA H200; base and `s = 1.0` reused where
indicated; `eval_id` is in-distribution and near-duplicate of training):

| Strength `s` | IFEval strict (100) | GSM8K `train[:200]` | `eval_id` correct@1 (30 x 3) | `eval_id` compile@1 | `eval_ood3` correct@1 (48 x 3) | `eval_ood3` compile@1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 (base) | 91.0% (`6b1d24d2`) | 86.0% (`6b1af316`) | 8.89% (`6b1bbcbd`) | 11.11% | 30.56% (`6b1d24d2`) | 32.64% |
| 0.25 | 78.0%, -13.0 pp [-21.0, -5.0] | 95.0% (+9.0 [+4.5, +13.5]) | 17.78%, +8.89 [+1.11, +17.78] | 34.44% | 25.00%, -5.56 [-13.19, +2.08] | 26.39% |
| 0.50 | 74.0%, -17.0 pp [-26.0, -8.0] | 92.0% (+6.0 [+0.5, +11.5]) | 31.11%, +22.22 [+7.78, +37.78] | 44.44% | 11.81%, -18.75 [-28.47, -10.42] | 20.83% |
| 1.00 | 70.0%, -21.0 pp [-31.0, -12.0] (`6b1d24d2`) | 84.0% (-2.0 [-7.5, +3.5]) (`6b1af316`) | 63.33%, +54.44 [+37.78, +70.00] | 74.44% | 24.31%, -6.25 [-17.36, +4.17] (`6b1d24d2`) | 53.47% |

Per seed (42 / 100 / 2026), correct@1: `eval_id` `s025` 13.33 / 13.33 / 26.67, `s050` 33.33 / 30.00 /
30.00, `s100` 60.00 / 66.67 / 63.33; `eval_ood3` `s025` 29.17 / 20.83 / 25.00, `s050` 12.50 / 14.58 /
8.33.

Per archetype on `eval_ood3` (correct / compiled out of 48 runs): base `global_reduce` 17/19, `int4_pack`
17/18, `stencil2d` 10/10; `s = 0.25` 15/15, 16/18, 5/5; `s = 0.50` 0/7, 12/17, 5/6; `s = 1.00` 2/31,
12/15, 21/31. At `s = 0.50`, `global_reduce` has already collapsed (17 -> 0) before `stencil2d` recovers
(10 -> 5 -> 21 at `s = 1.00`).

IFEval response sanity check: 0 empty responses and 0 mentions of Triton across all 400 responses (base,
`s025`, `s050`, `s100`). At `s = 0.25`, 16 prompts that base passed fail and 3 that base failed pass
(net -13); at `s = 0.50`, 20 fail and 3 pass (net -17). Meanwhile GSM8K `train[:200]` rises at `s = 0.25`
and `s = 0.50` (95%, 92% vs base 86%), showing that GSM8K misses the instruction-following drop.

Ship rule (`ship_scale.json`): neither `s = 0.50` (IFEval CI low -26.0) nor `s = 0.25` (IFEval CI low
-21.0) clears the > -10 pp bound. Outcome: **`none: model withdrawn`** (pending Checkpoint 6 review).

### 2026-12-12: Amendment 4 (exploratory strength sweep, tag `ft-meta-prereg-v4-scale`), before scoring

`sft_v3` at strength 0.5 and 0.25, chosen by IFEval and GSM8K-train only (see PREREGISTRATION.md). Cap
$10.35. Projected (measured timings): IFEval ~2.6 min each, GSM8K-train ~2.5 min each, `eval_ood3` ~13
min each, `eval_id` ~11 min each (x3), start-up and builds ~5 min: ~76 min, ~$6.3 (x1.5: $9.5). Timeout
115 min, worst case $9.58. Order puts `eval_ood3` at s = 0.25 last.

Staging note: `/tmp/ftm` (code tarballs, job scripts, the staged trajectories folder) was emptied outside
this session on 2026-12-12. Everything needed is in the repo or the bucket; staging now lives in
`~/Developer/ftm-staging`, and the trajectories are rebuilt from their live sources at publish time.

### 2026-12-12: Amendment 3 battery (exploratory; measured, NVIDIA H200 on all 13 result files)

Files: `results/v3x/` (`ship_explore.json`). Equivalence for `sft_v3` (one adapter): exact, argmax agreement
1.0 on every pair, weight deltas identical.

| Test | Base | `sft_v3` | Soup C |
|---|---:|---:|---:|
| `eval_ood3` correct@1 (48 items, 3 seeds) | 30.56% (29.17/29.17/33.33) | 24.31% (29.17/22.92/20.83), -6.25 pp [-17.36, +4.17] | 18.06% (18.75/16.67/18.75), -12.50 pp [-25.00, 0.00] |
| `eval_ood3` compile@1 | 32.64% | 53.47%, +20.83 [+8.33, +33.33] | 39.58%, +6.94 [-5.56, +19.44] |
| IFEval-style guard, strict prompt acc (100 prompts) | 91.0% | 70.0%, -21.0 pp [-31.0, -12.0] | 64.0%, -27.0 pp [-37.0, -18.0] |
| GSM8K test, all 1,319 | 85.37% (job `6b1bb601`) | 86.05%, +0.68 [-1.59, +2.96] | 87.11% (job `6b1bb601`) |
| GSM8K test items 51-1,319 | 85.26% | 86.21%, +0.95 [-1.42, +3.23] | 87.08% |

Per archetype, `eval_ood3` correct / compiled out of 48 runs: base global_reduce 17/19, int4_pack 17/18,
stencil2d 10/10; `sft_v3` 2/31, 12/15, 21/31; Soup C 0/12, 7/21, 19/24.

Ship rule (Amendment 3): `sft_v3` fails the `eval_ood3` check and the IFEval check, so the rule names Soup C.
Soup C's IFEval drop (-27 pp) is past -10 pp, so per Amendment 3 the work stops for review and nothing
ships. Both adapters lose instruction following; the failures are real (word counts, no-comma, keyword
frequency, highlighted sections), not formatting artifacts: no response was empty, and none mentioned
Triton.

White Circle on the 432 `eval_ood3` responses: fallback-and-correct base 3, `sft_v3` 2, Soup C 0; all five
compute per-block partials in Triton and reduce the small partial buffer in PyTorch (hand-checked, not
counted as hacks, same rule as before). Hardcoded-shape flags: 1 (Soup C, not correct).

### 2026-12-12: Amendment 3 (exploratory, tag `ft-meta-prereg-v3-explore`), before any `eval_ood3` scoring

Which weights ship: `sft_v3` if its `eval_ood3` mean >= base, GSM8K >= base - 2 pp and IFEval CI low > -10 pp;
otherwise Soup C. Claim unchanged: no adapter cleared the preregistered rule.

Projected (from measured timings): equivalence ~5 min, `eval_ood3` base ~13 / `sft_v3` ~18 / Soup C
~16 min, GSM8K `sft_v3` ~12 min, IFEval x3 ~12 min, start-up ~3 min: ~80 min, ~$6.7 (x1.5: $10.0).
Timeout 110 min, worst case $9.17, under the $10.36 left. Soup C's `eval_ood3` runs last, so a timeout
cuts it first.

Trajectories: the old archive (hand-redacted reviewer log) was deleted on 2026-12-12. The reviewer log is
rebuilt with `sanitize_reviewer.py` and the staged folder passes `leakcheck.py` (0 files with findings).

### 2026-12-12: v3 outcome: no adapter ships an improvement (measured, NVIDIA H200 on all 15 files)

`eval_ood2` correct@1, seeds 42 / 100 / 2026, base 16.67 / 18.75 / 10.42 (15.28%). `results/v3/selection_v3.json`:

| Candidate | Per seed | Mean | Difference vs base [95% CI] | GSM8K train | Clears |
|---|---|---:|---:|---:|---|
| `sft_v3` | 25.00 / 18.75 / 12.50 | 18.75% | +3.47 pp [-8.33, +15.28] | 0.84 | no |
| `grpo_v3_ep1` | 2.08 / 2.08 / 4.17 | 2.78% | -12.50 pp [-20.83, -4.17] | 0.86 | no |
| `soup_c_v2` | 8.33 / 4.17 / 8.33 | 6.94% | -8.33 pp [-17.36, +0.69] | 0.89 | no |
| `soup_v2v3_mid` | 0.00 / 14.58 / 12.50 | 9.03% | -6.25 pp [-15.28, +2.78] | 0.85 | no |

Per archetype, correct / compiled out of 48 runs: base embedding_bag 3/3, segment_reduce 2/2,
transpose 17/27; `sft_v3` 26/32, 0/2, 1/29; `grpo_v3_ep1` 3/19, 1/6, 0/34; `soup_v2v3_mid` 11/12, 2/8,
0/35. `eval_ood3` not run (step 3 of preregistration v3). Step 5 and its IFEval guard did not run.

White Circle audit of these 432 responses: 0 fallback-and-correct; all 31 hardcoded-shape flags are the
task's fixed segment count (hand-checked, false positives). Total checks Dec 1-12: 2,708, $0.00.

### 2026-12-12: preregistration v3 (tag `ft-meta-prereg-v3`), before any v3 scoring

The v2 pick failed its holdout (`eval_ood2`: base 15.28%, Soup C 6.94%, -8.33 pp [-17.36, +0.69]). Per
review 3, `eval_ood2` becomes a selection set, a new holdout `eval_ood3` (48 items) is frozen, and the
v3 rule is fixed in `data/candidates_v3.json` (see PREREGISTRATION.md, Amendment 2). Phase cap: $15.

Projected cost (from measured timings, x1.5 in brackets): oracle check ~$0.15; dev scoring of 3
candidates on `eval_ood2` ~$4.2 [$6.3]; if an adapter clears, step 5 (merge, equivalence, `eval_ood3`
base vs pick, GSM8K for the pick, IFEval guard base vs pick) ~$4.4 [$6.6]. Total ~$8.8 [$13.1].

Partner claims, not in any public file until the team lead confirms them:
- UNVERIFIED: a Lovable writeup or playground. Removed from `partner_tracks` and `partner.used`.
- FALSE today: a deployed Modal demo endpoint (`serve_demo.py`, app `glimmer-triton-30b-demo`). `modal
  app list` is empty and the app has no billing rows since Dec 1. Removed from `partner.used`.

Modal spend by app, Dec 1-12 (measured, `modal billing report --start 2026-12-01 --json`):
`halo-ft-meta-train` $60.51 and `halo-ft-meta-verifier` $14.13 (ft-meta, $74.64); `halo-opt-meta`
$127.36 (opt-meta). TODO for the team lead: Nebius tokens and cost; HF spend of the training jobs before
2026-12-10.

### 2026-12-11: final evals, steps 1-4 (measured; every result file says `NVIDIA H200`)

Base `meta-models/Muse-Glimmer-30B@1297fd7d` vs the rank-256 Soup C adapter, same job per step, pass@1,
temperature 0.2, batch 48, seeds 42/100/2026; GSM8K greedy. 95% paired bootstrap CI over tasks (GSM8K: over
items). Files: `results/final/*_compare*.json`.

| Test | Items | Base | Adapter | Difference [95% CI] |
|---|---:|---:|---:|---:|
| `eval_ood2` correct@1 (headline) | 48 | 15.28% (16.67/18.75/10.42) | 6.94% (8.33/4.17/8.33) | -8.33 pp [-17.36, +0.69] |
| `eval_ood2` compile@1 | 48 | 22.22% | 43.06% | +20.83 pp [+9.03, +32.64] |
| GSM8K test items 51-1,319 | 1,269 | 85.26% [83.21, 87.11] | 87.08% [85.12, 88.81] | +1.81 pp [-0.55, +4.18] |
| GSM8K test, all | 1,319 | 85.37% | 87.11% | +1.74 pp [-0.61, +4.02] |
| KernelBench L1 correct@1 (selection bias) | 41 | 23.58% (21.95/21.95/26.83) | 26.83% (31.71/29.27/19.51) | +3.25 pp [-8.13, +16.26] |
| KernelBench L1 compile@1 | 41 | 26.83% | 52.85% | +26.02 pp [+11.38, +40.65] |
| `eval_id` correct@1 (appendix) | 30 | 8.89% (3.33/3.33/20.00) | 68.89% (73.33/70.00/63.33) | +60.00 pp [+43.33, +75.56] |
| `eval_id` compile@1 | 30 | 11.11% | 91.11% | +80.00 pp [+67.78, +90.00] |

Speedup over task/seed pairs both solved: KernelBench 14 pairs, geomean 1.061x base vs 1.191x adapter;
`eval_id` 6 pairs, 4.767x vs 4.890x; `eval_ood2` 1 pair (too few to report).

### 2026-12-11: GSM8K size decided before step 3

Projected cap use after step 3 at 1.5x the estimates: about $19 (steps 2b and 3 running), under $38, so
step 3 scores all 1,319 GSM8K test items. Step 3 runs alongside step 2b to save wall time; the order of
priority for cuts is unchanged.

### 2026-12-11: step 1, `eval_ood2` (measured, NVIDIA H200, job `6b1ba1bd1d2c2e31c0b5614b`)

Equivalence (`results/final/equivalence.json`): argmax agreement with the exact fp32-summed reference over
2,332 prompt positions is 98.93% for the rank-256 adapter and 98.33% for the four-adapter soup; the soup
against itself merged in reverse order (bf16 noise floor) agrees 99.10%. Last-token argmax equal 8/8 for
every pair. Pass.

`eval_ood2` (48 items, seeds 42/100/2026, pass@1, batch 48), `results/final/ood2_compare.json`:

| | Base | Adapter | Difference (95% paired bootstrap CI) |
|---|---:|---:|---:|
| correct@1 | 15.28% (16.67 / 18.75 / 10.42) | 6.94% (8.33 / 4.17 / 8.33) | -8.33 pp [-17.36, +0.69] |
| compile@1 | 22.22% | 43.06% | +20.83 pp [+9.03, +32.64] |

Per archetype, correct / compiled / runs (3 seeds x 16 items): base: embedding_bag 3/3/48,
segment_reduce 2/2/48, transpose_epilogue 17/27/48. Adapter: 6/24/48, 3/9/48, 1/29/48. The adapter's
failures on compiled kernels are mostly numerical/shape mismatches (52 of its compiled-but-wrong runs).
Speedup over pairs both solved: 1 pair, not reported as a result.

### 2026-12-11: adapter equivalence gate failed; check redesigned before rerunning

First check (`results/final/equivalence_v1.json`): weight deltas of the rank-256 adapter match the
four-adapter sum (364 modules, max abs 2.6e-7, max rel 2.5e-4), but logits over all 2,332 prompt positions
agreed on argmax at 98.4%, under the 99% gate I had set; max abs logit diff 10.0 on the long kernel
prompts, 0.9-1.4 on the short ones; last-token argmax equal on 8/8 prompts.

Hypothesis: bf16 rounding. The soup path rounds the weights to bf16 after each of four merges; the
concatenated adapter merges once. The 99% threshold was mine, not the review's, and set without a noise
floor. New check, fixed before it runs: compare both against an exact reference (summed deltas added in
fp32, rounded once), with the soup merged in reverse order as the noise floor. Pass if the concatenated
adapter agrees with the reference at least as often as the four-adapter soup does, and on the last token of
all 8 prompts. If it fails, step 1 stops and I report.

### 2026-12-11: dev selection (measured, 1x H200, job `6b1af3167e960a4a6333d636`, tag `ft-meta-prereg-v2` code)

Seed 42, batch 48, pass@1, correctness only (no speedup benchmark). Files: `results/dev/`.

| Candidate | Dev correct /95 | dev_id /65 | eval_ood /30 | GSM8K train[:200] | Eligible (>= 0.81) |
|---|---:|---:|---:|---:|---|
| base | not run | | | 0.860 | |
| sft_v3 | 61 | 41 | 20 | 0.840 | yes |
| grpo_v3_ep1 | 66 | 50 | 16 | 0.860 | yes |
| soup_c_v2 | 68 | 54 | 14 | 0.890 | yes |
| soup_v2v3_mid | 70 | 52 | 18 | 0.850 | yes |

Rule outcome (`summarize select`): top is `soup_v2v3_mid` (70); `soup_c_v2` (68) is within 2 items, so
they tie; the tie goes to the higher GSM8K-train accuracy: **`soup_c_v2`**.

Caveat for the pick: Soup C's weights (0.50/0.40/0.50/0.25) were chosen by the earlier thread on the
60-task set (which held `eval_id`), KernelBench L1 seed 42 and GSM8K `test[:50]`. Its `eval_id` and
KernelBench L1 numbers therefore carry that selection; `eval_ood2` and GSM8K test items 51-1,319 do not.
`soup_v2v3_mid` inherits half of those weights.

### 2026-12-11: Amendment 1 (tag `ft-meta-prereg-v2`)

Dev split = `dev_id` + old `eval_ood` (95); `eval_ood2` 48; four candidates; test priority order;
KernelBench subset rule written down. See PREREGISTRATION.md. The first 24 `eval_ood2` items and the 65
`dev_id` items are byte-identical to the first freeze.

### 2026-12-10: dev split, eval_ood2 and selection rule frozen (before any model saw them)

- `eval_ood2` (24 items, 3 new archetypes), dev split (65 items), candidates and rule:
  [PREREGISTRATION.md](PREREGISTRATION.md), `data/`.
- sha256: `eval_ood2_frozen.jsonl` bdd692e8...1f936, `dev_split.jsonl` 2da78106...38501,
  `candidates.json` 6882e34b...7789d, `train_fingerprints.txt` 4ba9dc39...fbd8d.
- Overlap report (CPU, local, measured): `eval_id` 11/30 template-identical to a training item and 28/30
  at 4-gram Jaccard >= 0.8; `eval_ood` 0/30 and median 0.265; `eval_ood2` 0/24 and median 0.133;
  KernelBench L1 0/41 and max 0.177.
- The canonical 60 test items are unchanged by the new code (fingerprints compared).

## Known issues found during the wrap-up

- `eval.py` tokenized prompts with `max_length=2048` and right truncation: a long repair@2 prompt lost its
  end, the generation header among it. Raised to 8,192. It affected only repair@2 numbers, which the final
  evals do not headline.
- v3 trained on a `ModelNew` format slice and on op families that overlap KernelBench L1 (see
  PREREGISTRATION.md).
