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

## Milestones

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
