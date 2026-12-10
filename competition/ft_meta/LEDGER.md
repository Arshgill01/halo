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

## Milestones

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
