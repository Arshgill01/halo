# Tile-size check: wrong kernels that Triton can reject by itself

Added 2027-01-01, after the competition. Not part of the submission; no submitted number changes.

The trained adapters compile more often than the base model on unseen memory patterns but are not right more
often. Over `eval_ood2` and `eval_ood3` (96 tasks, 3 seeds), base compiled 79 of 288 and got 66 right; `sft_v3`
compiled 140 and got 62 right.

Most wrong transpose kernels share one bug: they load an `[M, N]` tile and store it as `[N, M]` without transposing
it. Triton accepts that when both tile sizes are equal. `tile_check.py` recompiles each saved kernel with a different
tile size on each axis, which turns the bug into a shape error with a line number.

## Result

All 520 kernels that compiled in the saved `eval_ood2` and `eval_ood3` runs (base, the trained candidates and the
strength sweep), Triton 3.9.0, frontend only, no GPU:

| Archetype | Wrong kernels | Rejected with distinct tile sizes |
|---|---:|---:|
| `ood2_transpose_epilogue` | 135 | 134 |
| `ood2_embedding_bag` | 41 | 1 |
| `ood3_stencil2d` | 16 | 1 |
| `ood3_global_reduce` | 50 | 0 |
| `ood3_int4_pack` | 25 | 0 |
| `ood2_segment_reduce` | 19 | 0 |
| **All** | **286** | **136** |

No correct kernel was rejected. Only 104 of the 234 correct kernels have two or more tile sizes to vary, so those
are the ones that test for false alarms.

## Limits

- It catches one kind of bug. 150 of the 286 wrong kernels still pass.
- Kernels are never executed, so wrong arithmetic and out-of-bounds reads are invisible to it.
- Tile sizes are found by name (`BLOCK_M`, `BLOCK_N`, ...); sizes hardcoded in the kernel body are not varied.
- The transpose kernels come from related adapters on 16 tasks, so they are not 135 independent samples.
- 3 kernels that compiled on the original H200 image fail in Triton 3.9.0 with their own tile sizes, and 3 never
  reach a launch on CPU tensors. They count as not rejected.

## Reproduce

Needs `torch` (CPU is enough), `numpy` and `triton==3.9.0` on Linux. The saved kernels are model-written code, so
run it in a container without network access, from the repo root:

```bash
python -m competition.ft_meta.tile_check.tile_check
```

It rewrites `results.json`, which holds the summary and one row per kernel with the compiler error.
