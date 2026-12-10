"""Check that every frozen eval_ood2 item is solvable: hand-written Triton solutions through the real verifier.

No model is involved. Each solution reads its constants from the item's reference code, so the check runs
on the frozen items (and on fresh ones with --task-seed). Needs one CUDA GPU:

    python -m competition.ft_meta.check_ood2_solvable [--task-seed N]
"""

from __future__ import annotations

import argparse
import re
import sys

from competition.ft_meta.tasks import CANONICAL_TASK_SEED, OOD2_SEED_OFFSET, KernelTask, generate_ood2_tasks
from competition.ft_meta.verifier import verify_kernel_on_gpu

EMB = '''
import torch
import triton
import triton.language as tl

@triton.jit
def _bag(table, idx, w, out, L, D, HAS_W: tl.constexpr, MEAN: tl.constexpr, SCALE: tl.constexpr, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    dm = offs < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    cnt = tl.zeros([BLOCK_D], dtype=tl.float32)
    for l in range(L):
        i = tl.load(idx + b * L + l)
        valid = i >= 0
        row = tl.load(table + tl.where(valid, i, 0) * D + offs, mask=dm, other=0.0).to(tl.float32)
        if HAS_W:
            c = tl.load(w + b * L + l).to(tl.float32)
        else:
            c = 1.0
        acc += row * tl.where(valid, c, 0.0)
        cnt += tl.where(valid, 1.0, 0.0)
    if MEAN:
        acc = acc / tl.maximum(cnt, 1.0)
    tl.store(out + b * D + offs, (acc * SCALE).to(out.dtype.element_ty), mask=dm)

def triton_fn(table, idx, w=None):
    B, L = idx.shape
    D = table.shape[1]
    out = torch.empty((B, D), device=table.device, dtype=table.dtype)
    _bag[(B, triton.cdiv(D, 128))](table, idx, w if w is not None else table, out, L, D,
        HAS_W=w is not None, MEAN=__MEAN__, SCALE=__SCALE__, BLOCK_D=128)
    return out
'''

SEG = '''
import torch
import triton
import triton.language as tl

@triton.jit
def _scatter(v, seg, rw, out, cnt, N, D, HAS_W: tl.constexpr, COUNT: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rd = tl.program_id(1) * BD + tl.arange(0, BD)
    mn = rn < N
    m2 = mn[:, None] & (rd < D)[None, :]
    s = tl.load(seg + rn, mask=mn, other=0)
    x = tl.load(v + rn[:, None] * D + rd[None, :], mask=m2, other=0.0).to(tl.float32)
    if HAS_W:
        x = x * tl.load(rw + rn, mask=mn, other=0.0).to(tl.float32)[:, None]
    tl.atomic_add(out + s[:, None] * D + rd[None, :], x, mask=m2)
    if COUNT:
        if tl.program_id(1) == 0:
            tl.atomic_add(cnt + s, tl.full([BN], 1.0, tl.float32), mask=mn)

@triton.jit
def _divide(out, cnt, D, BD: tl.constexpr):
    s = tl.program_id(0)
    rd = tl.program_id(1) * BD + tl.arange(0, BD)
    md = rd < D
    c = tl.maximum(tl.load(cnt + s), 1.0)
    tl.store(out + s * D + rd, tl.load(out + s * D + rd, mask=md) / c, mask=md)

def triton_fn(values, seg_ids, row_w=None):
    N, D = values.shape
    out = torch.zeros((__S__, D), device=values.device, dtype=torch.float32)
    cnt = torch.zeros((__S__,), device=values.device, dtype=torch.float32)
    _scatter[(triton.cdiv(N, 32), triton.cdiv(D, 64))](values, seg_ids, row_w if row_w is not None else values, out, cnt, N, D,
        HAS_W=row_w is not None, COUNT=__MEAN__, BN=32, BD=64)
    if __MEAN__:
        _divide[(__S__, triton.cdiv(D, 128))](out, cnt, D, BD=128)
    return out
'''

TRANSPOSE = '''
import torch
import triton
import triton.language as tl

@triton.jit
def _tr(x, cs, rs, res, out, M, N, GAIN: tl.constexpr, ALPHA: tl.constexpr, ACT: tl.constexpr, HAS_RES: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    rn = tl.program_id(2) * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    m2 = mm[:, None] & mn[None, :]
    y = tl.load(x + b * M * N + rm[:, None] * N + rn[None, :], mask=m2, other=0.0).to(tl.float32)
    c = tl.load(cs + rn, mask=mn, other=0.0).to(tl.float32)
    s = tl.load(rs + rm, mask=mm, other=0.0).to(tl.float32)
    y = y * (c * GAIN)[None, :] + s[:, None]
    if ACT == 1:
        y = y * tl.sigmoid(y)
    elif ACT == 2:
        z = 0.7978845608028654 * (y + 0.044715 * y * y * y)
        y = 0.5 * y * (1.0 + (2.0 * tl.sigmoid(2.0 * z) - 1.0))
    elif ACT == 3:
        y = tl.maximum(y, 0.0)
    optr = b * N * M + rn[None, :] * M + rm[:, None]
    if HAS_RES:
        y = y + tl.load(res + optr, mask=m2, other=0.0).to(tl.float32) * ALPHA
    tl.store(out + optr, y.to(out.dtype.element_ty), mask=m2)

def triton_fn(x, col_scale, row_shift, residual=None):
    B, M, N = x.shape
    out = torch.empty((B, N, M), device=x.device, dtype=x.dtype)
    _tr[(B, triton.cdiv(M, 64), triton.cdiv(N, 64))](x, col_scale, row_shift, residual if residual is not None else x, out, M, N,
        GAIN=__GAIN__, ALPHA=__ALPHA__, ACT=__ACT__, HAS_RES=residual is not None, BM=64, BN=64)
    return out
'''


def _num(pattern: str, text: str, default: str = "1.0") -> str:
    m = re.search(pattern, text)
    return m.group(1) if m else default


def solution(task: KernelTask) -> str:
    ref = task.ref_code
    if task.archetype == "ood2_embedding_bag":
        code = EMB.replace("__MEAN__", str("valid.sum" in ref)).replace("__SCALE__", _num(r"\(out \* ([\d.]+)\)", ref))
    elif task.archetype == "ood2_segment_reduce":
        code = SEG.replace("__S__", _num(r"torch\.zeros\(\((\d+),", ref)).replace("__MEAN__", str("bincount" in ref))
    else:
        act = 1 if "F.silu" in ref else 2 if "F.gelu" in ref else 3 if "F.relu" in ref else 0
        code = (
            TRANSPOSE.replace("__GAIN__", _num(r"\* ([\d.]+)\) \+ row_shift", ref))
            .replace("__ALPHA__", _num(r"residual\.float\(\) \* ([\d.]+)", ref))
            .replace("__ACT__", str(act))
        )
    return f"```python\n{code}\n```"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-seed", type=int, default=CANONICAL_TASK_SEED)
    args = ap.parse_args()
    failed = 0
    for t in generate_ood2_tasks(seed=args.task_seed + OOD2_SEED_OFFSET):
        r = verify_kernel_on_gpu(t, solution(t), timeout_s=120, bench_iters=10)
        failed += not r.correct
        print(f"{t.task_id} {t.archetype:24s} {t.dtype:9s} correct={r.correct} speedup={r.speedup:.2f} max_abs={r.max_abs_diff} {r.error[:300]}")
    print(f"{failed} of the eval_ood2 items failed their oracle solution")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
