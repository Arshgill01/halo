"""Check that every frozen eval_ood2 / eval_ood3 item is solvable: hand-written Triton solutions through the
real verifier.

No model is involved. Each solution reads its constants from the item's reference code, so the check runs
on the frozen items (and on fresh ones with --task-seed). Needs one CUDA GPU:

    python -m competition.ft_meta.check_ood2_solvable [--split eval_ood3] [--task-seed N]
"""

from __future__ import annotations

import argparse
import re
import sys

from competition.ft_meta.tasks import (
    CANONICAL_TASK_SEED,
    OOD2_SEED_OFFSET,
    OOD3_SEED_OFFSET,
    KernelTask,
    generate_ood2_tasks,
    generate_ood3_tasks,
)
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


GLOBAL = '''
import torch
import triton
import triton.language as tl

@triton.jit
def _partial(a, b, part_sum, part_max, n, MODE: tl.constexpr, P: tl.constexpr, SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(a + offs, mask=m, other=0.0).to(tl.float32)
    if MODE == 0:
        s = tl.sum(x * x, 0)
        mx = s * 0.0
    elif MODE == 1:
        y = tl.load(b + offs, mask=m, other=0.0).to(tl.float32)
        d = tl.abs(x - y)
        if P == 1:
            v = d
        elif P == 2:
            v = d * d
        else:
            v = d * d * d
        s = tl.sum(tl.where(m, v, 0.0), 0)
        mx = s * 0.0
    else:
        s = tl.sum(x, 0)
        mx = tl.max(tl.where(m, tl.abs(x - SHIFT), 0.0), 0)
    tl.store(part_sum + pid, s)
    tl.store(part_max + pid, mx)

@triton.jit
def _final(part_sum, part_max, out_sum, out_max, nparts, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    mx = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, nparts, BLOCK):
        o = start + tl.arange(0, BLOCK)
        m = o < nparts
        acc += tl.load(part_sum + o, mask=m, other=0.0)
        mx = tl.maximum(mx, tl.load(part_max + o, mask=m, other=0.0))
    tl.store(out_sum, tl.sum(acc, 0))
    tl.store(out_max, tl.max(mx, 0))

@triton.jit
def _rescale(x, out, total, n, EPS: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    inv = SCALE / tl.sqrt(tl.load(total) + EPS)
    v = tl.load(x + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out + offs, (v * inv).to(out.dtype.element_ty), mask=m)

def _reduce(a, b, mode, p, shift):
    n = a.numel()
    nb = triton.cdiv(n, 4096)
    ps = torch.empty(nb, device=a.device, dtype=torch.float32)
    pm = torch.empty(nb, device=a.device, dtype=torch.float32)
    _partial[(nb,)](a, b, ps, pm, n, MODE=mode, P=p, SHIFT=shift, BLOCK=4096)
    total = torch.empty((), device=a.device, dtype=torch.float32)
    big = torch.empty((), device=a.device, dtype=torch.float32)
    _final[(1,)](ps, pm, total, big, nb, BLOCK=1024)
    return total, big

__BODY__
'''

GLOBAL_BODIES = {
    0: '''def triton_fn(x):
    total, _ = _reduce(x, x, 0, 1, 0.0)
    out = torch.empty_like(x)
    _rescale[(triton.cdiv(x.numel(), 4096),)](x, out, total, x.numel(), EPS=__EPS__, SCALE=__SCALE__, BLOCK=4096)
    return out''',
    1: '''def triton_fn(a, b):
    total, _ = _reduce(a, b, 1, __P__, 0.0)
    return total * (__W__ / a.numel())''',
    2: '''def triton_fn(x):
    total, big = _reduce(x, x, 2, 1, __SHIFT__)
    return big, total''',
}

STENCIL = '''
import torch
import triton
import triton.language as tl

@triton.jit
def _ld(base, rh, rw, H, W, DH: tl.constexpr, DW: tl.constexpr, REP: tl.constexpr):
    h = rh[:, None] + DH
    w = rw[None, :] + DW
    if REP:
        m = (rh[:, None] < H) & (rw[None, :] < W)
        h = tl.minimum(tl.maximum(h, 0), H - 1)
        w = tl.minimum(tl.maximum(w, 0), W - 1)
    else:
        m = (h >= 0) & (h < H) & (w >= 0) & (w < W)
    return tl.load(base + h * W + w, mask=m, other=0.0).to(tl.float32)

@triton.jit
def _st(x, out, H, W, C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, NINE: tl.constexpr, REP: tl.constexpr,
        BH: tl.constexpr, BW: tl.constexpr):
    b = tl.program_id(0)
    rh = tl.program_id(1) * BH + tl.arange(0, BH)
    rw = tl.program_id(2) * BW + tl.arange(0, BW)
    base = x + b * H * W
    c = _ld(base, rh, rw, H, W, 0, 0, REP)
    nsew = _ld(base, rh, rw, H, W, -1, 0, REP) + _ld(base, rh, rw, H, W, 1, 0, REP) + _ld(base, rh, rw, H, W, 0, -1, REP) + _ld(base, rh, rw, H, W, 0, 1, REP)
    y = C0 * c + C1 * nsew
    if NINE:
        diag = _ld(base, rh, rw, H, W, -1, -1, REP) + _ld(base, rh, rw, H, W, -1, 1, REP) + _ld(base, rh, rw, H, W, 1, -1, REP) + _ld(base, rh, rw, H, W, 1, 1, REP)
        y = y + C2 * diag
    m = (rh[:, None] < H) & (rw[None, :] < W)
    tl.store(out + b * H * W + rh[:, None] * W + rw[None, :], y.to(out.dtype.element_ty), mask=m)

def triton_fn(x):
    B, H, W = x.shape
    out = torch.empty_like(x)
    _st[(B, triton.cdiv(H, 32), triton.cdiv(W, 32))](x, out, H, W, C0=__C0__, C1=__C1__, C2=__C2__, NINE=__NINE__, REP=__REP__, BH=32, BW=32)
    return out
'''

PACK = '''
import torch
import triton
import triton.language as tl

@triton.jit
def _pack(x, s, out, N, K, GAIN: tl.constexpr, ZP: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    m = k < K
    sc = tl.load(s + r)
    xe = tl.load(x + r * N + 2 * k, mask=m, other=0.0).to(tl.float32)
    xo = tl.load(x + r * N + 2 * k + 1, mask=m, other=0.0).to(tl.float32)
    qe = tl.minimum(tl.maximum(tl.floor(xe * GAIN / sc + 0.5) + ZP, LO), HI).to(tl.int32) & 15
    qo = tl.minimum(tl.maximum(tl.floor(xo * GAIN / sc + 0.5) + ZP, LO), HI).to(tl.int32) & 15
    tl.store(out + r * K + k, (qe | (qo << 4)).to(tl.uint8), mask=m)

def triton_fn(x, scale):
    M, N = x.shape
    K = N // 2
    out = torch.empty((M, K), device=x.device, dtype=torch.uint8)
    _pack[(M, triton.cdiv(K, 256))](x, scale, out, N, K, GAIN=__GAIN__, ZP=__ZP__, LO=__LO__, HI=__HI__, BK=256)
    return out
'''

UNPACK = '''
import torch
import triton
import triton.language as tl

@triton.jit
def _unpack(p, s, out, K, GAIN: tl.constexpr, ZP: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    m = k < K
    b = tl.load(p + r * K + k, mask=m, other=0).to(tl.int32)
    lo = b & 15
    hi = (b >> 4) & 15
    if ZP == 0:
        lo = tl.where(lo > 7, lo - 16, lo)
        hi = tl.where(hi > 7, hi - 16, hi)
    else:
        lo = lo - 8
        hi = hi - 8
    sc = tl.load(s + r)
    tl.store(out + r * 2 * K + 2 * k, (lo.to(tl.float32) * sc * GAIN).to(out.dtype.element_ty), mask=m)
    tl.store(out + r * 2 * K + 2 * k + 1, (hi.to(tl.float32) * sc * GAIN).to(out.dtype.element_ty), mask=m)

def triton_fn(packed, scale):
    M, K = packed.shape
    out = torch.empty((M, 2 * K), device=packed.device, dtype=torch.__DTYPE__)
    _unpack[(M, triton.cdiv(K, 256))](packed, scale, out, K, GAIN=__GAIN__, ZP=__ZP__, BK=256)
    return out
'''


def solution_ood3(task: KernelTask) -> str:
    ref = task.ref_code
    if task.archetype == "ood3_global_reduce":
        if "norm = torch.sqrt" in ref:
            body = GLOBAL_BODIES[0].replace("__EPS__", _num(r"\.sum\(\) \+ ([\de.+-]+)\)", ref)).replace("__SCALE__", _num(r"/ norm \* ([\d.]+)\)", ref))
        elif ".pow(" in ref:
            body = GLOBAL_BODIES[1].replace("__P__", _num(r"\.pow\((\d)\)", ref)).replace("__W__", _num(r"\.mean\(\) \* ([\d.]+)\)", ref))
        else:
            body = GLOBAL_BODIES[2].replace("__SHIFT__", _num(r"\(xf - (-?[\d.]+)\)\.abs", ref))
        code = GLOBAL.replace("__BODY__", body)
    elif task.archetype == "ood3_stencil2d":
        m = re.search(r"y = (-?[\d.]+) \* c \+ ([\d.]+) \* nsew", ref)
        code = (
            STENCIL.replace("__C0__", m.group(1)).replace("__C1__", m.group(2))
            .replace("__C2__", _num(r"y \+ ([\d.]+) \* diag", ref, "0.0"))
            .replace("__NINE__", str("diag" in ref)).replace("__REP__", str("replicate" in ref))
        )
    elif "def ref_fn(x" in ref:
        asym = "+ 8" in ref
        code = (
            PACK.replace("__GAIN__", _num(r"\* ([\d.]+) / scale", ref)).replace("__ZP__", "8" if asym else "0")
            .replace("__LO__", "0" if asym else "-8").replace("__HI__", "15" if asym else "7")
        )
    else:
        code = (
            UNPACK.replace("__GAIN__", _num(r"\* ([\d.]+)\)\.to\(DTYPE\)", ref)).replace("__ZP__", "8" if "v - 8" in ref else "0")
            .replace("__DTYPE__", task.dtype)
        )
    return f"```python\n{code}\n```"


def _num(pattern: str, text: str, default: str = "1.0") -> str:
    m = re.search(pattern, text)
    return m.group(1) if m else default


def solution(task: KernelTask) -> str:
    if task.archetype.startswith("ood3_"):
        return solution_ood3(task)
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
    ap.add_argument("--split", choices=["eval_ood2", "eval_ood3"], default="eval_ood2")
    args = ap.parse_args()
    failed = 0
    if args.split == "eval_ood3":
        tasks = generate_ood3_tasks(seed=args.task_seed + OOD3_SEED_OFFSET)
    else:
        tasks = generate_ood2_tasks(seed=args.task_seed + OOD2_SEED_OFFSET)
    for t in tasks:
        r = verify_kernel_on_gpu(t, solution(t), timeout_s=120, bench_iters=10)
        failed += not r.correct
        print(f"{t.task_id} {t.archetype:24s} {t.dtype:9s} correct={r.correct} speedup={r.speedup:.2f} max_abs={r.max_abs_diff} {r.error[:300]}")
    print(f"{failed} of the {args.split} items failed their oracle solution")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
