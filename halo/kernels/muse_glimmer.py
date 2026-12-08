"""Fused Triton kernels and low-overhead linear/head paths for Muse Glimmer: centered and plain RMSNorm (with optional
residual fusion), fused QK-norm + scale + RoPE, fused attention output sigmoid gating, fast autocast-aware LoRA linear,
and supervised-token compacted fused linear cross-entropy with softcap."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# ``HALO_MUSE_GLIMMER_KERNELS=0`` leaves Muse Glimmer on stock transformers ops.
_MUSE_GLIMMER_KERNELS_ENABLED = env_flag("HALO_MUSE_GLIMMER_KERNELS", True)

# Max width handled by the single-block row-resident RMSNorm kernel.
_MAX_RMS_BLOCK = 16384


def muse_glimmer_kernels_enabled() -> bool:
    return _MUSE_GLIMMER_KERNELS_ENABLED


def muse_glimmer_selective_gc_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_SELECTIVE_GC", True)


def muse_glimmer_cuda_graph_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_CUDA_GRAPH", True)


def muse_glimmer_offload_enabled() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_OFFLOAD", True)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    width,
    stride_x,
    stride_res,
    stride_out,
    eps,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < width

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    x_f = x.to(tl.float32)
    mean_sq = tl.sum(x_f * x_f, axis=0) / width
    rstd = tl.math.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)

    y_f = x_f * rstd
    if HAS_WEIGHT:
        w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y_f = y_f * (1.0 + w_f) if CENTERED else y_f * w_f

    y = y_f.to(x.dtype)
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
        y = res + y
    tl.store(out_ptr + row * stride_out + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    n_rows,
    width,
    stride_x,
    stride_dy,
    stride_dx,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * ROWS_PER_PROG
    cols = tl.arange(0, BLOCK_N)
    mask = cols < width

    if HAS_WEIGHT:
        w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        g_f = (1.0 + w_f) if CENTERED else w_f
    else:
        g_f = 1.0

    if COMPUTE_DW:
        dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for offset in range(ROWS_PER_PROG):
        row = row_start + offset
        if row < n_rows:
            x_f = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy_f = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)

            m = dy_f * g_f
            c = (tl.sum(m * x_f, axis=0) / width) * rstd * rstd
            dx = rstd * (m - x_f * c)
            tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
            if COMPUTE_DW:
                dw_acc += dy_f * x_f * rstd

    if COMPUTE_DW:
        tl.store(dw_partial_ptr + pid * width + cols, dw_acc, mask=mask)


def _as_2d_contiguous(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _rms_num_warps(block_n: int) -> int:
    if block_n >= 8192:
        return 16
    if block_n >= 4096:
        return 8
    return 4


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor | None,
        eps: float,
        centered: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = _as_2d_contiguous(x)
        n_rows, width = x2d.shape
        has_residual = residual is not None
        res2d = _as_2d_contiguous(residual) if has_residual else x2d
        has_weight = weight is not None
        w_ptr = weight if has_weight else x2d

        out = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(width)
        _rms_norm_fwd_kernel[(n_rows,)](
            x2d,
            res2d,
            w_ptr,
            out,
            rstd,
            n_rows,
            width,
            x2d.stride(0),
            res2d.stride(0),
            out.stride(0),
            eps,
            HAS_WEIGHT=has_weight,
            CENTERED=centered,
            HAS_RESIDUAL=has_residual,
            BLOCK_N=block_n,
            num_warps=_rms_num_warps(block_n),
        )
        if has_weight:
            ctx.save_for_backward(x2d, weight, rstd)
        else:
            ctx.save_for_backward(x2d, rstd)
        ctx.has_weight = has_weight
        ctx.centered = centered
        ctx.has_residual = has_residual
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_weight:
            x2d, weight, rstd = ctx.saved_tensors
        else:
            x2d, rstd = ctx.saved_tensors
            weight = None

        dy2d = _as_2d_contiguous(grad_out)
        n_rows, width = x2d.shape
        dx = torch.empty_like(x2d)
        compute_dw = ctx.has_weight and ctx.needs_input_grad[2]
        block_n = triton.next_power_of_2(width)
        rows_per_prog = 8 if compute_dw else 1
        n_progs = triton.cdiv(n_rows, rows_per_prog)
        dw_partial = torch.empty((n_progs, width), device=x2d.device, dtype=torch.float32) if compute_dw else x2d
        w_ptr = weight if ctx.has_weight else x2d

        _rms_norm_bwd_dx_kernel[(n_progs,)](
            x2d,
            w_ptr,
            dy2d,
            rstd,
            dx,
            dw_partial,
            n_rows,
            width,
            x2d.stride(0),
            dy2d.stride(0),
            dx.stride(0),
            HAS_WEIGHT=ctx.has_weight,
            CENTERED=ctx.centered,
            COMPUTE_DW=compute_dw,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_N=block_n,
            num_warps=_rms_num_warps(block_n),
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype) if compute_dw else None
        d_res = grad_out if (ctx.has_residual and ctx.needs_input_grad[1]) else None
        return dx.view(ctx.orig_shape), d_res, dw, None, None


@triton.jit(do_not_specialize=["n_rows"])
def _post_res_pre_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_post_ptr,
    w_pre_ptr,
    res_out_ptr,
    norm_out_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    n_rows,
    width,
    stride_x,
    stride_res,
    stride_res_out,
    stride_norm_out,
    eps_post,
    eps_pre,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < width

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    x_f = x.to(tl.float32)
    rstd_post = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) / width + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)

    wp_f = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    post_y = (x_f * rstd_post * (1.0 + wp_f)).to(x.dtype)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
    res_out = res + post_y
    tl.store(res_out_ptr + row * stride_res_out + cols, res_out, mask=mask)

    r_f = res_out.to(tl.float32)
    rstd_pre = tl.math.rsqrt(tl.sum(r_f * r_f, axis=0) / width + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)

    wpre_f = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    norm_out = (r_f * rstd_pre * (1.0 + wpre_f)).to(x.dtype)
    tl.store(norm_out_ptr + row * stride_norm_out + cols, norm_out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _post_res_pre_norm_bwd_kernel(
    x_ptr,
    res_out_ptr,
    w_post_ptr,
    w_pre_ptr,
    d_res_out_ptr,
    d_norm_out_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dx_ptr,
    d_res_in_ptr,
    dw_post_partial_ptr,
    dw_pre_partial_ptr,
    n_rows,
    width,
    stride_x,
    stride_res_out,
    stride_d_res_out,
    stride_d_norm_out,
    stride_dx,
    stride_d_res_in,
    COMPUTE_DW_POST: tl.constexpr,
    COMPUTE_DW_PRE: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * ROWS_PER_PROG
    cols = tl.arange(0, BLOCK_N)
    mask = cols < width

    g_post = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    g_pre = 1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DW_POST:
        dwp_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    if COMPUTE_DW_PRE:
        dwpre_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for offset in range(ROWS_PER_PROG):
        row = row_start + offset
        if row < n_rows:
            r_f = tl.load(res_out_ptr + row * stride_res_out + cols, mask=mask, other=0.0).to(tl.float32)
            dn_f = tl.load(d_norm_out_ptr + row * stride_d_norm_out + cols, mask=mask, other=0.0).to(tl.float32)
            dr_f = tl.load(d_res_out_ptr + row * stride_d_res_out + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_pre = tl.load(rstd_pre_ptr + row)

            m_pre = dn_f * g_pre
            c_pre = (tl.sum(m_pre * r_f, axis=0) / width) * rstd_pre * rstd_pre
            d_res_total = dr_f + rstd_pre * (m_pre - r_f * c_pre)
            tl.store(d_res_in_ptr + row * stride_d_res_in + cols, d_res_total, mask=mask)
            if COMPUTE_DW_PRE:
                dwpre_acc += dn_f * r_f * rstd_pre

            x_f = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row)
            m_post = d_res_total * g_post
            c_post = (tl.sum(m_post * x_f, axis=0) / width) * rstd_post * rstd_post
            dx = rstd_post * (m_post - x_f * c_post)
            tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
            if COMPUTE_DW_POST:
                dwp_acc += d_res_total * x_f * rstd_post

    if COMPUTE_DW_POST:
        tl.store(dw_post_partial_ptr + pid * width + cols, dwp_acc, mask=mask)
    if COMPUTE_DW_PRE:
        tl.store(dw_pre_partial_ptr + pid * width + cols, dwpre_acc, mask=mask)


class _FusedPostResidualPreNorm(torch.autograd.Function):
    """Fuses ``res_out = residual + centered_rms_norm(x, w_post)`` and ``norm_out = centered_rms_norm(res_out, w_pre)``
    into one forward and one backward Triton pass, eliminating the intermediate HBM round-trip."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        w_pre: torch.Tensor,
        eps_post: float,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x2d = _as_2d_contiguous(x)
        res2d = _as_2d_contiguous(residual)
        n_rows, width = x2d.shape
        res_out = torch.empty_like(x2d)
        norm_out = torch.empty_like(x2d)
        rstd_post = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        rstd_pre = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(width)
        _post_res_pre_norm_fwd_kernel[(n_rows,)](
            x2d,
            res2d,
            w_post,
            w_pre,
            res_out,
            norm_out,
            rstd_post,
            rstd_pre,
            n_rows,
            width,
            x2d.stride(0),
            res2d.stride(0),
            res_out.stride(0),
            norm_out.stride(0),
            eps_post,
            eps_pre,
            BLOCK_N=block_n,
            num_warps=_rms_num_warps(block_n),
        )
        ctx.save_for_backward(x2d, res_out, w_post, w_pre, rstd_post, rstd_pre)
        ctx.orig_shape = orig_shape
        return res_out.view(orig_shape), norm_out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_res_out: torch.Tensor, grad_norm_out: torch.Tensor):
        x2d, res_out, w_post, w_pre, rstd_post, rstd_pre = ctx.saved_tensors
        dr2d = _as_2d_contiguous(grad_res_out)
        dn2d = _as_2d_contiguous(grad_norm_out)
        n_rows, width = x2d.shape
        dx = torch.empty_like(x2d)
        d_res_in = torch.empty_like(x2d)
        compute_dwp = bool(ctx.needs_input_grad[2])
        compute_dwpre = bool(ctx.needs_input_grad[3])
        block_n = triton.next_power_of_2(width)
        rows_per_prog = 8 if (compute_dwp or compute_dwpre) else 1
        n_progs = triton.cdiv(n_rows, rows_per_prog)
        dwp_partial = torch.empty((n_progs, width), device=x2d.device, dtype=torch.float32) if compute_dwp else x2d
        dwpre_partial = torch.empty((n_progs, width), device=x2d.device, dtype=torch.float32) if compute_dwpre else x2d
        _post_res_pre_norm_bwd_kernel[(n_progs,)](
            x2d,
            res_out,
            w_post,
            w_pre,
            dr2d,
            dn2d,
            rstd_post,
            rstd_pre,
            dx,
            d_res_in,
            dwp_partial,
            dwpre_partial,
            n_rows,
            width,
            x2d.stride(0),
            res_out.stride(0),
            dr2d.stride(0),
            dn2d.stride(0),
            dx.stride(0),
            d_res_in.stride(0),
            COMPUTE_DW_POST=compute_dwp,
            COMPUTE_DW_PRE=compute_dwpre,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_N=block_n,
            num_warps=_rms_num_warps(block_n),
        )
        dw_post = dwp_partial.sum(dim=0).to(w_post.dtype) if compute_dwp else None
        dw_pre = dwpre_partial.sum(dim=0).to(w_pre.dtype) if compute_dwpre else None
        return dx.view(ctx.orig_shape), d_res_in.view(ctx.orig_shape), dw_post, dw_pre, None, None


def fused_post_residual_pre_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``res = residual + post_norm(x); normed = pre_norm(res)`` for centered RMSNorm pairs."""
    width = x.shape[-1]
    if x.is_cuda and x.dtype != torch.float64 and width <= _MAX_RMS_BLOCK and x.numel() > 0:
        return _FusedPostResidualPreNorm.apply(x, residual, w_post, w_pre, float(eps_post), float(eps_pre))
    res = fused_rms_norm(x, w_post, eps_post, centered=True, residual=residual)
    return res, fused_rms_norm(res, w_pre, eps_pre, centered=True)


def fused_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    centered: bool = False,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel RMSNorm (plain, weightless, or ``1 + w`` centered) with optional residual add."""
    width = x.shape[-1]
    if x.is_cuda and x.dtype != torch.float64 and width <= _MAX_RMS_BLOCK and x.numel() > 0:
        return _FusedRMSNorm.apply(x, residual, weight, float(eps), centered)
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        out = out * ((1.0 + weight.float()) if centered else weight.float())
    out = out.to(x.dtype)
    return out if residual is None else residual + out


@triton.jit(do_not_specialize=["n_bt"])
def _qk_norm_rope_fwd_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    n_bt,
    seq_len,
    n_heads,
    stride_x_bt,
    stride_x_h,
    stride_out_b,
    stride_out_h,
    stride_out_t,
    stride_cos_b,
    stride_cos_t,
    scale,
    eps,
    HAS_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = pid % n_heads
    bt = pid // n_heads
    if bt >= n_bt:
        return
    b = bt // seq_len
    t = bt % seq_len

    offs = tl.arange(0, HALF_D)
    x_base = x_ptr + bt * stride_x_bt + h * stride_x_h
    x1 = tl.load(x_base + offs)
    x2 = tl.load(x_base + HALF_D + offs)
    x1_f = x1.to(tl.float32)
    x2_f = x2.to(tl.float32)

    mean_sq = (tl.sum(x1_f * x1_f, axis=0) + tl.sum(x2_f * x2_f, axis=0)) / (2 * HALF_D)
    rstd = tl.math.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + bt * n_heads + h, rstd)

    n1 = x1_f * rstd * scale
    n2 = x2_f * rstd * scale

    if HAS_ROPE:
        cs_off = b * stride_cos_b + t * stride_cos_t
        c1 = tl.load(cos_ptr + cs_off + offs).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_D + offs).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + offs).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_D + offs).to(tl.float32)
        o1 = n1 * c1 - n2 * s1
        o2 = n2 * c2 + n1 * s2
    else:
        o1 = n1
        o2 = n2

    out_base = out_ptr + b * stride_out_b + h * stride_out_h + t * stride_out_t
    tl.store(out_base + offs, o1.to(x1.dtype))
    tl.store(out_base + HALF_D + offs, o2.to(x2.dtype))


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_recomp_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    out_ptr,
    n_rows,
    width,
    stride_x,
    stride_out,
    BLOCK_N: tl.constexpr,
):
    """Recompute centered RMSNorm output from saved ``(x, w, rstd)`` without a row reduction."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < width
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    rstd = tl.load(rstd_ptr + row)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = (x.to(tl.float32) * rstd * (1.0 + w)).to(x.dtype)
    tl.store(out_ptr + row * stride_out + cols, out, mask=mask)


def _centered_rms_norm_fwd_2d(raw2d: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows, width = raw2d.shape
    out = torch.empty_like(raw2d)
    rstd = torch.empty((n_rows,), device=raw2d.device, dtype=torch.float32)
    block_n = triton.next_power_of_2(width)
    _rms_norm_fwd_kernel[(n_rows,)](
        raw2d,
        raw2d,
        weight,
        out,
        rstd,
        n_rows,
        width,
        raw2d.stride(0),
        raw2d.stride(0),
        out.stride(0),
        eps,
        HAS_WEIGHT=True,
        CENTERED=True,
        HAS_RESIDUAL=False,
        BLOCK_N=block_n,
        num_warps=_rms_num_warps(block_n),
    )
    return out, rstd


def _centered_rms_norm_recomp_2d(raw2d: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    n_rows, width = raw2d.shape
    out = torch.empty_like(raw2d)
    block_n = triton.next_power_of_2(width)
    _rms_norm_recomp_kernel[(n_rows,)](
        raw2d,
        weight,
        rstd,
        out,
        n_rows,
        width,
        raw2d.stride(0),
        out.stride(0),
        BLOCK_N=block_n,
        num_warps=_rms_num_warps(block_n),
    )
    return out


def _centered_rms_norm_bwd_2d(
    raw2d: torch.Tensor,
    weight: torch.Tensor,
    dy2d: torch.Tensor,
    rstd: torch.Tensor,
    compute_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows, width = raw2d.shape
    dx = torch.empty_like(raw2d)
    block_n = triton.next_power_of_2(width)
    rows_per_prog = 8 if compute_dw else 1
    n_progs = triton.cdiv(n_rows, rows_per_prog)
    dw_partial = torch.empty((n_progs, width), device=raw2d.device, dtype=torch.float32) if compute_dw else raw2d
    _rms_norm_bwd_dx_kernel[(n_progs,)](
        raw2d,
        weight,
        dy2d,
        rstd,
        dx,
        dw_partial,
        n_rows,
        width,
        raw2d.stride(0),
        dy2d.stride(0),
        dx.stride(0),
        HAS_WEIGHT=True,
        CENTERED=True,
        COMPUTE_DW=compute_dw,
        ROWS_PER_PROG=rows_per_prog,
        BLOCK_N=block_n,
        num_warps=_rms_num_warps(block_n),
    )
    dw = dw_partial.sum(dim=0).to(weight.dtype) if compute_dw else None
    return dx, dw


@triton.jit(do_not_specialize=["n_bt"])
def _qk_norm_rope_bwd_kernel(
    out_ptr,
    cos_ptr,
    sin_ptr,
    dout_ptr,
    rstd_ptr,
    dx_ptr,
    n_bt,
    seq_len,
    n_heads,
    stride_dx_bt,
    stride_dx_h,
    stride_out_b,
    stride_out_h,
    stride_out_t,
    stride_dout_b,
    stride_dout_h,
    stride_dout_t,
    stride_cos_b,
    stride_cos_t,
    scale,
    HAS_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = pid % n_heads
    bt = pid // n_heads
    if bt >= n_bt:
        return
    b = bt // seq_len
    t = bt % seq_len

    offs = tl.arange(0, HALF_D)
    dout_base = dout_ptr + b * stride_dout_b + h * stride_dout_h + t * stride_dout_t
    do1 = tl.load(dout_base + offs).to(tl.float32)
    do2 = tl.load(dout_base + HALF_D + offs).to(tl.float32)

    out_base = out_ptr + b * stride_out_b + h * stride_out_h + t * stride_out_t
    o1 = tl.load(out_base + offs).to(tl.float32)
    o2 = tl.load(out_base + HALF_D + offs).to(tl.float32)

    if HAS_ROPE:
        cs_off = b * stride_cos_b + t * stride_cos_t
        c1 = tl.load(cos_ptr + cs_off + offs).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_D + offs).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + offs).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_D + offs).to(tl.float32)
        dn1 = do1 * c1 + do2 * s2
        dn2 = -do1 * s1 + do2 * c2
        inv_det = 1.0 / (c1 * c2 + s1 * s2)
        n1 = (o1 * c2 + o2 * s1) * inv_det
        n2 = (-o1 * s2 + o2 * c1) * inv_det
    else:
        dn1 = do1
        dn2 = do2
        n1 = o1
        n2 = o2

    rstd = tl.load(rstd_ptr + bt * n_heads + h)
    dot = (tl.sum(dn1 * n1, axis=0) + tl.sum(dn2 * n2, axis=0)) / (2 * HALF_D)
    inv_scale = 1.0 / scale
    dx1 = rstd * (dn1 * scale - n1 * (dot * inv_scale))
    dx2 = rstd * (dn2 * scale - n2 * (dot * inv_scale))

    dx_base = dx_ptr + bt * stride_dx_bt + h * stride_dx_h
    tl.store(dx_base + offs, dx1)
    tl.store(dx_base + HALF_D + offs, dx2)


class _FusedQKNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        scale: float,
        eps: float,
    ) -> torch.Tensor:
        # x: [B, T, H, D] -> out: [B, H, T, D]
        if not x.is_contiguous():
            x = x.contiguous()
        b, t, h, d = x.shape
        n_bt = b * t
        half_d = d // 2
        has_rope = cos is not None and sin is not None
        if has_rope:
            if not cos.is_contiguous():
                cos = cos.contiguous()
            if not sin.is_contiguous():
                sin = sin.contiguous()
            stride_cos_b = 0 if cos.shape[0] == 1 else cos.stride(0)
            stride_cos_t = cos.stride(1)
            cos_ptr, sin_ptr = cos, sin
        else:
            stride_cos_b = stride_cos_t = 0
            cos_ptr = sin_ptr = x

        out = torch.empty((b, h, t, d), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_bt, h), device=x.device, dtype=torch.float32)
        _qk_norm_rope_fwd_kernel[(n_bt * h,)](
            x,
            cos_ptr,
            sin_ptr,
            out,
            rstd,
            n_bt,
            t,
            h,
            h * d,
            d,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            stride_cos_b,
            stride_cos_t,
            scale,
            eps,
            HAS_ROPE=has_rope,
            HALF_D=half_d,
            num_warps=2,
        )
        # Save ``out`` (already retained by FlashAttention) instead of ``x`` so Q/K raw inputs take zero extra VRAM.
        if has_rope:
            ctx.save_for_backward(out, cos, sin, rstd)
        else:
            ctx.save_for_backward(out, rstd)
        ctx.has_rope = has_rope
        ctx.scale = scale
        ctx.x_shape = x.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_rope:
            out, cos, sin, rstd = ctx.saved_tensors
            stride_cos_b = 0 if cos.shape[0] == 1 else cos.stride(0)
            stride_cos_t = cos.stride(1)
            cos_ptr, sin_ptr = cos, sin
        else:
            out, rstd = ctx.saved_tensors
            stride_cos_b = stride_cos_t = 0
            cos_ptr = sin_ptr = out

        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        b, t, h, d = ctx.x_shape
        n_bt = b * t
        half_d = d // 2
        dx = torch.empty(ctx.x_shape, device=out.device, dtype=out.dtype)
        _qk_norm_rope_bwd_kernel[(n_bt * h,)](
            out,
            cos_ptr,
            sin_ptr,
            grad_out,
            rstd,
            dx,
            n_bt,
            t,
            h,
            h * d,
            d,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            stride_cos_b,
            stride_cos_t,
            ctx.scale,
            HAS_ROPE=ctx.has_rope,
            HALF_D=half_d,
            num_warps=2,
        )
        return dx, None, None, None, None


def fused_qk_norm_rope(
    x: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    scale: float,
    eps: float,
) -> torch.Tensor:
    """Fused weightless RMSNorm + scale + optional RoPE + ``[B, T, H, D] -> [B, H, T, D]`` layout."""
    d = x.shape[-1]
    is_pow2_even = d > 0 and (d & (d - 1)) == 0 and d >= 4
    if x.is_cuda and x.dtype != torch.float64 and is_pow2_even and x.numel() > 0:
        return _FusedQKNormRoPE.apply(x, cos, sin, float(scale), float(eps))
    xf = x.transpose(1, 2).float()
    normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * scale
    if cos is not None and sin is not None:
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        half = d // 2
        rotated = torch.cat((-normed[..., half:], normed[..., :half]), dim=-1)
        normed = normed * c + rotated * s
    return normed


@triton.jit(do_not_specialize=["n_elems"])
def _attn_gate_mul_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    a = tl.load(a_ptr + offs, mask=mask)
    g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
    out = a.to(tl.float32) * tl.sigmoid(g)
    tl.store(out_ptr + offs, out.to(a.dtype), mask=mask)


@triton.jit(do_not_specialize=["n_elems", "seed", "p", "inv_keep"])
def _philox_dropout_fwd_kernel(
    x_ptr,
    out_ptr,
    seed_ptr,
    n_elems,
    seed,
    p,
    inv_keep,
    USE_SEED_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)
    eff_seed = (tl.load(seed_ptr).to(tl.int32) * 1664525 + seed * 1013904223).to(tl.int32) if USE_SEED_PTR else seed
    r0, r1, r2, r3 = tl.rand4x(eff_seed, (pid * BLOCK + idx).to(tl.int32), n_rounds=7)

    o0 = base + idx
    o1 = base + BLOCK + idx
    o2 = base + 2 * BLOCK + idx
    o3 = base + 3 * BLOCK + idx
    m0 = o0 < n_elems
    m1 = o1 < n_elems
    m2 = o2 < n_elems
    m3 = o3 < n_elems

    x0 = tl.load(x_ptr + o0, mask=m0)
    x1 = tl.load(x_ptr + o1, mask=m1)
    x2 = tl.load(x_ptr + o2, mask=m2)
    x3 = tl.load(x_ptr + o3, mask=m3)
    tl.store(out_ptr + o0, tl.where(r0 >= p, x0.to(tl.float32) * inv_keep, 0.0).to(x0.dtype), mask=m0)
    tl.store(out_ptr + o1, tl.where(r1 >= p, x1.to(tl.float32) * inv_keep, 0.0).to(x1.dtype), mask=m1)
    tl.store(out_ptr + o2, tl.where(r2 >= p, x2.to(tl.float32) * inv_keep, 0.0).to(x2.dtype), mask=m2)
    tl.store(out_ptr + o3, tl.where(r3 >= p, x3.to(tl.float32) * inv_keep, 0.0).to(x3.dtype), mask=m3)


@triton.jit(do_not_specialize=["n_elems", "seed", "p", "inv_keep"])
def _philox_dropout_bwd_recomp_kernel(
    x_ptr,
    gx_base_ptr,
    gx_drop_ptr,
    x_drop_out_ptr,
    seed_ptr,
    n_elems,
    seed,
    p,
    inv_keep,
    UPDATE_GX: tl.constexpr,
    WRITE_XDROP: tl.constexpr,
    USE_SEED_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)
    eff_seed = (tl.load(seed_ptr).to(tl.int32) * 1664525 + seed * 1013904223).to(tl.int32) if USE_SEED_PTR else seed
    r0, r1, r2, r3 = tl.rand4x(eff_seed, (pid * BLOCK + idx).to(tl.int32), n_rounds=7)

    o0 = base + idx
    o1 = base + BLOCK + idx
    o2 = base + 2 * BLOCK + idx
    o3 = base + 3 * BLOCK + idx
    m0 = o0 < n_elems
    m1 = o1 < n_elems
    m2 = o2 < n_elems
    m3 = o3 < n_elems
    k0 = r0 >= p
    k1 = r1 >= p
    k2 = r2 >= p
    k3 = r3 >= p

    if UPDATE_GX:
        gxb0 = tl.load(gx_base_ptr + o0, mask=m0).to(tl.float32)
        gxd0 = tl.load(gx_drop_ptr + o0, mask=m0).to(tl.float32)
        gxb1 = tl.load(gx_base_ptr + o1, mask=m1).to(tl.float32)
        gxd1 = tl.load(gx_drop_ptr + o1, mask=m1).to(tl.float32)
        gxb2 = tl.load(gx_base_ptr + o2, mask=m2).to(tl.float32)
        gxd2 = tl.load(gx_drop_ptr + o2, mask=m2).to(tl.float32)
        gxb3 = tl.load(gx_base_ptr + o3, mask=m3).to(tl.float32)
        gxd3 = tl.load(gx_drop_ptr + o3, mask=m3).to(tl.float32)
        tl.store(gx_base_ptr + o0, gxb0 + tl.where(k0, gxd0 * inv_keep, 0.0), mask=m0)
        tl.store(gx_base_ptr + o1, gxb1 + tl.where(k1, gxd1 * inv_keep, 0.0), mask=m1)
        tl.store(gx_base_ptr + o2, gxb2 + tl.where(k2, gxd2 * inv_keep, 0.0), mask=m2)
        tl.store(gx_base_ptr + o3, gxb3 + tl.where(k3, gxd3 * inv_keep, 0.0), mask=m3)
    if WRITE_XDROP:
        x0 = tl.load(x_ptr + o0, mask=m0).to(tl.float32)
        x1 = tl.load(x_ptr + o1, mask=m1).to(tl.float32)
        x2 = tl.load(x_ptr + o2, mask=m2).to(tl.float32)
        x3 = tl.load(x_ptr + o3, mask=m3).to(tl.float32)
        tl.store(x_drop_out_ptr + o0, tl.where(k0, x0 * inv_keep, 0.0), mask=m0)
        tl.store(x_drop_out_ptr + o1, tl.where(k1, x1 * inv_keep, 0.0), mask=m1)
        tl.store(x_drop_out_ptr + o2, tl.where(k2, x2 * inv_keep, 0.0), mask=m2)
        tl.store(x_drop_out_ptr + o3, tl.where(k3, x3 * inv_keep, 0.0), mask=m3)


@triton.jit(do_not_specialize=["n_elems", "seed1", "seed2", "p", "inv_keep"])
def _philox_dual_dropout_fwd_kernel(
    x_ptr,
    out1_ptr,
    out2_ptr,
    seed_ptr,
    n_elems,
    seed1,
    seed2,
    p,
    inv_keep,
    USE_SEED_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)
    rng_idx = (pid * BLOCK + idx).to(tl.int32)
    if USE_SEED_PTR:
        base_s = tl.load(seed_ptr).to(tl.int32)
        s1 = (base_s * 1664525 + seed1 * 1013904223).to(tl.int32)
        s2 = (base_s * 1664525 + seed2 * 1013904223).to(tl.int32)
    else:
        s1 = seed1
        s2 = seed2
    r10, r11, r12, r13 = tl.rand4x(s1, rng_idx, n_rounds=7)
    r20, r21, r22, r23 = tl.rand4x(s2, rng_idx, n_rounds=7)

    o0 = base + idx
    o1 = base + BLOCK + idx
    o2 = base + 2 * BLOCK + idx
    o3 = base + 3 * BLOCK + idx
    m0 = o0 < n_elems
    m1 = o1 < n_elems
    m2 = o2 < n_elems
    m3 = o3 < n_elems

    x0 = tl.load(x_ptr + o0, mask=m0)
    x1 = tl.load(x_ptr + o1, mask=m1)
    x2 = tl.load(x_ptr + o2, mask=m2)
    x3 = tl.load(x_ptr + o3, mask=m3)
    xs0 = x0.to(tl.float32) * inv_keep
    xs1 = x1.to(tl.float32) * inv_keep
    xs2 = x2.to(tl.float32) * inv_keep
    xs3 = x3.to(tl.float32) * inv_keep

    tl.store(out1_ptr + o0, tl.where(r10 >= p, xs0, 0.0).to(x0.dtype), mask=m0)
    tl.store(out1_ptr + o1, tl.where(r11 >= p, xs1, 0.0).to(x1.dtype), mask=m1)
    tl.store(out1_ptr + o2, tl.where(r12 >= p, xs2, 0.0).to(x2.dtype), mask=m2)
    tl.store(out1_ptr + o3, tl.where(r13 >= p, xs3, 0.0).to(x3.dtype), mask=m3)
    tl.store(out2_ptr + o0, tl.where(r20 >= p, xs0, 0.0).to(x0.dtype), mask=m0)
    tl.store(out2_ptr + o1, tl.where(r21 >= p, xs1, 0.0).to(x1.dtype), mask=m1)
    tl.store(out2_ptr + o2, tl.where(r22 >= p, xs2, 0.0).to(x2.dtype), mask=m2)
    tl.store(out2_ptr + o3, tl.where(r23 >= p, xs3, 0.0).to(x3.dtype), mask=m3)


@triton.jit(do_not_specialize=["n_elems", "seed1", "seed2", "p", "inv_keep"])
def _philox_dual_dropout_bwd_recomp_kernel(
    x_ptr,
    gx_ptr,
    gxd1_ptr,
    gxd2_ptr,
    xd1_out_ptr,
    xd2_out_ptr,
    seed_ptr,
    n_elems,
    seed1,
    seed2,
    p,
    inv_keep,
    UPDATE_GX: tl.constexpr,
    WRITE_XD1: tl.constexpr,
    WRITE_XD2: tl.constexpr,
    USE_SEED_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)
    rng_idx = (pid * BLOCK + idx).to(tl.int32)
    if USE_SEED_PTR:
        base_s = tl.load(seed_ptr).to(tl.int32)
        s1 = (base_s * 1664525 + seed1 * 1013904223).to(tl.int32)
        s2 = (base_s * 1664525 + seed2 * 1013904223).to(tl.int32)
    else:
        s1 = seed1
        s2 = seed2
    r10, r11, r12, r13 = tl.rand4x(s1, rng_idx, n_rounds=7)
    r20, r21, r22, r23 = tl.rand4x(s2, rng_idx, n_rounds=7)

    o0 = base + idx
    o1 = base + BLOCK + idx
    o2 = base + 2 * BLOCK + idx
    o3 = base + 3 * BLOCK + idx
    m0 = o0 < n_elems
    m1 = o1 < n_elems
    m2 = o2 < n_elems
    m3 = o3 < n_elems

    k10, k11, k12, k13 = r10 >= p, r11 >= p, r12 >= p, r13 >= p
    k20, k21, k22, k23 = r20 >= p, r21 >= p, r22 >= p, r23 >= p

    if UPDATE_GX:
        gx0 = tl.load(gx_ptr + o0, mask=m0).to(tl.float32)
        gx1 = tl.load(gx_ptr + o1, mask=m1).to(tl.float32)
        gx2 = tl.load(gx_ptr + o2, mask=m2).to(tl.float32)
        gx3 = tl.load(gx_ptr + o3, mask=m3).to(tl.float32)
        d10 = tl.load(gxd1_ptr + o0, mask=m0).to(tl.float32)
        d11 = tl.load(gxd1_ptr + o1, mask=m1).to(tl.float32)
        d12 = tl.load(gxd1_ptr + o2, mask=m2).to(tl.float32)
        d13 = tl.load(gxd1_ptr + o3, mask=m3).to(tl.float32)
        d20 = tl.load(gxd2_ptr + o0, mask=m0).to(tl.float32)
        d21 = tl.load(gxd2_ptr + o1, mask=m1).to(tl.float32)
        d22 = tl.load(gxd2_ptr + o2, mask=m2).to(tl.float32)
        d23 = tl.load(gxd2_ptr + o3, mask=m3).to(tl.float32)
        gx0 += tl.where(k10, d10 * inv_keep, 0.0) + tl.where(k20, d20 * inv_keep, 0.0)
        gx1 += tl.where(k11, d11 * inv_keep, 0.0) + tl.where(k21, d21 * inv_keep, 0.0)
        gx2 += tl.where(k12, d12 * inv_keep, 0.0) + tl.where(k22, d22 * inv_keep, 0.0)
        gx3 += tl.where(k13, d13 * inv_keep, 0.0) + tl.where(k23, d23 * inv_keep, 0.0)
        tl.store(gx_ptr + o0, gx0, mask=m0)
        tl.store(gx_ptr + o1, gx1, mask=m1)
        tl.store(gx_ptr + o2, gx2, mask=m2)
        tl.store(gx_ptr + o3, gx3, mask=m3)
    if WRITE_XD1 or WRITE_XD2:
        xs0 = tl.load(x_ptr + o0, mask=m0).to(tl.float32) * inv_keep
        xs1 = tl.load(x_ptr + o1, mask=m1).to(tl.float32) * inv_keep
        xs2 = tl.load(x_ptr + o2, mask=m2).to(tl.float32) * inv_keep
        xs3 = tl.load(x_ptr + o3, mask=m3).to(tl.float32) * inv_keep
        if WRITE_XD1:
            tl.store(xd1_out_ptr + o0, tl.where(k10, xs0, 0.0), mask=m0)
            tl.store(xd1_out_ptr + o1, tl.where(k11, xs1, 0.0), mask=m1)
            tl.store(xd1_out_ptr + o2, tl.where(k12, xs2, 0.0), mask=m2)
            tl.store(xd1_out_ptr + o3, tl.where(k13, xs3, 0.0), mask=m3)
        if WRITE_XD2:
            tl.store(xd2_out_ptr + o0, tl.where(k20, xs0, 0.0), mask=m0)
            tl.store(xd2_out_ptr + o1, tl.where(k21, xs1, 0.0), mask=m1)
            tl.store(xd2_out_ptr + o2, tl.where(k22, xs2, 0.0), mask=m2)
            tl.store(xd2_out_ptr + o3, tl.where(k23, xs3, 0.0), mask=m3)


@triton.jit(do_not_specialize=["n_elems", "seed1", "seed2", "seed3", "p", "inv_keep"])
def _philox_triple_dropout_fwd_kernel(
    x_ptr,
    out1_ptr,
    out2_ptr,
    out3_ptr,
    seed_ptr,
    n_elems,
    seed1,
    seed2,
    seed3,
    p,
    inv_keep,
    USE_SEED_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)
    rng_idx = (pid * BLOCK + idx).to(tl.int32)
    if USE_SEED_PTR:
        base_s = tl.load(seed_ptr).to(tl.int32)
        s1 = (base_s * 1664525 + seed1 * 1013904223).to(tl.int32)
        s2 = (base_s * 1664525 + seed2 * 1013904223).to(tl.int32)
        s3 = (base_s * 1664525 + seed3 * 1013904223).to(tl.int32)
    else:
        s1, s2, s3 = seed1, seed2, seed3
    r10, r11, r12, r13 = tl.rand4x(s1, rng_idx, n_rounds=7)
    r20, r21, r22, r23 = tl.rand4x(s2, rng_idx, n_rounds=7)
    r30, r31, r32, r33 = tl.rand4x(s3, rng_idx, n_rounds=7)

    o0 = base + idx
    o1 = base + BLOCK + idx
    o2 = base + 2 * BLOCK + idx
    o3 = base + 3 * BLOCK + idx
    m0 = o0 < n_elems
    m1 = o1 < n_elems
    m2 = o2 < n_elems
    m3 = o3 < n_elems

    x0 = tl.load(x_ptr + o0, mask=m0)
    x1 = tl.load(x_ptr + o1, mask=m1)
    x2 = tl.load(x_ptr + o2, mask=m2)
    x3 = tl.load(x_ptr + o3, mask=m3)
    xs0 = x0.to(tl.float32) * inv_keep
    xs1 = x1.to(tl.float32) * inv_keep
    xs2 = x2.to(tl.float32) * inv_keep
    xs3 = x3.to(tl.float32) * inv_keep

    tl.store(out1_ptr + o0, tl.where(r10 >= p, xs0, 0.0).to(x0.dtype), mask=m0)
    tl.store(out1_ptr + o1, tl.where(r11 >= p, xs1, 0.0).to(x1.dtype), mask=m1)
    tl.store(out1_ptr + o2, tl.where(r12 >= p, xs2, 0.0).to(x2.dtype), mask=m2)
    tl.store(out1_ptr + o3, tl.where(r13 >= p, xs3, 0.0).to(x3.dtype), mask=m3)
    tl.store(out2_ptr + o0, tl.where(r20 >= p, xs0, 0.0).to(x0.dtype), mask=m0)
    tl.store(out2_ptr + o1, tl.where(r21 >= p, xs1, 0.0).to(x1.dtype), mask=m1)
    tl.store(out2_ptr + o2, tl.where(r22 >= p, xs2, 0.0).to(x2.dtype), mask=m2)
    tl.store(out2_ptr + o3, tl.where(r23 >= p, xs3, 0.0).to(x3.dtype), mask=m3)
    tl.store(out3_ptr + o0, tl.where(r30 >= p, xs0, 0.0).to(x0.dtype), mask=m0)
    tl.store(out3_ptr + o1, tl.where(r31 >= p, xs1, 0.0).to(x1.dtype), mask=m1)
    tl.store(out3_ptr + o2, tl.where(r32 >= p, xs2, 0.0).to(x2.dtype), mask=m2)
    tl.store(out3_ptr + o3, tl.where(r33 >= p, xs3, 0.0).to(x3.dtype), mask=m3)


@triton.jit(do_not_specialize=["n_elems", "seed1", "seed2", "seed3", "p", "inv_keep"])
def _philox_triple_dropout_bwd_recomp_kernel(
    x_ptr,
    gx_ptr,
    gxd1_ptr,
    gxd2_ptr,
    gxd3_ptr,
    xd1_out_ptr,
    xd2_out_ptr,
    xd3_out_ptr,
    seed_ptr,
    n_elems,
    seed1,
    seed2,
    seed3,
    p,
    inv_keep,
    UPDATE_GX: tl.constexpr,
    WRITE_XD1: tl.constexpr,
    WRITE_XD2: tl.constexpr,
    WRITE_XD3: tl.constexpr,
    USE_SEED_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)
    rng_idx = (pid * BLOCK + idx).to(tl.int32)
    if USE_SEED_PTR:
        base_s = tl.load(seed_ptr).to(tl.int32)
        s1 = (base_s * 1664525 + seed1 * 1013904223).to(tl.int32)
        s2 = (base_s * 1664525 + seed2 * 1013904223).to(tl.int32)
        s3 = (base_s * 1664525 + seed3 * 1013904223).to(tl.int32)
    else:
        s1, s2, s3 = seed1, seed2, seed3
    r10, r11, r12, r13 = tl.rand4x(s1, rng_idx, n_rounds=7)
    r20, r21, r22, r23 = tl.rand4x(s2, rng_idx, n_rounds=7)
    r30, r31, r32, r33 = tl.rand4x(s3, rng_idx, n_rounds=7)

    o0 = base + idx
    o1 = base + BLOCK + idx
    o2 = base + 2 * BLOCK + idx
    o3 = base + 3 * BLOCK + idx
    m0 = o0 < n_elems
    m1 = o1 < n_elems
    m2 = o2 < n_elems
    m3 = o3 < n_elems

    k10, k11, k12, k13 = r10 >= p, r11 >= p, r12 >= p, r13 >= p
    k20, k21, k22, k23 = r20 >= p, r21 >= p, r22 >= p, r23 >= p
    k30, k31, k32, k33 = r30 >= p, r31 >= p, r32 >= p, r33 >= p

    if UPDATE_GX:
        gx0 = tl.load(gx_ptr + o0, mask=m0).to(tl.float32)
        gx1 = tl.load(gx_ptr + o1, mask=m1).to(tl.float32)
        gx2 = tl.load(gx_ptr + o2, mask=m2).to(tl.float32)
        gx3 = tl.load(gx_ptr + o3, mask=m3).to(tl.float32)
        d10 = tl.load(gxd1_ptr + o0, mask=m0).to(tl.float32)
        d11 = tl.load(gxd1_ptr + o1, mask=m1).to(tl.float32)
        d12 = tl.load(gxd1_ptr + o2, mask=m2).to(tl.float32)
        d13 = tl.load(gxd1_ptr + o3, mask=m3).to(tl.float32)
        d20 = tl.load(gxd2_ptr + o0, mask=m0).to(tl.float32)
        d21 = tl.load(gxd2_ptr + o1, mask=m1).to(tl.float32)
        d22 = tl.load(gxd2_ptr + o2, mask=m2).to(tl.float32)
        d23 = tl.load(gxd2_ptr + o3, mask=m3).to(tl.float32)
        d30 = tl.load(gxd3_ptr + o0, mask=m0).to(tl.float32)
        d31 = tl.load(gxd3_ptr + o1, mask=m1).to(tl.float32)
        d32 = tl.load(gxd3_ptr + o2, mask=m2).to(tl.float32)
        d33 = tl.load(gxd3_ptr + o3, mask=m3).to(tl.float32)
        gx0 += (
            tl.where(k10, d10 * inv_keep, 0.0)
            + tl.where(k20, d20 * inv_keep, 0.0)
            + tl.where(k30, d30 * inv_keep, 0.0)
        )
        gx1 += (
            tl.where(k11, d11 * inv_keep, 0.0)
            + tl.where(k21, d21 * inv_keep, 0.0)
            + tl.where(k31, d31 * inv_keep, 0.0)
        )
        gx2 += (
            tl.where(k12, d12 * inv_keep, 0.0)
            + tl.where(k22, d22 * inv_keep, 0.0)
            + tl.where(k32, d32 * inv_keep, 0.0)
        )
        gx3 += (
            tl.where(k13, d13 * inv_keep, 0.0)
            + tl.where(k23, d23 * inv_keep, 0.0)
            + tl.where(k33, d33 * inv_keep, 0.0)
        )
        tl.store(gx_ptr + o0, gx0, mask=m0)
        tl.store(gx_ptr + o1, gx1, mask=m1)
        tl.store(gx_ptr + o2, gx2, mask=m2)
        tl.store(gx_ptr + o3, gx3, mask=m3)
    if WRITE_XD1 or WRITE_XD2 or WRITE_XD3:
        xs0 = tl.load(x_ptr + o0, mask=m0).to(tl.float32) * inv_keep
        xs1 = tl.load(x_ptr + o1, mask=m1).to(tl.float32) * inv_keep
        xs2 = tl.load(x_ptr + o2, mask=m2).to(tl.float32) * inv_keep
        xs3 = tl.load(x_ptr + o3, mask=m3).to(tl.float32) * inv_keep
        if WRITE_XD1:
            tl.store(xd1_out_ptr + o0, tl.where(k10, xs0, 0.0), mask=m0)
            tl.store(xd1_out_ptr + o1, tl.where(k11, xs1, 0.0), mask=m1)
            tl.store(xd1_out_ptr + o2, tl.where(k12, xs2, 0.0), mask=m2)
            tl.store(xd1_out_ptr + o3, tl.where(k13, xs3, 0.0), mask=m3)
        if WRITE_XD2:
            tl.store(xd2_out_ptr + o0, tl.where(k20, xs0, 0.0), mask=m0)
            tl.store(xd2_out_ptr + o1, tl.where(k21, xs1, 0.0), mask=m1)
            tl.store(xd2_out_ptr + o2, tl.where(k22, xs2, 0.0), mask=m2)
            tl.store(xd2_out_ptr + o3, tl.where(k23, xs3, 0.0), mask=m3)
        if WRITE_XD3:
            tl.store(xd3_out_ptr + o0, tl.where(k30, xs0, 0.0), mask=m0)
            tl.store(xd3_out_ptr + o1, tl.where(k31, xs1, 0.0), mask=m1)
            tl.store(xd3_out_ptr + o2, tl.where(k32, xs2, 0.0), mask=m2)
            tl.store(xd3_out_ptr + o3, tl.where(k33, xs3, 0.0), mask=m3)


@triton.jit(do_not_specialize=["n_elems", "seed", "p", "inv_keep"])
def _attn_gate_mul_bwd_kernel(
    a_ptr,
    g_ptr,
    dy_ptr,
    dy_drop_ptr,
    da_ptr,
    dg_ptr,
    gated_ptr,
    seed_ptr,
    n_elems,
    seed,
    p,
    inv_keep,
    WRITE_GATED: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    USE_SEED_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)

    if HAS_DROPOUT:
        eff_seed = (tl.load(seed_ptr).to(tl.int32) * 1664525 + seed * 1013904223).to(tl.int32) if USE_SEED_PTR else seed
        r0, r1, r2, r3 = tl.rand4x(eff_seed, (pid * BLOCK + idx).to(tl.int32), n_rounds=7)

    for k in tl.static_range(4):
        offs = base + k * BLOCK + idx
        mask = offs < n_elems
        a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask).to(tl.float32)
        s = tl.sigmoid(g)
        if HAS_DROPOUT:
            r = r0 if k == 0 else (r1 if k == 1 else (r2 if k == 2 else r3))
            keep = r >= p
            dyd = tl.load(dy_drop_ptr + offs, mask=mask).to(tl.float32)
            dy = dy + tl.where(keep, dyd * inv_keep, 0.0)
            tl.store(da_ptr + offs, dy * s, mask=mask)
            tl.store(dg_ptr + offs, dy * a * s * (1.0 - s), mask=mask)
            if WRITE_GATED:
                tl.store(gated_ptr + offs, tl.where(keep, a * s * inv_keep, 0.0), mask=mask)
        else:
            tl.store(da_ptr + offs, dy * s, mask=mask)
            tl.store(dg_ptr + offs, dy * a * s * (1.0 - s), mask=mask)
            if WRITE_GATED:
                tl.store(gated_ptr + offs, a * s, mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _silu_mul_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)
    o0 = base + idx
    o1 = base + BLOCK + idx
    o2 = base + 2 * BLOCK + idx
    o3 = base + 3 * BLOCK + idx
    m0 = o0 < n_elems
    m1 = o1 < n_elems
    m2 = o2 < n_elems
    m3 = o3 < n_elems

    g0 = tl.load(gate_ptr + o0, mask=m0).to(tl.float32)
    u0 = tl.load(up_ptr + o0, mask=m0).to(tl.float32)
    tl.store(out_ptr + o0, g0 * tl.sigmoid(g0) * u0, mask=m0)
    g1 = tl.load(gate_ptr + o1, mask=m1).to(tl.float32)
    u1 = tl.load(up_ptr + o1, mask=m1).to(tl.float32)
    tl.store(out_ptr + o1, g1 * tl.sigmoid(g1) * u1, mask=m1)
    g2 = tl.load(gate_ptr + o2, mask=m2).to(tl.float32)
    u2 = tl.load(up_ptr + o2, mask=m2).to(tl.float32)
    tl.store(out_ptr + o2, g2 * tl.sigmoid(g2) * u2, mask=m2)
    g3 = tl.load(gate_ptr + o3, mask=m3).to(tl.float32)
    u3 = tl.load(up_ptr + o3, mask=m3).to(tl.float32)
    tl.store(out_ptr + o3, g3 * tl.sigmoid(g3) * u3, mask=m3)


@triton.jit(do_not_specialize=["n_elems", "seed", "p", "inv_keep"])
def _silu_mul_bwd_recomp_kernel(
    gate_ptr,
    up_ptr,
    dact_ptr,
    dact_drop_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    seed_ptr,
    n_elems,
    seed,
    p,
    inv_keep,
    WRITE_ACT: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    USE_SEED_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (4 * BLOCK)
    idx = tl.arange(0, BLOCK)
    if HAS_DROPOUT:
        eff_seed = (tl.load(seed_ptr).to(tl.int32) * 1664525 + seed * 1013904223).to(tl.int32) if USE_SEED_PTR else seed
        r0, r1, r2, r3 = tl.rand4x(eff_seed, (pid * BLOCK + idx).to(tl.int32), n_rounds=7)

    for k in tl.static_range(4):
        offs = base + k * BLOCK + idx
        mask = offs < n_elems
        g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask).to(tl.float32)
        dact = tl.load(dact_ptr + offs, mask=mask).to(tl.float32)
        s = tl.sigmoid(g)
        silu_g = g * s
        if HAS_DROPOUT:
            r = r0 if k == 0 else (r1 if k == 1 else (r2 if k == 2 else r3))
            keep = r >= p
            dact_d = tl.load(dact_drop_ptr + offs, mask=mask).to(tl.float32)
            dact = dact + tl.where(keep, dact_d * inv_keep, 0.0)
            tl.store(dgate_ptr + offs, dact * u * (s * (1.0 + g * (1.0 - s))), mask=mask)
            tl.store(dup_ptr + offs, dact * silu_g, mask=mask)
            if WRITE_ACT:
                tl.store(act_ptr + offs, tl.where(keep, silu_g * u * inv_keep, 0.0), mask=mask)
        else:
            tl.store(dgate_ptr + offs, dact * u * (s * (1.0 + g * (1.0 - s))), mask=mask)
            tl.store(dup_ptr + offs, dact * silu_g, mask=mask)
            if WRITE_ACT:
                tl.store(act_ptr + offs, silu_g * u, mask=mask)


class _FusedAttnGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        orig_shape = gate.shape
        a = attn_out.contiguous().view(-1)
        g = gate.contiguous().view(-1)
        out = torch.empty_like(g)
        n_elems = g.numel()
        block = 2048
        _attn_gate_mul_fwd_kernel[(triton.cdiv(n_elems, block),)](a, g, out, n_elems, BLOCK=block, num_warps=8)
        ctx.save_for_backward(a, g)
        ctx.attn_shape = attn_out.shape
        ctx.gate_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, g = ctx.saved_tensors
        dy = grad_out.contiguous().view(-1)
        da = torch.empty_like(a)
        dg = torch.empty_like(g)
        n_elems = g.numel()
        block = 1024
        _attn_gate_mul_bwd_kernel[(triton.cdiv(n_elems, 4 * block),)](
            a,
            g,
            dy,
            dy,
            da,
            dg,
            a,
            a,
            n_elems,
            0,
            0.0,
            1.0,
            WRITE_GATED=False,
            HAS_DROPOUT=False,
            USE_SEED_PTR=False,
            BLOCK=block,
            num_warps=8,
        )
        return da.view(ctx.attn_shape), dg.view(ctx.gate_shape)


def fused_attn_gate_mul(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attn_out.reshape(gate.shape) * sigmoid(gate)`` in one pass, recomputing sigmoid in backward."""
    if attn_out.is_cuda and attn_out.dtype != torch.float64 and gate.numel() > 0:
        return _FusedAttnGateMul.apply(attn_out, gate)
    return attn_out.reshape(gate.shape) * torch.sigmoid(gate)


def _draw_philox_seed() -> int:
    """Draw a deterministic int32 Philox seed from PyTorch's CPU RNG (zero CUDA sync, preserved by checkpointing)."""
    return int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())


_ACTIVE_GRAPH_SEED: torch.Tensor | None = None
_ACTIVE_GRAPH_SALT: int = 0


@contextlib.contextmanager
def graph_seed_context(seed_buf: torch.Tensor):
    """Route Philox dropout seeds through a 1-element CUDA int32 buffer so CUDA graphs draw fresh masks each step."""
    global _ACTIVE_GRAPH_SEED, _ACTIVE_GRAPH_SALT
    prev_seed, prev_salt = _ACTIVE_GRAPH_SEED, _ACTIVE_GRAPH_SALT
    _ACTIVE_GRAPH_SEED = seed_buf
    _ACTIVE_GRAPH_SALT = 0
    try:
        yield
    finally:
        _ACTIVE_GRAPH_SEED, _ACTIVE_GRAPH_SALT = prev_seed, prev_salt


def reset_graph_salt() -> None:
    """Reset the deterministic per-op salt counter at the top of a graphed stack forward."""
    global _ACTIVE_GRAPH_SALT
    _ACTIVE_GRAPH_SALT = 0


def _next_seed() -> tuple[int, torch.Tensor | None]:
    global _ACTIVE_GRAPH_SALT
    if _ACTIVE_GRAPH_SEED is not None:
        _ACTIVE_GRAPH_SALT += 1
        return _ACTIVE_GRAPH_SALT, _ACTIVE_GRAPH_SEED
    return _draw_philox_seed(), None


@dataclass
class _OffloadSlot:
    host_g: torch.Tensor | None
    host_u: torch.Tensor | None
    ev_d2h: torch.cuda.Event
    device: torch.device
    prefetch_started: bool = False
    gpu_g: torch.Tensor | None = None
    gpu_u: torch.Tensor | None = None
    ev_h2d: torch.cuda.Event | None = None


_PINNED_POOL_KEY: tuple[tuple[int, ...], torch.dtype] | None = None
_PINNED_POOL_FREE: list[tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None]] = []
_OFFLOAD_STREAMS: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}
_ACTIVE_OFFLOAD: OffloadSession | None = None


def _get_offload_streams(device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    streams = _OFFLOAD_STREAMS.get(idx)
    if streams is None:
        streams = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
        _OFFLOAD_STREAMS[idx] = streams
    return streams


def _acquire_pinned_pair(
    shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None]:
    global _PINNED_POOL_KEY, _PINNED_POOL_FREE
    key = (shape, dtype)
    if key != _PINNED_POOL_KEY:
        _PINNED_POOL_FREE.clear()
        _PINNED_POOL_KEY = key
    if _PINNED_POOL_FREE:
        return _PINNED_POOL_FREE.pop()
    return (
        torch.empty(shape, dtype=dtype, pin_memory=True),
        torch.empty(shape, dtype=dtype, pin_memory=True),
        None,
    )


def _release_pinned_pair(
    host_g: torch.Tensor, host_u: torch.Tensor, ev_h2d: torch.cuda.Event | None
) -> None:
    if (tuple(host_g.shape), host_g.dtype) == _PINNED_POOL_KEY:
        _PINNED_POOL_FREE.append((host_g, host_u, ev_h2d))


class OffloadSession:
    """Per-step async PCIe D2H offload and lookahead H2D prefetch coordinator for MLP ``(gate, up)`` pairs."""

    def __init__(self, device: torch.device, max_inflight_d2h: int = 2, prefetch_lookahead: int = 2) -> None:
        self.device = device
        self.d2h_stream, self.h2d_stream = _get_offload_streams(device)
        self.max_inflight_d2h = max_inflight_d2h
        self.prefetch_lookahead = prefetch_lookahead
        self.slots: list[_OffloadSlot] = []
        self._inflight_d2h: list[torch.cuda.Event] = []

    def offload_pair(self, g2d: torch.Tensor, u2d: torch.Tensor) -> int:
        compute_stream = torch.cuda.current_stream(self.device)
        # Bound GPU blocks held by record_stream(d2h_stream) so the caching allocator reclaims completed D2H buffers.
        if len(self._inflight_d2h) >= self.max_inflight_d2h:
            self._inflight_d2h[-self.max_inflight_d2h].synchronize()
        host_g, host_u, prev_ev_h2d = _acquire_pinned_pair(tuple(g2d.shape), g2d.dtype)
        ev_ready = torch.cuda.Event()
        ev_ready.record(compute_stream)
        with torch.cuda.stream(self.d2h_stream):
            if prev_ev_h2d is not None:
                self.d2h_stream.wait_event(prev_ev_h2d)
            self.d2h_stream.wait_event(ev_ready)
            host_g.copy_(g2d, non_blocking=True)
            host_u.copy_(u2d, non_blocking=True)
            ev_d2h = torch.cuda.Event()
            ev_d2h.record(self.d2h_stream)
        g2d.record_stream(self.d2h_stream)
        u2d.record_stream(self.d2h_stream)
        self._inflight_d2h.append(ev_d2h)
        self.slots.append(_OffloadSlot(host_g=host_g, host_u=host_u, ev_d2h=ev_d2h, device=self.device))
        return len(self.slots) - 1

    def prefetch(self, slot_idx: int) -> None:
        if slot_idx < 0 or slot_idx >= len(self.slots):
            return
        slot = self.slots[slot_idx]
        if slot.prefetch_started or slot.host_g is None or slot.host_u is None:
            return
        slot.prefetch_started = True
        with torch.cuda.stream(self.h2d_stream):
            self.h2d_stream.wait_event(slot.ev_d2h)
            gpu_g = torch.empty(slot.host_g.shape, dtype=slot.host_g.dtype, device=slot.device)
            gpu_u = torch.empty(slot.host_u.shape, dtype=slot.host_u.dtype, device=slot.device)
            gpu_g.copy_(slot.host_g, non_blocking=True)
            gpu_u.copy_(slot.host_u, non_blocking=True)
            ev_h2d = torch.cuda.Event()
            ev_h2d.record(self.h2d_stream)
        slot.gpu_g = gpu_g
        slot.gpu_u = gpu_u
        slot.ev_h2d = ev_h2d

    def prefetch_initial(self) -> None:
        n = len(self.slots)
        for k in range(1, self.prefetch_lookahead + 1):
            self.prefetch(n - k)

    def retrieve_pair(self, slot_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.prefetch(slot_idx)
        for k in range(1, self.prefetch_lookahead + 1):
            self.prefetch(slot_idx - k)
        slot = self.slots[slot_idx]
        compute_stream = torch.cuda.current_stream(self.device)
        assert slot.ev_h2d is not None and slot.gpu_g is not None and slot.gpu_u is not None
        compute_stream.wait_event(slot.ev_h2d)
        gpu_g, gpu_u = slot.gpu_g, slot.gpu_u
        gpu_g.record_stream(compute_stream)
        gpu_u.record_stream(compute_stream)
        slot.gpu_g = None
        slot.gpu_u = None
        if slot.host_g is not None and slot.host_u is not None:
            _release_pinned_pair(slot.host_g, slot.host_u, slot.ev_h2d)
            slot.host_g = None
            slot.host_u = None
        return gpu_g, gpu_u


@contextlib.contextmanager
def offload_session_context(session: OffloadSession | None):
    """Attach an :class:`OffloadSession` for the duration of a single forward pass."""
    global _ACTIVE_OFFLOAD
    prev = _ACTIVE_OFFLOAD
    _ACTIVE_OFFLOAD = session
    try:
        yield session
    finally:
        _ACTIVE_OFFLOAD = prev


def _linear_fwd_2d(
    x2d: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor | None,
    lora_b: torch.Tensor | None,
    scaling: float,
    dropout_p: float = 0.0,
    inplace_dropout: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, int, torch.Tensor | None]:
    dtype = x2d.dtype
    w = base_w if base_w.dtype == dtype else base_w.to(dtype)
    if base_b is None:
        out = torch.mm(x2d, w.t())
    else:
        bias = base_b if base_b.dtype == dtype else base_b.to(dtype)
        out = torch.addmm(bias, x2d, w.t())
    h = None
    seed = 0
    seed_buf: torch.Tensor | None = None
    if lora_a is not None and lora_b is not None:
        a = lora_a if lora_a.dtype == dtype else lora_a.to(dtype)
        b = lora_b if lora_b.dtype == dtype else lora_b.to(dtype)
        if dropout_p > 0.0:
            seed, seed_buf = _next_seed()
            inv_keep = 1.0 / (1.0 - dropout_p)
            x_lora = x2d if inplace_dropout else torch.empty_like(x2d)
            n_elems = x2d.numel()
            block = 1024
            _philox_dropout_fwd_kernel[(triton.cdiv(n_elems, 4 * block),)](
                x2d.view(-1),
                x_lora.view(-1),
                seed_buf if seed_buf is not None else x2d,
                n_elems,
                seed,
                dropout_p,
                inv_keep,
                USE_SEED_PTR=seed_buf is not None,
                BLOCK=block,
                num_warps=8,
            )
            h = torch.mm(x_lora, a.t())
            if not inplace_dropout:
                del x_lora
        else:
            h = torch.mm(x2d, a.t())
        out.addmm_(h, b.t(), beta=1.0, alpha=scaling)
    return out, h, seed, seed_buf


def _linear_bwd_2d_dinput(
    dy2d: torch.Tensor,
    base_w: torch.Tensor,
    lora_a: torch.Tensor | None,
    lora_b: torch.Tensor | None,
    h: torch.Tensor | None,
    scaling: float,
    needs_b: bool,
    needs_a: bool,
    dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``grad_in_base`` (or combined when ``dropout_p == 0``), ``grad_in_drop`` (only when ``dropout_p > 0``),
    ``grad_h`` (scaled), and ``grad_lora_b`` without needing ``x2d`` yet."""
    dtype = dy2d.dtype
    w = base_w if base_w.dtype == dtype else base_w.to(dtype)
    grad_h = None
    grad_lb = None
    if lora_a is not None and lora_b is not None:
        b = lora_b if lora_b.dtype == dtype else lora_b.to(dtype)
        grad_h = torch.mm(dy2d, b)
        grad_h.mul_(scaling)
        if needs_b:
            grad_lb = torch.mm(dy2d.t(), h)
            grad_lb.mul_(scaling)
            if grad_lb.dtype != lora_b.dtype:
                grad_lb = grad_lb.to(lora_b.dtype)
    grad_in = torch.mm(dy2d, w)
    grad_in_drop = None
    if grad_h is not None and lora_a is not None:
        a = lora_a if lora_a.dtype == dtype else lora_a.to(dtype)
        if dropout_p > 0.0:
            grad_in_drop = torch.mm(grad_h, a)
        else:
            grad_in.addmm_(grad_h, a, beta=1.0, alpha=1.0)
    return grad_in, grad_in_drop, (grad_h if needs_a else None), grad_lb


class _FusedSiluMulLinear(torch.autograd.Function):
    """Fuses ``silu(gate) * up`` with ``down_proj`` (plain or LoRA, with stateless Philox dropout when ``p > 0``) so
    the ``[N, intermediate]`` activated buffer is freed immediately after forward and recomputed in backward."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a: torch.Tensor | None,
        lora_b: torch.Tensor | None,
        scaling: float,
        dropout_p: float,
        offload: bool,
    ) -> torch.Tensor:
        orig_shape = gate.shape
        g2d = _as_2d_contiguous(gate)
        u2d = _as_2d_contiguous(up)
        n_elems = g2d.numel()
        act = torch.empty_like(g2d)
        block = 1024
        _silu_mul_fwd_kernel[(triton.cdiv(n_elems, 4 * block),)](
            g2d.view(-1), u2d.view(-1), act.view(-1), n_elems, BLOCK=block, num_warps=8
        )
        out, h, seed, seed_buf = _linear_fwd_2d(
            act, base_w, base_b, lora_a, lora_b, scaling, dropout_p=dropout_p, inplace_dropout=True
        )
        del act

        has_lora = lora_a is not None and lora_b is not None
        session = _ACTIVE_OFFLOAD if (offload and _ACTIVE_OFFLOAD is not None) else None
        if session is not None:
            slot_idx = session.offload_pair(g2d, u2d)
            if has_lora:
                ctx.save_for_backward(base_w, lora_a, lora_b, h)
            else:
                ctx.save_for_backward(base_w)
            ctx.offload_session = session
            ctx.offload_slot = slot_idx
            ctx.act_dtype = g2d.dtype
        else:
            if has_lora:
                ctx.save_for_backward(g2d, u2d, base_w, lora_a, lora_b, h)
            else:
                ctx.save_for_backward(g2d, u2d, base_w)
            ctx.offload_session = None
            ctx.offload_slot = -1
            ctx.act_dtype = g2d.dtype
        ctx.has_lora = has_lora
        ctx.has_bias = base_b is not None
        ctx.bias_dtype = None if base_b is None else base_b.dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p if has_lora else 0.0
        ctx.seed = seed
        ctx.seed_buf = seed_buf
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.offload_session is not None:
            if ctx.has_lora:
                base_w, lora_a, lora_b, h = ctx.saved_tensors
            else:
                (base_w,) = ctx.saved_tensors
                lora_a = lora_b = h = None
            # Start lookahead prefetch before dense backward GEMMs so H2D overlaps compute.
            ctx.offload_session.prefetch(ctx.offload_slot)
            for k in range(1, ctx.offload_session.prefetch_lookahead + 1):
                ctx.offload_session.prefetch(ctx.offload_slot - k)
        else:
            if ctx.has_lora:
                g2d, u2d, base_w, lora_a, lora_b, h = ctx.saved_tensors
            else:
                g2d, u2d, base_w = ctx.saved_tensors
                lora_a = lora_b = h = None

        _, _, needs_w, needs_bias, needs_a, needs_lb, _, _, _ = ctx.needs_input_grad
        dtype = ctx.act_dtype
        dy2d = grad_out.reshape(-1, base_w.shape[0])
        if dy2d.dtype != dtype:
            dy2d = dy2d.to(dtype)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        has_drop = ctx.dropout_p > 0.0
        grad_act, grad_act_drop, grad_h, grad_lb = _linear_bwd_2d_dinput(
            dy2d, base_w, lora_a, lora_b, h, ctx.scaling, needs_lb, needs_a, dropout_p=ctx.dropout_p
        )
        if ctx.offload_session is not None:
            g2d, u2d = ctx.offload_session.retrieve_pair(ctx.offload_slot)
        need_recomp = bool(needs_a or needs_w)
        dgate = torch.empty_like(g2d)
        dup = torch.empty_like(u2d)
        # When dropout is on and only LoRA A needs grad (frozen base), reuse grad_act_drop in-place for act_recomp.
        reuse_drop = has_drop and needs_a and not needs_w and grad_act_drop is not None
        act_recomp = grad_act_drop if reuse_drop else (torch.empty_like(g2d) if need_recomp else g2d)
        n_elems = g2d.numel()
        block = 1024
        inv_keep = (1.0 / (1.0 - ctx.dropout_p)) if has_drop else 1.0
        _silu_mul_bwd_recomp_kernel[(triton.cdiv(n_elems, 4 * block),)](
            g2d.view(-1),
            u2d.view(-1),
            grad_act.view(-1),
            (grad_act_drop if has_drop else grad_act).view(-1),
            dgate.view(-1),
            dup.view(-1),
            act_recomp.view(-1),
            ctx.seed_buf if ctx.seed_buf is not None else g2d,
            n_elems,
            ctx.seed,
            ctx.dropout_p,
            inv_keep,
            WRITE_ACT=need_recomp,
            HAS_DROPOUT=has_drop,
            USE_SEED_PTR=ctx.seed_buf is not None,
            BLOCK=block,
            num_warps=8,
        )
        grad_a = None
        if needs_a and grad_h is not None:
            grad_a = torch.mm(grad_h.t(), act_recomp)
            if grad_a.dtype != lora_a.dtype:
                grad_a = grad_a.to(lora_a.dtype)
        grad_w = None
        if needs_w:
            if has_drop:
                act_plain = torch.empty_like(g2d)
                _silu_mul_fwd_kernel[(triton.cdiv(n_elems, 4 * block),)](
                    g2d.view(-1), u2d.view(-1), act_plain.view(-1), n_elems, BLOCK=block, num_warps=8
                )
                grad_w = torch.mm(dy2d.t(), act_plain)
            else:
                grad_w = torch.mm(dy2d.t(), act_recomp)
            if grad_w.dtype != base_w.dtype:
                grad_w = grad_w.to(base_w.dtype)
        grad_bias = None
        if ctx.has_bias and needs_bias:
            grad_bias = dy2d.sum(dim=0)
            if grad_bias.dtype != ctx.bias_dtype:
                grad_bias = grad_bias.to(ctx.bias_dtype)
        return dgate.view(ctx.orig_shape), dup.view(ctx.orig_shape), grad_w, grad_bias, grad_a, grad_lb, None, None, None


def fused_silu_mul_linear(
    gate: torch.Tensor,
    up: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    scaling: float = 1.0,
    dropout_p: float = 0.0,
    offload: bool = False,
) -> torch.Tensor:
    return _FusedSiluMulLinear.apply(
        gate, up, base_w, base_b, lora_a, lora_b, float(scaling), float(dropout_p), bool(offload)
    )


class _FusedAttnGateLinear(torch.autograd.Function):
    """Fuses ``attn_out * sigmoid(gate)`` with ``o_proj`` (plain or LoRA, with stateless Philox dropout when ``p > 0``),
    dropping the intermediate gated buffer."""

    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        gate: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a: torch.Tensor | None,
        lora_b: torch.Tensor | None,
        scaling: float,
        dropout_p: float,
    ) -> torch.Tensor:
        gate_shape = gate.shape
        a2d = attn_out.contiguous().view(-1, gate_shape[-1])
        g2d = _as_2d_contiguous(gate)
        n_elems = g2d.numel()
        gated = torch.empty_like(g2d)
        block = 2048
        _attn_gate_mul_fwd_kernel[(triton.cdiv(n_elems, block),)](
            a2d.view(-1), g2d.view(-1), gated.view(-1), n_elems, BLOCK=block, num_warps=8
        )
        out, h, seed, seed_buf = _linear_fwd_2d(
            gated, base_w, base_b, lora_a, lora_b, scaling, dropout_p=dropout_p, inplace_dropout=True
        )
        del gated

        has_lora = lora_a is not None and lora_b is not None
        if has_lora:
            ctx.save_for_backward(a2d, g2d, base_w, lora_a, lora_b, h)
        else:
            ctx.save_for_backward(a2d, g2d, base_w)
        ctx.has_lora = has_lora
        ctx.has_bias = base_b is not None
        ctx.bias_dtype = None if base_b is None else base_b.dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p if has_lora else 0.0
        ctx.seed = seed
        ctx.seed_buf = seed_buf
        ctx.attn_shape = attn_out.shape
        ctx.gate_shape = gate_shape
        return out.view(*gate_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_lora:
            a2d, g2d, base_w, lora_a, lora_b, h = ctx.saved_tensors
        else:
            a2d, g2d, base_w = ctx.saved_tensors
            lora_a = lora_b = h = None

        _, _, needs_w, needs_bias, needs_a, needs_lb, _, _ = ctx.needs_input_grad
        dtype = g2d.dtype
        dy2d = grad_out.reshape(-1, base_w.shape[0])
        if dy2d.dtype != dtype:
            dy2d = dy2d.to(dtype)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        has_drop = ctx.dropout_p > 0.0
        grad_gated, grad_gated_drop, grad_h, grad_lb = _linear_bwd_2d_dinput(
            dy2d, base_w, lora_a, lora_b, h, ctx.scaling, needs_lb, needs_a, dropout_p=ctx.dropout_p
        )
        need_recomp = bool(needs_a or needs_w)
        da = torch.empty_like(a2d)
        dg = torch.empty_like(g2d)
        reuse_drop = has_drop and needs_a and not needs_w and grad_gated_drop is not None
        gated_recomp = grad_gated_drop if reuse_drop else (torch.empty_like(g2d) if need_recomp else g2d)
        n_elems = g2d.numel()
        block = 1024
        inv_keep = (1.0 / (1.0 - ctx.dropout_p)) if has_drop else 1.0
        _attn_gate_mul_bwd_kernel[(triton.cdiv(n_elems, 4 * block),)](
            a2d.view(-1),
            g2d.view(-1),
            grad_gated.view(-1),
            (grad_gated_drop if has_drop else grad_gated).view(-1),
            da.view(-1),
            dg.view(-1),
            gated_recomp.view(-1),
            ctx.seed_buf if ctx.seed_buf is not None else g2d,
            n_elems,
            ctx.seed,
            ctx.dropout_p,
            inv_keep,
            WRITE_GATED=need_recomp,
            HAS_DROPOUT=has_drop,
            USE_SEED_PTR=ctx.seed_buf is not None,
            BLOCK=block,
            num_warps=8,
        )
        grad_a = None
        if needs_a and grad_h is not None:
            grad_a = torch.mm(grad_h.t(), gated_recomp)
            if grad_a.dtype != lora_a.dtype:
                grad_a = grad_a.to(lora_a.dtype)
        grad_w = None
        if needs_w:
            if has_drop:
                gated_plain = torch.empty_like(g2d)
                _attn_gate_mul_fwd_kernel[(triton.cdiv(n_elems, block),)](
                    a2d.view(-1), g2d.view(-1), gated_plain.view(-1), n_elems, BLOCK=block, num_warps=4
                )
                grad_w = torch.mm(dy2d.t(), gated_plain)
            else:
                grad_w = torch.mm(dy2d.t(), gated_recomp)
            if grad_w.dtype != base_w.dtype:
                grad_w = grad_w.to(base_w.dtype)
        grad_bias = None
        if ctx.has_bias and needs_bias:
            grad_bias = dy2d.sum(dim=0)
            if grad_bias.dtype != ctx.bias_dtype:
                grad_bias = grad_bias.to(ctx.bias_dtype)
        return da.view(ctx.attn_shape), dg.view(ctx.gate_shape), grad_w, grad_bias, grad_a, grad_lb, None, None


def fused_attn_gate_linear(
    attn_out: torch.Tensor,
    gate: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    scaling: float = 1.0,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    return _FusedAttnGateLinear.apply(attn_out, gate, base_w, base_b, lora_a, lora_b, float(scaling), float(dropout_p))


class _FastLoraLinear(torch.autograd.Function):
    """Low-overhead LoRA linear with cuBLAS ``addmm_`` epilogues and stateless Philox dropout (zero saved dropout mask
    or dropped-input copy when ``dropout_p > 0``)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        out, h, seed, seed_buf = _linear_fwd_2d(
            x2d, base_w, base_b, lora_a, lora_b, scaling, dropout_p=dropout_p, inplace_dropout=False
        )

        ctx.save_for_backward(x2d, base_w, lora_a, lora_b, h)
        ctx.has_bias = base_b is not None
        ctx.bias_dtype = None if base_b is None else base_b.dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.seed = seed
        ctx.seed_buf = seed_buf
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, base_w, lora_a, lora_b, h = ctx.saved_tensors
        needs_x, needs_w, needs_b, needs_a, needs_lb, _, _ = ctx.needs_input_grad
        dtype = x2d.dtype
        dy2d = grad_out.reshape(-1, base_w.shape[0])
        if dy2d.dtype != dtype:
            dy2d = dy2d.to(dtype)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        a = lora_a if lora_a.dtype == dtype else lora_a.to(dtype)
        b = lora_b if lora_b.dtype == dtype else lora_b.to(dtype)

        grad_h = torch.mm(dy2d, b) if (needs_x or needs_a) else None
        if grad_h is not None:
            grad_h.mul_(ctx.scaling)

        grad_lb = None
        if needs_lb:
            grad_lb = torch.mm(dy2d.t(), h)
            grad_lb.mul_(ctx.scaling)
            if grad_lb.dtype != lora_b.dtype:
                grad_lb = grad_lb.to(lora_b.dtype)

        grad_w = None
        if needs_w:
            grad_w = torch.mm(dy2d.t(), x2d)
            if grad_w.dtype != base_w.dtype:
                grad_w = grad_w.to(base_w.dtype)

        grad_bias = None
        if ctx.has_bias and needs_b:
            grad_bias = dy2d.sum(dim=0)
            if grad_bias.dtype != ctx.bias_dtype:
                grad_bias = grad_bias.to(ctx.bias_dtype)

        grad_x = None
        grad_a = None
        if ctx.dropout_p > 0.0:
            inv_keep = 1.0 / (1.0 - ctx.dropout_p)
            gx_drop = None
            if needs_x:
                w = base_w if base_w.dtype == dtype else base_w.to(dtype)
                grad_x = torch.mm(dy2d, w)
                gx_drop = torch.mm(grad_h, a)
            if needs_x or needs_a:
                x_drop = gx_drop if (needs_x and needs_a) else (torch.empty_like(x2d) if needs_a else x2d)
                n_elems = x2d.numel()
                block = 1024
                _philox_dropout_bwd_recomp_kernel[(triton.cdiv(n_elems, 4 * block),)](
                    x2d.view(-1),
                    (grad_x if needs_x else x2d).view(-1),
                    (gx_drop if needs_x else x2d).view(-1),
                    x_drop.view(-1),
                    ctx.seed_buf if ctx.seed_buf is not None else x2d,
                    n_elems,
                    ctx.seed,
                    ctx.dropout_p,
                    inv_keep,
                    UPDATE_GX=bool(needs_x),
                    WRITE_XDROP=bool(needs_a),
                    USE_SEED_PTR=ctx.seed_buf is not None,
                    BLOCK=block,
                    num_warps=8,
                )
                if needs_a:
                    grad_a = torch.mm(grad_h.t(), x_drop)
                    if grad_a.dtype != lora_a.dtype:
                        grad_a = grad_a.to(lora_a.dtype)
            if grad_x is not None:
                grad_x = grad_x.view(ctx.orig_shape)
        else:
            if needs_a:
                grad_a = torch.mm(grad_h.t(), x2d)
                if grad_a.dtype != lora_a.dtype:
                    grad_a = grad_a.to(lora_a.dtype)
            if needs_x:
                w = base_w if base_w.dtype == dtype else base_w.to(dtype)
                grad_x = torch.mm(dy2d, w)
                grad_x.addmm_(grad_h, a, beta=1.0, alpha=1.0)
                grad_x = grad_x.view(ctx.orig_shape)

        return grad_x, grad_w, grad_bias, grad_a, grad_lb, None, None


def fast_lora_linear(
    x: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    return _FastLoraLinear.apply(x, base_w, base_b, lora_a, lora_b, float(scaling), float(dropout_p))


class _FusedDualLoraLinear(torch.autograd.Function):
    """Fused dual bias-free LoRA linear (e.g. MLP ``gate_proj`` + ``up_proj`` sharing ``x``): single autograd node,
    single-pass dual Philox dropout reading ``x`` once, optional centered RMSNorm fusion (dropping ``normed`` after
    forward and recomputing it from saved ``raw`` + ``rstd``), and ``addmm_``-accumulated ``grad_x``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        a1: torch.Tensor,
        b1: torch.Tensor,
        s1: float,
        w2: torch.Tensor,
        a2: torch.Tensor,
        b2: torch.Tensor,
        s2: float,
        dropout_p: float,
        norm_w: torch.Tensor | None,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        raw2d = _as_2d_contiguous(x)
        has_norm = norm_w is not None
        if has_norm:
            x2d, rstd = _centered_rms_norm_fwd_2d(raw2d, norm_w, norm_eps)
        else:
            x2d, rstd = raw2d, None
        dtype = x2d.dtype
        w1_c = w1 if w1.dtype == dtype else w1.to(dtype)
        w2_c = w2 if w2.dtype == dtype else w2.to(dtype)
        a1_c = a1 if a1.dtype == dtype else a1.to(dtype)
        b1_c = b1 if b1.dtype == dtype else b1.to(dtype)
        a2_c = a2 if a2.dtype == dtype else a2.to(dtype)
        b2_c = b2 if b2.dtype == dtype else b2.to(dtype)

        y1 = torch.mm(x2d, w1_c.t())
        y2 = torch.mm(x2d, w2_c.t())
        seed1 = seed2 = 0
        seed_buf: torch.Tensor | None = None
        if dropout_p > 0.0:
            seed1, seed_buf = _next_seed()
            seed2, _ = _next_seed()
            inv_keep = 1.0 / (1.0 - dropout_p)
            xd1 = torch.empty_like(x2d)
            xd2 = torch.empty_like(x2d)
            n_elems = x2d.numel()
            block = 1024
            _philox_dual_dropout_fwd_kernel[(triton.cdiv(n_elems, 4 * block),)](
                x2d.view(-1),
                xd1.view(-1),
                xd2.view(-1),
                seed_buf if seed_buf is not None else x2d,
                n_elems,
                seed1,
                seed2,
                dropout_p,
                inv_keep,
                USE_SEED_PTR=seed_buf is not None,
                BLOCK=block,
                num_warps=8,
            )
            h1 = torch.mm(xd1, a1_c.t())
            h2 = torch.mm(xd2, a2_c.t())
            del xd1, xd2
        else:
            h1 = torch.mm(x2d, a1_c.t())
            h2 = torch.mm(x2d, a2_c.t())
        y1.addmm_(h1, b1_c.t(), beta=1.0, alpha=s1)
        y2.addmm_(h2, b2_c.t(), beta=1.0, alpha=s2)

        if has_norm:
            del x2d
            ctx.save_for_backward(raw2d, norm_w, rstd, w1, a1, b1, h1, w2, a2, b2, h2)
        else:
            ctx.save_for_backward(raw2d, w1, a1, b1, h1, w2, a2, b2, h2)
        ctx.has_norm = has_norm
        ctx.s1 = s1
        ctx.s2 = s2
        ctx.dropout_p = dropout_p
        ctx.seed1 = seed1
        ctx.seed2 = seed2
        ctx.seed_buf = seed_buf
        ctx.orig_shape = orig_shape
        return y1.view(*orig_shape[:-1], w1.shape[0]), y2.view(*orig_shape[:-1], w2.shape[0])

    @staticmethod
    def backward(ctx, grad_y1: torch.Tensor, grad_y2: torch.Tensor):
        if ctx.has_norm:
            raw2d, norm_w, rstd, w1, a1, b1, h1, w2, a2, b2, h2 = ctx.saved_tensors
            x2d = _centered_rms_norm_recomp_2d(raw2d, norm_w, rstd)
        else:
            raw2d, w1, a1, b1, h1, w2, a2, b2, h2 = ctx.saved_tensors
            norm_w = rstd = None
            x2d = raw2d
        (
            needs_x,
            needs_w1,
            needs_a1,
            needs_b1,
            _,
            needs_w2,
            needs_a2,
            needs_b2,
            _,
            _,
            needs_norm_w,
            _,
        ) = ctx.needs_input_grad
        needs_normed = bool(needs_x or (ctx.has_norm and needs_norm_w))
        dtype = x2d.dtype
        dy1 = grad_y1.reshape(-1, w1.shape[0])
        dy2 = grad_y2.reshape(-1, w2.shape[0])
        if dy1.dtype != dtype:
            dy1 = dy1.to(dtype)
        if dy2.dtype != dtype:
            dy2 = dy2.to(dtype)
        if not dy1.is_contiguous():
            dy1 = dy1.contiguous()
        if not dy2.is_contiguous():
            dy2 = dy2.contiguous()

        a1_c = a1 if a1.dtype == dtype else a1.to(dtype)
        b1_c = b1 if b1.dtype == dtype else b1.to(dtype)
        a2_c = a2 if a2.dtype == dtype else a2.to(dtype)
        b2_c = b2 if b2.dtype == dtype else b2.to(dtype)

        gh1 = torch.mm(dy1, b1_c) if (needs_normed or needs_a1) else None
        if gh1 is not None:
            gh1.mul_(ctx.s1)
        gh2 = torch.mm(dy2, b2_c) if (needs_normed or needs_a2) else None
        if gh2 is not None:
            gh2.mul_(ctx.s2)

        gb1 = None
        if needs_b1:
            gb1 = torch.mm(dy1.t(), h1)
            gb1.mul_(ctx.s1)
            if gb1.dtype != b1.dtype:
                gb1 = gb1.to(b1.dtype)
        gb2 = None
        if needs_b2:
            gb2 = torch.mm(dy2.t(), h2)
            gb2.mul_(ctx.s2)
            if gb2.dtype != b2.dtype:
                gb2 = gb2.to(b2.dtype)

        gw1 = None
        if needs_w1:
            gw1 = torch.mm(dy1.t(), x2d)
            if gw1.dtype != w1.dtype:
                gw1 = gw1.to(w1.dtype)
        gw2 = None
        if needs_w2:
            gw2 = torch.mm(dy2.t(), x2d)
            if gw2.dtype != w2.dtype:
                gw2 = gw2.to(w2.dtype)

        grad_x = None
        if needs_normed:
            w1_c = w1 if w1.dtype == dtype else w1.to(dtype)
            w2_c = w2 if w2.dtype == dtype else w2.to(dtype)
            grad_x = torch.mm(dy1, w1_c)
            grad_x.addmm_(dy2, w2_c, beta=1.0, alpha=1.0)

        ga1 = ga2 = None
        if ctx.dropout_p > 0.0:
            inv_keep = 1.0 / (1.0 - ctx.dropout_p)
            gxd1 = torch.mm(gh1, a1_c) if needs_normed else None
            gxd2 = torch.mm(gh2, a2_c) if needs_normed else None
            if needs_normed or needs_a1 or needs_a2:
                xd1 = gxd1 if (needs_normed and needs_a1) else (torch.empty_like(x2d) if needs_a1 else x2d)
                xd2 = gxd2 if (needs_normed and needs_a2) else (torch.empty_like(x2d) if needs_a2 else x2d)
                n_elems = x2d.numel()
                block = 1024
                _philox_dual_dropout_bwd_recomp_kernel[(triton.cdiv(n_elems, 4 * block),)](
                    x2d.view(-1),
                    (grad_x if needs_normed else x2d).view(-1),
                    (gxd1 if needs_normed else x2d).view(-1),
                    (gxd2 if needs_normed else x2d).view(-1),
                    xd1.view(-1),
                    xd2.view(-1),
                    ctx.seed_buf if ctx.seed_buf is not None else x2d,
                    n_elems,
                    ctx.seed1,
                    ctx.seed2,
                    ctx.dropout_p,
                    inv_keep,
                    UPDATE_GX=needs_normed,
                    WRITE_XD1=bool(needs_a1),
                    WRITE_XD2=bool(needs_a2),
                    USE_SEED_PTR=ctx.seed_buf is not None,
                    BLOCK=block,
                    num_warps=8,
                )
                if needs_a1:
                    ga1 = torch.mm(gh1.t(), xd1)
                    if ga1.dtype != a1.dtype:
                        ga1 = ga1.to(a1.dtype)
                if needs_a2:
                    ga2 = torch.mm(gh2.t(), xd2)
                    if ga2.dtype != a2.dtype:
                        ga2 = ga2.to(a2.dtype)
        else:
            if needs_a1:
                ga1 = torch.mm(gh1.t(), x2d)
                if ga1.dtype != a1.dtype:
                    ga1 = ga1.to(a1.dtype)
            if needs_a2:
                ga2 = torch.mm(gh2.t(), x2d)
                if ga2.dtype != a2.dtype:
                    ga2 = ga2.to(a2.dtype)
            if needs_normed:
                grad_x.addmm_(gh1, a1_c, beta=1.0, alpha=1.0)
                grad_x.addmm_(gh2, a2_c, beta=1.0, alpha=1.0)

        g_norm_w = None
        if ctx.has_norm:
            del x2d
            if needs_normed:
                dx_raw, g_norm_w = _centered_rms_norm_bwd_2d(raw2d, norm_w, grad_x, rstd, bool(needs_norm_w))
                grad_x = dx_raw if needs_x else None

        if grad_x is not None:
            grad_x = grad_x.view(ctx.orig_shape)
        return grad_x, gw1, ga1, gb1, None, gw2, ga2, gb2, None, None, g_norm_w, None


def fused_dual_lora_linear(
    x: torch.Tensor,
    w1: torch.Tensor,
    a1: torch.Tensor,
    b1: torch.Tensor,
    s1: float,
    w2: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    s2: float,
    dropout_p: float = 0.0,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedDualLoraLinear.apply(
        x, w1, a1, b1, float(s1), w2, a2, b2, float(s2), float(dropout_p), norm_w, float(norm_eps)
    )


class _FusedQKVGLoraLinear(torch.autograd.Function):
    """Fused Q/K/V (LoRA) + attention gate (plain linear) sharing ``x``: 1 autograd node instead of 4, single-pass
    triple Philox dropout reading ``x`` once, optional centered RMSNorm fusion (dropping ``normed`` after forward and
    recomputing it from saved ``raw`` + ``rstd``), and ``addmm_``-accumulated ``grad_x``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        aq: torch.Tensor,
        bq: torch.Tensor,
        sq: float,
        wk: torch.Tensor,
        ak: torch.Tensor,
        bk: torch.Tensor,
        sk: float,
        wv: torch.Tensor,
        av: torch.Tensor,
        bv: torch.Tensor,
        sv: float,
        wg: torch.Tensor,
        dropout_p: float,
        norm_w: torch.Tensor | None,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        raw2d = _as_2d_contiguous(x)
        has_norm = norm_w is not None
        if has_norm:
            x2d, rstd = _centered_rms_norm_fwd_2d(raw2d, norm_w, norm_eps)
        else:
            x2d, rstd = raw2d, None
        dtype = x2d.dtype
        wq_c = wq if wq.dtype == dtype else wq.to(dtype)
        wk_c = wk if wk.dtype == dtype else wk.to(dtype)
        wv_c = wv if wv.dtype == dtype else wv.to(dtype)
        wg_c = wg if wg.dtype == dtype else wg.to(dtype)
        aq_c = aq if aq.dtype == dtype else aq.to(dtype)
        bq_c = bq if bq.dtype == dtype else bq.to(dtype)
        ak_c = ak if ak.dtype == dtype else ak.to(dtype)
        bk_c = bk if bk.dtype == dtype else bk.to(dtype)
        av_c = av if av.dtype == dtype else av.to(dtype)
        bv_c = bv if bv.dtype == dtype else bv.to(dtype)

        yq = torch.mm(x2d, wq_c.t())
        yk = torch.mm(x2d, wk_c.t())
        yv = torch.mm(x2d, wv_c.t())
        yg = torch.mm(x2d, wg_c.t())
        seedq = seedk = seedv = 0
        seed_buf: torch.Tensor | None = None
        if dropout_p > 0.0:
            seedq, seed_buf = _next_seed()
            seedk, _ = _next_seed()
            seedv, _ = _next_seed()
            inv_keep = 1.0 / (1.0 - dropout_p)
            xdq = torch.empty_like(x2d)
            xdk = torch.empty_like(x2d)
            xdv = torch.empty_like(x2d)
            n_elems = x2d.numel()
            block = 1024
            _philox_triple_dropout_fwd_kernel[(triton.cdiv(n_elems, 4 * block),)](
                x2d.view(-1),
                xdq.view(-1),
                xdk.view(-1),
                xdv.view(-1),
                seed_buf if seed_buf is not None else x2d,
                n_elems,
                seedq,
                seedk,
                seedv,
                dropout_p,
                inv_keep,
                USE_SEED_PTR=seed_buf is not None,
                BLOCK=block,
                num_warps=8,
            )
            hq = torch.mm(xdq, aq_c.t())
            hk = torch.mm(xdk, ak_c.t())
            hv = torch.mm(xdv, av_c.t())
            del xdq, xdk, xdv
        else:
            hq = torch.mm(x2d, aq_c.t())
            hk = torch.mm(x2d, ak_c.t())
            hv = torch.mm(x2d, av_c.t())
        yq.addmm_(hq, bq_c.t(), beta=1.0, alpha=sq)
        yk.addmm_(hk, bk_c.t(), beta=1.0, alpha=sk)
        yv.addmm_(hv, bv_c.t(), beta=1.0, alpha=sv)

        if has_norm:
            del x2d
            ctx.save_for_backward(raw2d, norm_w, rstd, wq, aq, bq, hq, wk, ak, bk, hk, wv, av, bv, hv, wg)
        else:
            ctx.save_for_backward(raw2d, wq, aq, bq, hq, wk, ak, bk, hk, wv, av, bv, hv, wg)
        ctx.has_norm = has_norm
        ctx.sq = sq
        ctx.sk = sk
        ctx.sv = sv
        ctx.dropout_p = dropout_p
        ctx.seedq = seedq
        ctx.seedk = seedk
        ctx.seedv = seedv
        ctx.seed_buf = seed_buf
        ctx.orig_shape = orig_shape
        prefix = orig_shape[:-1]
        return (
            yq.view(*prefix, wq.shape[0]),
            yk.view(*prefix, wk.shape[0]),
            yv.view(*prefix, wv.shape[0]),
            yg.view(*prefix, wg.shape[0]),
        )

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor, grad_g: torch.Tensor):
        if ctx.has_norm:
            raw2d, norm_w, rstd, wq, aq, bq, hq, wk, ak, bk, hk, wv, av, bv, hv, wg = ctx.saved_tensors
            x2d = _centered_rms_norm_recomp_2d(raw2d, norm_w, rstd)
        else:
            raw2d, wq, aq, bq, hq, wk, ak, bk, hk, wv, av, bv, hv, wg = ctx.saved_tensors
            norm_w = rstd = None
            x2d = raw2d
        (
            needs_x,
            needs_wq,
            needs_aq,
            needs_bq,
            _,
            needs_wk,
            needs_ak,
            needs_bk,
            _,
            needs_wv,
            needs_av,
            needs_bv,
            _,
            needs_wg,
            _,
            needs_norm_w,
            _,
        ) = ctx.needs_input_grad
        needs_normed = bool(needs_x or (ctx.has_norm and needs_norm_w))
        dtype = x2d.dtype
        dyq = grad_q.reshape(-1, wq.shape[0])
        dyk = grad_k.reshape(-1, wk.shape[0])
        dyv = grad_v.reshape(-1, wv.shape[0])
        dyg = grad_g.reshape(-1, wg.shape[0])
        if dyq.dtype != dtype:
            dyq = dyq.to(dtype)
        if dyk.dtype != dtype:
            dyk = dyk.to(dtype)
        if dyv.dtype != dtype:
            dyv = dyv.to(dtype)
        if dyg.dtype != dtype:
            dyg = dyg.to(dtype)
        if not dyq.is_contiguous():
            dyq = dyq.contiguous()
        if not dyk.is_contiguous():
            dyk = dyk.contiguous()
        if not dyv.is_contiguous():
            dyv = dyv.contiguous()
        if not dyg.is_contiguous():
            dyg = dyg.contiguous()

        aq_c = aq if aq.dtype == dtype else aq.to(dtype)
        bq_c = bq if bq.dtype == dtype else bq.to(dtype)
        ak_c = ak if ak.dtype == dtype else ak.to(dtype)
        bk_c = bk if bk.dtype == dtype else bk.to(dtype)
        av_c = av if av.dtype == dtype else av.to(dtype)
        bv_c = bv if bv.dtype == dtype else bv.to(dtype)

        ghq = torch.mm(dyq, bq_c) if (needs_normed or needs_aq) else None
        if ghq is not None:
            ghq.mul_(ctx.sq)
        ghk = torch.mm(dyk, bk_c) if (needs_normed or needs_ak) else None
        if ghk is not None:
            ghk.mul_(ctx.sk)
        ghv = torch.mm(dyv, bv_c) if (needs_normed or needs_av) else None
        if ghv is not None:
            ghv.mul_(ctx.sv)

        gbq = gbk = gbv = None
        if needs_bq:
            gbq = torch.mm(dyq.t(), hq)
            gbq.mul_(ctx.sq)
            if gbq.dtype != bq.dtype:
                gbq = gbq.to(bq.dtype)
        if needs_bk:
            gbk = torch.mm(dyk.t(), hk)
            gbk.mul_(ctx.sk)
            if gbk.dtype != bk.dtype:
                gbk = gbk.to(bk.dtype)
        if needs_bv:
            gbv = torch.mm(dyv.t(), hv)
            gbv.mul_(ctx.sv)
            if gbv.dtype != bv.dtype:
                gbv = gbv.to(bv.dtype)

        gwq = gwk = gwv = gwg = None
        if needs_wq:
            gwq = torch.mm(dyq.t(), x2d)
            if gwq.dtype != wq.dtype:
                gwq = gwq.to(wq.dtype)
        if needs_wk:
            gwk = torch.mm(dyk.t(), x2d)
            if gwk.dtype != wk.dtype:
                gwk = gwk.to(wk.dtype)
        if needs_wv:
            gwv = torch.mm(dyv.t(), x2d)
            if gwv.dtype != wv.dtype:
                gwv = gwv.to(wv.dtype)
        if needs_wg:
            gwg = torch.mm(dyg.t(), x2d)
            if gwg.dtype != wg.dtype:
                gwg = gwg.to(wg.dtype)

        grad_x = None
        if needs_normed:
            wq_c = wq if wq.dtype == dtype else wq.to(dtype)
            wk_c = wk if wk.dtype == dtype else wk.to(dtype)
            wv_c = wv if wv.dtype == dtype else wv.to(dtype)
            wg_c = wg if wg.dtype == dtype else wg.to(dtype)
            grad_x = torch.mm(dyq, wq_c)
            grad_x.addmm_(dyk, wk_c, beta=1.0, alpha=1.0)
            grad_x.addmm_(dyv, wv_c, beta=1.0, alpha=1.0)
            grad_x.addmm_(dyg, wg_c, beta=1.0, alpha=1.0)

        gaq = gak = gav = None
        if ctx.dropout_p > 0.0:
            inv_keep = 1.0 / (1.0 - ctx.dropout_p)
            gxdq = torch.mm(ghq, aq_c) if needs_normed else None
            gxdk = torch.mm(ghk, ak_c) if needs_normed else None
            gxdv = torch.mm(ghv, av_c) if needs_normed else None
            if needs_normed or needs_aq or needs_ak or needs_av:
                xdq = gxdq if (needs_normed and needs_aq) else (torch.empty_like(x2d) if needs_aq else x2d)
                xdk = gxdk if (needs_normed and needs_ak) else (torch.empty_like(x2d) if needs_ak else x2d)
                xdv = gxdv if (needs_normed and needs_av) else (torch.empty_like(x2d) if needs_av else x2d)
                n_elems = x2d.numel()
                block = 1024
                _philox_triple_dropout_bwd_recomp_kernel[(triton.cdiv(n_elems, 4 * block),)](
                    x2d.view(-1),
                    (grad_x if needs_normed else x2d).view(-1),
                    (gxdq if needs_normed else x2d).view(-1),
                    (gxdk if needs_normed else x2d).view(-1),
                    (gxdv if needs_normed else x2d).view(-1),
                    xdq.view(-1),
                    xdk.view(-1),
                    xdv.view(-1),
                    ctx.seed_buf if ctx.seed_buf is not None else x2d,
                    n_elems,
                    ctx.seedq,
                    ctx.seedk,
                    ctx.seedv,
                    ctx.dropout_p,
                    inv_keep,
                    UPDATE_GX=needs_normed,
                    WRITE_XD1=bool(needs_aq),
                    WRITE_XD2=bool(needs_ak),
                    WRITE_XD3=bool(needs_av),
                    USE_SEED_PTR=ctx.seed_buf is not None,
                    BLOCK=block,
                    num_warps=8,
                )
                if needs_aq:
                    gaq = torch.mm(ghq.t(), xdq)
                    if gaq.dtype != aq.dtype:
                        gaq = gaq.to(aq.dtype)
                if needs_ak:
                    gak = torch.mm(ghk.t(), xdk)
                    if gak.dtype != ak.dtype:
                        gak = gak.to(ak.dtype)
                if needs_av:
                    gav = torch.mm(ghv.t(), xdv)
                    if gav.dtype != av.dtype:
                        gav = gav.to(av.dtype)
        else:
            if needs_aq:
                gaq = torch.mm(ghq.t(), x2d)
                if gaq.dtype != aq.dtype:
                    gaq = gaq.to(aq.dtype)
            if needs_ak:
                gak = torch.mm(ghk.t(), x2d)
                if gak.dtype != ak.dtype:
                    gak = gak.to(ak.dtype)
            if needs_av:
                gav = torch.mm(ghv.t(), x2d)
                if gav.dtype != av.dtype:
                    gav = gav.to(av.dtype)
            if needs_normed:
                grad_x.addmm_(ghq, aq_c, beta=1.0, alpha=1.0)
                grad_x.addmm_(ghk, ak_c, beta=1.0, alpha=1.0)
                grad_x.addmm_(ghv, av_c, beta=1.0, alpha=1.0)

        g_norm_w = None
        if ctx.has_norm:
            del x2d
            if needs_normed:
                dx_raw, g_norm_w = _centered_rms_norm_bwd_2d(raw2d, norm_w, grad_x, rstd, bool(needs_norm_w))
                grad_x = dx_raw if needs_x else None

        if grad_x is not None:
            grad_x = grad_x.view(ctx.orig_shape)
        return (
            grad_x,
            gwq,
            gaq,
            gbq,
            None,
            gwk,
            gak,
            gbk,
            None,
            gwv,
            gav,
            gbv,
            None,
            gwg,
            None,
            g_norm_w,
            None,
        )


def fused_qkvg_lora_linear(
    x: torch.Tensor,
    wq: torch.Tensor,
    aq: torch.Tensor,
    bq: torch.Tensor,
    sq: float,
    wk: torch.Tensor,
    ak: torch.Tensor,
    bk: torch.Tensor,
    sk: float,
    wv: torch.Tensor,
    av: torch.Tensor,
    bv: torch.Tensor,
    sv: float,
    wg: torch.Tensor,
    dropout_p: float = 0.0,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _FusedQKVGLoraLinear.apply(
        x,
        wq,
        aq,
        bq,
        float(sq),
        wk,
        ak,
        bk,
        float(sk),
        wv,
        av,
        bv,
        float(sv),
        wg,
        float(dropout_p),
        norm_w,
        float(norm_eps),
    )


def fused_muse_head_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    logit_scale: float,
    softcap: float,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused softcapped linear cross-entropy over only the supervised tokens (``label != -100``), never materializing
    ``[B, T, V]`` logits and skipping the head GEMM for masked prompt tokens."""
    if shift_labels is not None:
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_labels = shift_labels.reshape(-1)
    else:
        flat_hidden = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        flat_labels = labels[:, 1:].reshape(-1)

    valid_idx = torch.nonzero(flat_labels != LABEL_IGNORE_INDEX, as_tuple=False).squeeze(-1)
    n_valid = valid_idx.numel()
    if n_valid == 0:
        zero = (flat_hidden.sum() * 0.0).float()
        if weight.requires_grad:
            zero = zero + (weight.sum() * 0.0).float()
        return zero, torch.zeros((), device=hidden.device, dtype=torch.float32)

    active_hidden = flat_hidden.index_select(0, valid_idx) * logit_scale
    active_labels = flat_labels.index_select(0, valid_idx)
    head_w = weight if weight.requires_grad else weight.detach()
    if head_w.dtype != active_hidden.dtype:
        head_w = head_w.to(active_hidden.dtype)

    result = liger_fused_linear_cross_entropy(
        active_hidden,
        head_w,
        active_labels,
        None,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    denom = num_items_in_batch if num_items_in_batch is not None else n_valid
    loss = result.loss / denom
    token_accuracy = (result.predicted_tokens == active_labels).float().mean()
    return loss, token_accuracy


def warm_muse_glimmer_kernels(device: torch.device, dtype: torch.dtype, hidden_size: int, head_dim: int) -> None:
    """Compile every Muse Glimmer Triton kernel at model load so none compiles mid-run."""
    if device.type != "cuda" or dtype == torch.float64:
        return
    x = torch.randn((4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    res = torch.randn((4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    w_frozen = torch.zeros((hidden_size,), device=device, dtype=dtype)
    w_train = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    # Centered norm (frozen & trainable, with & without residual) + weightless & weighted plain norm.
    for centered in (True, False):
        for w in (w_frozen, w_train):
            fused_rms_norm(x, w, 1e-5, centered=centered).sum().backward()
            if centered:
                fused_rms_norm(x, w, 1e-8, centered=True, residual=res).sum().backward()
    fused_rms_norm(x, None, 1e-5, centered=False).sum().backward()
    for wp, wpre in ((w_frozen, w_frozen), (w_train, w_train)):
        r_out, n_out = fused_post_residual_pre_norm(x, res, wp, wpre, 1e-8, 1e-5)
        (r_out.sum() + n_out.sum()).backward()

    # QK-norm + RoPE (with & without RoPE).
    qk = torch.randn((1, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones((1, 4, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, 4, head_dim), device=device, dtype=dtype)
    fused_qk_norm_rope(qk, cos, sin, scale=3.87, eps=1e-5).sum().backward()
    fused_qk_norm_rope(qk, None, None, scale=3.87, eps=1e-5).sum().backward()

    # Attention gate mul (plain and fused-with-o_proj with/without Philox dropout) + fast_lora_linear dropout.
    a = torch.randn((1, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
    g = torch.randn((1, 4, 2 * head_dim), device=device, dtype=dtype, requires_grad=True)
    fused_attn_gate_mul(a, g).sum().backward()
    w_o = torch.randn((hidden_size, 2 * head_dim), device=device, dtype=dtype)
    la_o = torch.randn((8, 2 * head_dim), device=device, dtype=dtype, requires_grad=True)
    lb_o = torch.randn((hidden_size, 8), device=device, dtype=dtype, requires_grad=True)
    w_p = torch.randn((256, hidden_size), device=device, dtype=dtype)
    la_p = torch.randn((8, hidden_size), device=device, dtype=dtype, requires_grad=True)
    lb_p = torch.randn((256, 8), device=device, dtype=dtype, requires_grad=True)
    mg = torch.randn((1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    mu = torch.randn((1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    w_d = torch.randn((hidden_size, 256), device=device, dtype=dtype)
    la_d = torch.randn((8, 256), device=device, dtype=dtype, requires_grad=True)
    lb_d = torch.randn((hidden_size, 8), device=device, dtype=dtype, requires_grad=True)

    # Warm both scalar-seed (eager/checkpointed) and pointer-seed (CUDA graph) Philox variants.
    seed_buf = torch.ones((1,), device=device, dtype=torch.int32)
    for use_graph_seed in (False, True):
        ctx_mgr = graph_seed_context(seed_buf) if use_graph_seed else contextlib.nullcontext()
        with ctx_mgr:
            for dp in (0.0, 0.05) if not use_graph_seed else (0.05,):
                fused_attn_gate_linear(a, g, w_o, None, la_o, lb_o, 2.0, dp).sum().backward()
                fast_lora_linear(g, w_o, None, la_o, lb_o, 2.0, dp).sum().backward()
                y1, y2 = fused_dual_lora_linear(x, w_p, la_p, lb_p, 2.0, w_p, la_p, lb_p, 2.0, dp, w_frozen, 1e-5)
                (y1.sum() + y2.sum()).backward()
                yq, yk, yv, yg = fused_qkvg_lora_linear(
                    x, w_p, la_p, lb_p, 2.0, w_p, la_p, lb_p, 2.0, w_p, la_p, lb_p, 2.0, w_p, dp, w_frozen, 1e-5
                )
                (yq.sum() + yk.sum() + yv.sum() + yg.sum()).backward()
                fused_silu_mul_linear(mg, mu, w_d, None, la_d, lb_d, 2.0, dp).sum().backward()
    fused_silu_mul_linear(mg, mu, w_d, None).sum().backward()
