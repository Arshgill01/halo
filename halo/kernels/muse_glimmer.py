"""Fused Triton kernels and low-overhead linear/head paths for Muse Glimmer: centered and plain RMSNorm (with optional
residual fusion), fused QK-norm + scale + RoPE, fused attention output sigmoid gating, fast autocast-aware LoRA linear,
and supervised-token compacted fused linear cross-entropy with softcap."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# ``HALO_MUSE_GLIMMER_KERNELS=0`` leaves Muse Glimmer on stock transformers ops.
_MUSE_GLIMMER_KERNELS_ENABLED = env_flag("HALO_MUSE_GLIMMER_KERNELS", True)
# ``HALO_MUSE_GLIMMER_SELECTIVE_GC=0`` keeps full gradient checkpointing on every Muse Glimmer layer.
_MUSE_GLIMMER_SELECTIVE_GC_ENABLED = env_flag("HALO_MUSE_GLIMMER_SELECTIVE_GC", True)

# Max width handled by the single-block row-resident RMSNorm kernel.
_MAX_RMS_BLOCK = 16384


def muse_glimmer_kernels_enabled() -> bool:
    return _MUSE_GLIMMER_KERNELS_ENABLED


def muse_glimmer_selective_gc_enabled() -> bool:
    return _MUSE_GLIMMER_SELECTIVE_GC_ENABLED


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


@triton.jit(do_not_specialize=["n_bt"])
def _qk_norm_rope_bwd_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    dout_ptr,
    rstd_ptr,
    dx_ptr,
    n_bt,
    seq_len,
    n_heads,
    stride_x_bt,
    stride_x_h,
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

    if HAS_ROPE:
        cs_off = b * stride_cos_b + t * stride_cos_t
        c1 = tl.load(cos_ptr + cs_off + offs).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_D + offs).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + offs).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_D + offs).to(tl.float32)
        dn1 = do1 * c1 + do2 * s2
        dn2 = -do1 * s1 + do2 * c2
    else:
        dn1 = do1
        dn2 = do2

    x_base = x_ptr + bt * stride_x_bt + h * stride_x_h
    x1 = tl.load(x_base + offs).to(tl.float32)
    x2 = tl.load(x_base + HALF_D + offs).to(tl.float32)
    rstd = tl.load(rstd_ptr + bt * n_heads + h)

    m1 = dn1 * scale
    m2 = dn2 * scale
    c = ((tl.sum(m1 * x1, axis=0) + tl.sum(m2 * x2, axis=0)) / (2 * HALF_D)) * rstd * rstd
    dx1 = rstd * (m1 - x1 * c)
    dx2 = rstd * (m2 - x2 * c)

    dx_base = dx_ptr + bt * stride_x_bt + h * stride_x_h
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
        if has_rope:
            ctx.save_for_backward(x, cos, sin, rstd)
        else:
            ctx.save_for_backward(x, rstd)
        ctx.has_rope = has_rope
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_rope:
            x, cos, sin, rstd = ctx.saved_tensors
            stride_cos_b = 0 if cos.shape[0] == 1 else cos.stride(0)
            stride_cos_t = cos.stride(1)
            cos_ptr, sin_ptr = cos, sin
        else:
            x, rstd = ctx.saved_tensors
            stride_cos_b = stride_cos_t = 0
            cos_ptr = sin_ptr = x

        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        b, t, h, d = x.shape
        n_bt = b * t
        half_d = d // 2
        dx = torch.empty_like(x)
        _qk_norm_rope_bwd_kernel[(n_bt * h,)](
            x,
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
    n_elems,
    seed,
    p,
    inv_keep,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    x = tl.load(x_ptr + offs, mask=mask)
    rnd = tl.rand(seed, offs.to(tl.int32))
    kept = tl.where(rnd >= p, x.to(tl.float32) * inv_keep, 0.0)
    tl.store(out_ptr + offs, kept.to(x.dtype), mask=mask)


@triton.jit(do_not_specialize=["n_elems", "seed", "p", "inv_keep"])
def _philox_dropout_bwd_recomp_kernel(
    x_ptr,
    gx_base_ptr,
    gx_drop_ptr,
    x_drop_out_ptr,
    n_elems,
    seed,
    p,
    inv_keep,
    UPDATE_GX: tl.constexpr,
    WRITE_XDROP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    keep = tl.rand(seed, offs.to(tl.int32)) >= p
    if UPDATE_GX:
        gxb = tl.load(gx_base_ptr + offs, mask=mask).to(tl.float32)
        gxd = tl.load(gx_drop_ptr + offs, mask=mask).to(tl.float32)
        tl.store(gx_base_ptr + offs, gxb + tl.where(keep, gxd * inv_keep, 0.0), mask=mask)
    if WRITE_XDROP:
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        tl.store(x_drop_out_ptr + offs, tl.where(keep, x * inv_keep, 0.0), mask=mask)


@triton.jit(do_not_specialize=["n_elems", "seed", "p", "inv_keep"])
def _attn_gate_mul_bwd_kernel(
    a_ptr,
    g_ptr,
    dy_ptr,
    dy_drop_ptr,
    da_ptr,
    dg_ptr,
    gated_ptr,
    n_elems,
    seed,
    p,
    inv_keep,
    WRITE_GATED: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(g)
    if HAS_DROPOUT:
        keep = tl.rand(seed, offs.to(tl.int32)) >= p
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
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask).to(tl.float32)
    out = g * tl.sigmoid(g) * u
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elems", "seed", "p", "inv_keep"])
def _silu_mul_bwd_recomp_kernel(
    gate_ptr,
    up_ptr,
    dact_ptr,
    dact_drop_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    n_elems,
    seed,
    p,
    inv_keep,
    WRITE_ACT: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask).to(tl.float32)
    dact = tl.load(dact_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(g)
    silu_g = g * s
    if HAS_DROPOUT:
        keep = tl.rand(seed, offs.to(tl.int32)) >= p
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
        block = 1024
        _attn_gate_mul_fwd_kernel[(triton.cdiv(n_elems, block),)](a, g, out, n_elems, BLOCK=block, num_warps=4)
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
        _attn_gate_mul_bwd_kernel[(triton.cdiv(n_elems, block),)](
            a,
            g,
            dy,
            dy,
            da,
            dg,
            a,
            n_elems,
            0,
            0.0,
            1.0,
            WRITE_GATED=False,
            HAS_DROPOUT=False,
            BLOCK=block,
            num_warps=4,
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


def _linear_fwd_2d(
    x2d: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor | None,
    lora_b: torch.Tensor | None,
    scaling: float,
    dropout_p: float = 0.0,
    inplace_dropout: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    dtype = x2d.dtype
    w = base_w if base_w.dtype == dtype else base_w.to(dtype)
    if base_b is None:
        out = torch.mm(x2d, w.t())
    else:
        bias = base_b if base_b.dtype == dtype else base_b.to(dtype)
        out = torch.addmm(bias, x2d, w.t())
    h = None
    seed = 0
    if lora_a is not None and lora_b is not None:
        a = lora_a if lora_a.dtype == dtype else lora_a.to(dtype)
        b = lora_b if lora_b.dtype == dtype else lora_b.to(dtype)
        if dropout_p > 0.0:
            seed = _draw_philox_seed()
            inv_keep = 1.0 / (1.0 - dropout_p)
            x_lora = x2d if inplace_dropout else torch.empty_like(x2d)
            n_elems = x2d.numel()
            block = 1024
            _philox_dropout_fwd_kernel[(triton.cdiv(n_elems, block),)](
                x2d.view(-1),
                x_lora.view(-1),
                n_elems,
                seed,
                dropout_p,
                inv_keep,
                BLOCK=block,
                num_warps=4,
            )
            h = torch.mm(x_lora, a.t())
            if not inplace_dropout:
                del x_lora
        else:
            h = torch.mm(x2d, a.t())
        out.addmm_(h, b.t(), beta=1.0, alpha=scaling)
    return out, h, seed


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
    ) -> torch.Tensor:
        orig_shape = gate.shape
        g2d = _as_2d_contiguous(gate)
        u2d = _as_2d_contiguous(up)
        n_elems = g2d.numel()
        act = torch.empty_like(g2d)
        block = 1024
        _silu_mul_fwd_kernel[(triton.cdiv(n_elems, block),)](
            g2d.view(-1), u2d.view(-1), act.view(-1), n_elems, BLOCK=block, num_warps=4
        )
        out, h, seed = _linear_fwd_2d(
            act, base_w, base_b, lora_a, lora_b, scaling, dropout_p=dropout_p, inplace_dropout=True
        )
        del act

        has_lora = lora_a is not None and lora_b is not None
        if has_lora:
            ctx.save_for_backward(g2d, u2d, base_w, lora_a, lora_b, h)
        else:
            ctx.save_for_backward(g2d, u2d, base_w)
        ctx.has_lora = has_lora
        ctx.has_bias = base_b is not None
        ctx.bias_dtype = None if base_b is None else base_b.dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p if has_lora else 0.0
        ctx.seed = seed
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_lora:
            g2d, u2d, base_w, lora_a, lora_b, h = ctx.saved_tensors
        else:
            g2d, u2d, base_w = ctx.saved_tensors
            lora_a = lora_b = h = None

        _, _, needs_w, needs_bias, needs_a, needs_lb, _, _ = ctx.needs_input_grad
        dtype = g2d.dtype
        dy2d = grad_out.reshape(-1, base_w.shape[0])
        if dy2d.dtype != dtype:
            dy2d = dy2d.to(dtype)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        has_drop = ctx.dropout_p > 0.0
        grad_act, grad_act_drop, grad_h, grad_lb = _linear_bwd_2d_dinput(
            dy2d, base_w, lora_a, lora_b, h, ctx.scaling, needs_lb, needs_a, dropout_p=ctx.dropout_p
        )
        need_recomp = bool(needs_a or needs_w)
        dgate = torch.empty_like(g2d)
        dup = torch.empty_like(u2d)
        # When dropout is on and only LoRA A needs grad (frozen base), reuse grad_act_drop in-place for act_recomp.
        reuse_drop = has_drop and needs_a and not needs_w and grad_act_drop is not None
        act_recomp = grad_act_drop if reuse_drop else (torch.empty_like(g2d) if need_recomp else g2d)
        n_elems = g2d.numel()
        block = 1024
        inv_keep = (1.0 / (1.0 - ctx.dropout_p)) if has_drop else 1.0
        _silu_mul_bwd_recomp_kernel[(triton.cdiv(n_elems, block),)](
            g2d.view(-1),
            u2d.view(-1),
            grad_act.view(-1),
            (grad_act_drop if has_drop else grad_act).view(-1),
            dgate.view(-1),
            dup.view(-1),
            act_recomp.view(-1),
            n_elems,
            ctx.seed,
            ctx.dropout_p,
            inv_keep,
            WRITE_ACT=need_recomp,
            HAS_DROPOUT=has_drop,
            BLOCK=block,
            num_warps=4,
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
                _silu_mul_fwd_kernel[(triton.cdiv(n_elems, block),)](
                    g2d.view(-1), u2d.view(-1), act_plain.view(-1), n_elems, BLOCK=block, num_warps=4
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
        return dgate.view(ctx.orig_shape), dup.view(ctx.orig_shape), grad_w, grad_bias, grad_a, grad_lb, None, None


def fused_silu_mul_linear(
    gate: torch.Tensor,
    up: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    scaling: float = 1.0,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    return _FusedSiluMulLinear.apply(gate, up, base_w, base_b, lora_a, lora_b, float(scaling), float(dropout_p))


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
        block = 1024
        _attn_gate_mul_fwd_kernel[(triton.cdiv(n_elems, block),)](
            a2d.view(-1), g2d.view(-1), gated.view(-1), n_elems, BLOCK=block, num_warps=4
        )
        out, h, seed = _linear_fwd_2d(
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
        _attn_gate_mul_bwd_kernel[(triton.cdiv(n_elems, block),)](
            a2d.view(-1),
            g2d.view(-1),
            grad_gated.view(-1),
            (grad_gated_drop if has_drop else grad_gated).view(-1),
            da.view(-1),
            dg.view(-1),
            gated_recomp.view(-1),
            n_elems,
            ctx.seed,
            ctx.dropout_p,
            inv_keep,
            WRITE_GATED=need_recomp,
            HAS_DROPOUT=has_drop,
            BLOCK=block,
            num_warps=4,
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
        out, h, seed = _linear_fwd_2d(
            x2d, base_w, base_b, lora_a, lora_b, scaling, dropout_p=dropout_p, inplace_dropout=False
        )

        ctx.save_for_backward(x2d, base_w, lora_a, lora_b, h)
        ctx.has_bias = base_b is not None
        ctx.bias_dtype = None if base_b is None else base_b.dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.seed = seed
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
                _philox_dropout_bwd_recomp_kernel[(triton.cdiv(n_elems, block),)](
                    x2d.view(-1),
                    (grad_x if needs_x else x2d).view(-1),
                    (gx_drop if needs_x else x2d).view(-1),
                    x_drop.view(-1),
                    n_elems,
                    ctx.seed,
                    ctx.dropout_p,
                    inv_keep,
                    UPDATE_GX=bool(needs_x),
                    WRITE_XDROP=bool(needs_a),
                    BLOCK=block,
                    num_warps=4,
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
    for dp in (0.0, 0.05):
        fused_attn_gate_linear(a, g, w_o, None, la_o, lb_o, 2.0, dp).sum().backward()
        fast_lora_linear(g, w_o, None, la_o, lb_o, 2.0, dp).sum().backward()

    # Fused SiLU-mul + down_proj (recompute-on/off and dropout-on/off variants).
    mg = torch.randn((1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    mu = torch.randn((1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    w_d = torch.randn((hidden_size, 256), device=device, dtype=dtype)
    la_d = torch.randn((8, 256), device=device, dtype=dtype, requires_grad=True)
    lb_d = torch.randn((hidden_size, 8), device=device, dtype=dtype, requires_grad=True)
    for dp in (0.0, 0.05):
        fused_silu_mul_linear(mg, mu, w_d, None, la_d, lb_d, 2.0, dp).sum().backward()
    fused_silu_mul_linear(mg, mu, w_d, None).sum().backward()
