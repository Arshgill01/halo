#!/usr/bin/env python
"""Muse Glimmer fused Triton kernels, stateless Philox LoRA dropout, fused softcapped head CE, and submodule selective
gradient checkpointing: forward and backward numerical parity against stock upstream transformers on CUDA."""

from __future__ import annotations

import copy

import torch
import triton
from peft import LoraConfig, get_peft_model

from halo.kernels.muse_glimmer import (
    OffloadSession,
    _philox_dropout_fwd_kernel,
    fast_lora_linear,
    fused_attn_gate_linear,
    fused_dual_lora_linear,
    fused_post_residual_pre_norm,
    fused_qk_norm_rope,
    fused_qkvg_lora_linear,
    fused_rms_norm,
    fused_silu_mul_linear,
    graph_seed_context,
    offload_session_context,
    reset_graph_salt,
)
from halo.models.families import muse_glimmer as mg
from tests.common.harness import gpu_test_main, record_check
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

DEV = "cuda"
FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]


def _philox_mask(shape: tuple[int, ...], seed: int, p: float) -> torch.Tensor:
    ones = torch.ones(shape, device=DEV, dtype=torch.float32)
    out = torch.empty_like(ones)
    n = ones.numel()
    _philox_dropout_fwd_kernel[(triton.cdiv(n, 4096),)](
        ones.view(-1),
        out.view(-1),
        ones,
        n,
        seed,
        p,
        1.0 / (1.0 - p),
        USE_SEED_PTR=False,
        BLOCK=1024,
        num_warps=8,
    )
    return out


def check_norm_and_rope_kernels() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 16, 256, device=DEV, dtype=torch.float32)
    res = torch.randn_like(x)
    wp = torch.randn(256, device=DEV, dtype=torch.float32) * 0.1
    wpre = torch.randn(256, device=DEV, dtype=torch.float32) * 0.1
    dr, dn = torch.randn_like(x), torch.randn_like(x)

    x1, r1, wp1, wpre1 = [t.clone().requires_grad_(True) for t in (x, res, wp, wpre)]
    ro1, no1 = fused_post_residual_pre_norm(x1, r1, wp1, wpre1, 1e-8, 1e-5)
    ((ro1 * dr).sum() + (no1 * dn).sum()).backward()

    x2, r2, wp2, wpre2 = [t.clone().requires_grad_(True) for t in (x, res, wp, wpre)]
    ro2 = fused_rms_norm(x2, wp2, 1e-8, centered=True, residual=r2)
    no2 = fused_rms_norm(ro2, wpre2, 1e-5, centered=True)
    ((ro2 * dr).sum() + (no2 * dn).sum()).backward()

    for got, ref in (
        (ro1, ro2),
        (no1, no2),
        (x1.grad, x2.grad),
        (r1.grad, r2.grad),
        (wp1.grad, wp2.grad),
        (wpre1.grad, wpre2.grad),
    ):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # QK-norm + RoPE and NoPE (unit-circle cos/sin matching RotaryEmbedding)
    qk = torch.randn(2, 16, 4, 64, device=DEV, dtype=torch.float32)
    theta = torch.randn(2, 16, 32, device=DEV, dtype=torch.float32)
    emb = torch.cat((theta, theta), dim=-1)
    cos = emb.cos()
    sin = emb.sin()
    dy = torch.randn(2, 4, 16, 64, device=DEV, dtype=torch.float32)
    for c_in, s_in in ((cos, sin), (None, None)):
        q1 = qk.clone().requires_grad_(True)
        y1 = fused_qk_norm_rope(q1, c_in, s_in, scale=3.87, eps=1e-5)
        (y1 * dy).sum().backward()

        q2 = qk.clone().requires_grad_(True)
        xf = q2.transpose(1, 2).float()
        y2 = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)) * 3.87
        if c_in is not None:
            half = 32
            rot = torch.cat((-y2[..., half:], y2[..., :half]), dim=-1)
            y2 = y2 * c_in.unsqueeze(1) + rot * s_in.unsqueeze(1)
        (y2 * dy).sum().backward()
        torch.testing.assert_close(y1, y2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(q1.grad, q2.grad, rtol=1e-4, atol=1e-4)


def check_fused_lora_and_philox_kernels() -> None:
    torch.manual_seed(1)
    b, t, d, inter, r = 2, 16, 128, 256, 16
    p = 0.25
    x = torch.randn(b, t, d, device=DEV)
    w1 = torch.randn(inter, d, device=DEV) * 0.02
    a1 = torch.randn(r, d, device=DEV) * 0.02
    b1 = torch.randn(inter, r, device=DEV) * 0.02
    w2 = torch.randn(inter, d, device=DEV) * 0.02
    a2 = torch.randn(r, d, device=DEV) * 0.02
    b2 = torch.randn(inter, r, device=DEV) * 0.02
    w3 = torch.randn(64, d, device=DEV) * 0.02
    a3 = torch.randn(r, d, device=DEV) * 0.02
    b3 = torch.randn(64, r, device=DEV) * 0.02
    wg = torch.randn(inter, d, device=DEV) * 0.02

    # 1. fast_lora_linear with Philox dropout
    dy = torch.randn(b, t, inter, device=DEV)
    torch.manual_seed(11)
    seed = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())
    torch.manual_seed(11)
    xt, at, bt = [z.clone().requires_grad_(True) for z in (x, a1, b1)]
    yt = fast_lora_linear(xt, w1, None, at, bt, 2.0, p)
    (yt * dy).sum().backward()

    m = _philox_mask((b, t, d), seed, p)
    xr, ar, br = [z.clone().requires_grad_(True) for z in (x, a1, b1)]
    yr = xr @ w1.t() + 2.0 * (((xr * m) @ ar.t()) @ br.t())
    (yr * dy).sum().backward()
    for got, ref in ((yt, yr), (xt.grad, xr.grad), (at.grad, ar.grad), (bt.grad, br.grad)):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # 2. fused_dual_lora_linear
    dy1, dy2 = torch.randn(b, t, inter, device=DEV), torch.randn(b, t, inter, device=DEV)
    torch.manual_seed(22)
    s1 = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())
    s2 = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())
    torch.manual_seed(22)
    xt, a1t, b1t, a2t, b2t = [z.clone().requires_grad_(True) for z in (x, a1, b1, a2, b2)]
    y1t, y2t = fused_dual_lora_linear(xt, w1, a1t, b1t, 2.0, w2, a2t, b2t, 2.0, p)
    ((y1t * dy1).sum() + (y2t * dy2).sum()).backward()

    m1, m2 = _philox_mask((b, t, d), s1, p), _philox_mask((b, t, d), s2, p)
    xr, a1r, b1r, a2r, b2r = [z.clone().requires_grad_(True) for z in (x, a1, b1, a2, b2)]
    y1r = xr @ w1.t() + 2.0 * (((xr * m1) @ a1r.t()) @ b1r.t())
    y2r = xr @ w2.t() + 2.0 * (((xr * m2) @ a2r.t()) @ b2r.t())
    ((y1r * dy1).sum() + (y2r * dy2).sum()).backward()
    for got, ref in ((y1t, y1r), (y2t, y2r), (xt.grad, xr.grad), (a1t.grad, a1r.grad), (b2t.grad, b2r.grad)):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # 2b. fused_dual_lora_linear with fused centered RMSNorm (slim-norm path)
    nw = torch.randn(d, device=DEV) * 0.1
    torch.manual_seed(22)
    xt, a1t, b1t, a2t, b2t, nwt = [z.clone().requires_grad_(True) for z in (x, a1, b1, a2, b2, nw)]
    y1t, y2t = fused_dual_lora_linear(xt, w1, a1t, b1t, 2.0, w2, a2t, b2t, 2.0, p, nwt, 1e-5)
    ((y1t * dy1).sum() + (y2t * dy2).sum()).backward()

    xr, a1r, b1r, a2r, b2r, nwr = [z.clone().requires_grad_(True) for z in (x, a1, b1, a2, b2, nw)]
    xn = fused_rms_norm(xr, nwr, 1e-5, centered=True)
    y1r = xn @ w1.t() + 2.0 * (((xn * m1) @ a1r.t()) @ b1r.t())
    y2r = xn @ w2.t() + 2.0 * (((xn * m2) @ a2r.t()) @ b2r.t())
    ((y1r * dy1).sum() + (y2r * dy2).sum()).backward()
    for got, ref in ((y1t, y1r), (y2t, y2r), (xt.grad, xr.grad), (nwt.grad, nwr.grad), (a1t.grad, a1r.grad)):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # 3. fused_qkvg_lora_linear (plain and fused centered RMSNorm)
    dy3, dyg = torch.randn(b, t, 64, device=DEV), torch.randn(b, t, inter, device=DEV)
    torch.manual_seed(33)
    sq = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())
    sk = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())
    sv = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())
    torch.manual_seed(33)
    xt, a1t, b1t, a2t, b2t, a3t, b3t = [z.clone().requires_grad_(True) for z in (x, a1, b1, a2, b2, a3, b3)]
    yq, yk, yv, yg = fused_qkvg_lora_linear(xt, w1, a1t, b1t, 2.0, w2, a2t, b2t, 2.0, w3, a3t, b3t, 2.0, wg, p)
    ((yq * dy1).sum() + (yk * dy2).sum() + (yv * dy3).sum() + (yg * dyg).sum()).backward()

    mq, mk, mv = _philox_mask((b, t, d), sq, p), _philox_mask((b, t, d), sk, p), _philox_mask((b, t, d), sv, p)
    xr, a1r, b1r, a2r, b2r, a3r, b3r = [z.clone().requires_grad_(True) for z in (x, a1, b1, a2, b2, a3, b3)]
    yqr = xr @ w1.t() + 2.0 * (((xr * mq) @ a1r.t()) @ b1r.t())
    ykr = xr @ w2.t() + 2.0 * (((xr * mk) @ a2r.t()) @ b2r.t())
    yvr = xr @ w3.t() + 2.0 * (((xr * mv) @ a3r.t()) @ b3r.t())
    ygr = xr @ wg.t()
    ((yqr * dy1).sum() + (ykr * dy2).sum() + (yvr * dy3).sum() + (ygr * dyg).sum()).backward()
    for got, ref in ((yq, yqr), (yk, ykr), (yv, yvr), (yg, ygr), (xt.grad, xr.grad), (a3t.grad, a3r.grad)):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # 4. fused_silu_mul_linear & fused_attn_gate_linear with Philox dropout
    g, u = torch.randn(b, t, inter, device=DEV), torch.randn(b, t, inter, device=DEV)
    wd = torch.randn(d, inter, device=DEV) * 0.02
    lad = torch.randn(r, inter, device=DEV) * 0.02
    lbd = torch.randn(d, r, device=DEV) * 0.02
    dyd = torch.randn(b, t, d, device=DEV)
    torch.manual_seed(44)
    sd = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())
    torch.manual_seed(44)
    g1, u1, lad1, lbd1 = [z.clone().requires_grad_(True) for z in (g, u, lad, lbd)]
    yd1 = fused_silu_mul_linear(g1, u1, wd, None, lad1, lbd1, 2.0, p)
    (yd1 * dyd).sum().backward()
    md = _philox_mask((b, t, inter), sd, p)
    g2, u2, lad2, lbd2 = [z.clone().requires_grad_(True) for z in (g, u, lad, lbd)]
    act2 = torch.nn.functional.silu(g2) * u2
    yd2 = act2 @ wd.t() + 2.0 * (((act2 * md) @ lad2.t()) @ lbd2.t())
    (yd2 * dyd).sum().backward()
    for got, ref in ((yd1, yd2), (g1.grad, g2.grad), (u1.grad, u2.grad), (lad1.grad, lad2.grad), (lbd1.grad, lbd2.grad)):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    a_in = torch.randn(b, t, 4, 32, device=DEV)
    ag_in = torch.randn(b, t, 128, device=DEV)
    wo = torch.randn(d, 128, device=DEV) * 0.02
    lao = torch.randn(r, 128, device=DEV) * 0.02
    lbo = torch.randn(d, r, device=DEV) * 0.02
    torch.manual_seed(55)
    so = int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())
    torch.manual_seed(55)
    a1o, ag1, lao1, lbo1 = [z.clone().requires_grad_(True) for z in (a_in, ag_in, lao, lbo)]
    yo1 = fused_attn_gate_linear(a1o, ag1, wo, None, lao1, lbo1, 2.0, p)
    (yo1 * dyd).sum().backward()
    mo = _philox_mask((b, t, 128), so, p)
    a2o, ag2, lao2, lbo2 = [z.clone().requires_grad_(True) for z in (a_in, ag_in, lao, lbo)]
    gated2 = a2o.reshape(b, t, 128) * torch.sigmoid(ag2)
    yo2 = gated2 @ wo.t() + 2.0 * (((gated2 * mo) @ lao2.t()) @ lbo2.t())
    (yo2 * dyd).sum().backward()
    for got, ref in ((yo1, yo2), (a1o.grad, a2o.grad), (ag1.grad, ag2.grad), (lao1.grad, lao2.grad), (lbo1.grad, lbo2.grad)):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def check_end_to_end_tiny_lora_and_sub_ckpt_parity() -> None:
    torch.manual_seed(0)
    base = tiny_family_model(FAMILY).to(device=DEV, dtype=torch.float32)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    ref_model = get_peft_model(copy.deepcopy(base), lora_cfg).to(device=DEV, dtype=torch.float32).train()
    # Non-zero lora_B so LoRA backward gradients flow into both A and B on step 1.
    for name, param in ref_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.02)
    patched_model = copy.deepcopy(ref_model).train()

    ids = torch.randint(0, base.config.text_config.vocab_size, (2, 16), device=DEV)
    labels = ids.clone()
    labels[:, :5] = -100

    # Reference unpatched forward (before applying patches).
    ref_out = ref_model(input_ids=ids, labels=labels)
    ref_out.loss.backward()

    mg.apply_muse_glimmer_patches()
    out = patched_model(input_ids=ids, labels=labels)
    assert out.logits is None and hasattr(out, "token_accuracy")
    out.loss.backward()

    torch.testing.assert_close(out.loss, ref_out.loss, rtol=1e-4, atol=1e-4)
    for (n1, p1), (_, p2) in zip(patched_model.named_parameters(), ref_model.named_parameters(), strict=True):
        if p1.requires_grad:
            torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-3, atol=1e-3, msg=f"grad mismatch on {n1}")

    # Verify both submodule checkpointing modes ("attn" and "mlp") reproduce the same loss and gradients.
    for mode in ("attn", "mlp"):
        sub_model = copy.deepcopy(ref_model).train()
        sub_model.zero_grad(set_to_none=True)
        sub_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        sub_model.enable_input_require_grads()
        lm = sub_model.base_model.model.model.language_model
        for layer in lm.layers:
            layer.gradient_checkpointing = False
            setattr(layer, mg._SUB_CKPT_ATTR, mode)
        try:
            sub_out = sub_model(input_ids=ids, labels=labels)
            sub_out.loss.backward()
        finally:
            for layer in lm.layers:
                layer.gradient_checkpointing = True
                setattr(layer, mg._SUB_CKPT_ATTR, None)
        torch.testing.assert_close(sub_out.loss, ref_out.loss, rtol=1e-4, atol=1e-4)
        for (n1, p1), (_, p2) in zip(sub_model.named_parameters(), ref_model.named_parameters(), strict=True):
            if p1.requires_grad:
                torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-3, atol=1e-3, msg=f"{mode} ckpt mismatch on {n1}")


def check_graph_seed_and_offload_parity() -> None:
    torch.manual_seed(7)
    b, t, d, inter, r = 2, 16, 128, 256, 16
    p = 0.25
    x = torch.randn(b, t, d, device=DEV)
    w = torch.randn(inter, d, device=DEV) * 0.02
    a = torch.randn(r, d, device=DEV) * 0.02
    lb = torch.randn(inter, r, device=DEV) * 0.02
    dy = torch.randn(b, t, inter, device=DEV)

    # 1. Pointer-seed Philox parity: seed_buf=[100] with first op salt=1 matches the LCG-mixed int32 scalar seed.
    seed_buf = torch.tensor([100], dtype=torch.int32, device=DEV)
    xp, ap, bp = [z.clone().requires_grad_(True) for z in (x, a, lb)]
    with graph_seed_context(seed_buf):
        reset_graph_salt()
        yp = fast_lora_linear(xp, w, None, ap, bp, 2.0, p)
        (yp * dy).sum().backward()
    mixed_seed = ((100 * 1664525 + 1 * 1013904223) + (1 << 31)) % (1 << 32) - (1 << 31)
    m = _philox_mask((b, t, d), mixed_seed, p)
    xr, ar, br = [z.clone().requires_grad_(True) for z in (x, a, lb)]
    yr = xr @ w.t() + 2.0 * (((xr * m) @ ar.t()) @ br.t())
    (yr * dy).sum().backward()
    for got, ref in ((yp, yr), (xp.grad, xr.grad), (ap.grad, ar.grad), (bp.grad, br.grad)):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # 2. OffloadSession multi-layer + multi-step pinned-pool reuse matches HBM bit-for-bit.
    g = torch.randn(b, t, inter, device=DEV)
    u = torch.randn(b, t, inter, device=DEV)
    wd = torch.randn(d, inter, device=DEV) * 0.02
    lad = torch.randn(r, inter, device=DEV) * 0.02
    lbd = torch.randn(d, r, device=DEV) * 0.02
    dyd = torch.randn(b, t, d, device=DEV)
    for step in range(2):
        torch.manual_seed(90 + step)
        gh, uh, ah, bh = [z.clone().requires_grad_(True) for z in (g, u, lad, lbd)]
        yh = fused_silu_mul_linear(gh, uh, wd, None, ah, bh, 2.0, p, offload=False)
        (yh * dyd).sum().backward()

        torch.manual_seed(90 + step)
        go, uo, ao, bo = [z.clone().requires_grad_(True) for z in (g, u, lad, lbd)]
        sess = OffloadSession(torch.device(DEV), max_inflight_d2h=2, prefetch_lookahead=2)
        with offload_session_context(sess):
            yo = fused_silu_mul_linear(go, uo, wd, None, ao, bo, 2.0, p, offload=True)
        sess.prefetch_initial()
        (yo * dyd).sum().backward()
        for got, ref in ((yo, yh), (go.grad, gh.grad), (uo.grad, uh.grad), (ao.grad, ah.grad), (bo.grad, bh.grad)):
            torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "norm_and_rope_kernels", check_norm_and_rope_kernels)
    record_check(checks, "fused_lora_and_philox_kernels", check_fused_lora_and_philox_kernels)
    record_check(checks, "graph_seed_and_offload_parity", check_graph_seed_and_offload_parity)
    record_check(checks, "end_to_end_tiny_lora_and_sub_ckpt_parity", check_end_to_end_tiny_lora_and_sub_ckpt_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
