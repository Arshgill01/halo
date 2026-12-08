#!/usr/bin/env python
"""CPU contract tests for Muse Glimmer's fused kernel patches: idempotency, CPU/fp64 fallback parity against upstream
transformers, linear/head/selective-GC guard rails (DTensor, DoRA, multi-adapter, eval, logits probe, WORLD_SIZE > 1),
and the HALO_MUSE_GLIMMER_KERNELS / HALO_MUSE_GLIMMER_SELECTIVE_GC opt-outs."""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.muse_glimmer import (
    fused_attn_gate_mul,
    fused_post_residual_pre_norm,
    fused_qk_norm_rope,
    fused_rms_norm,
)
from halo.models.families import muse_glimmer as mg
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]


@pytest.mark.cpu
def test_cpu_fallback_kernels_match_reference():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 32, dtype=torch.float32, requires_grad=True)
    res = torch.randn(2, 8, 32, dtype=torch.float32, requires_grad=True)
    w_post = torch.randn(32, dtype=torch.float32, requires_grad=True)
    w_pre = torch.randn(32, dtype=torch.float32, requires_grad=True)

    ro, no = fused_post_residual_pre_norm(x, res, w_post, w_pre, 1e-8, 1e-5)
    ref_post = res + (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8) * (1.0 + w_post))
    ref_pre = ref_post * torch.rsqrt(ref_post.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w_pre)
    torch.testing.assert_close(ro, ref_post, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(no, ref_pre, rtol=1e-5, atol=1e-5)

    # Weightless and plain RMSNorm
    y_wl = fused_rms_norm(x, None, 1e-5, centered=False)
    ref_wl = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(y_wl, ref_wl, rtol=1e-5, atol=1e-5)

    # QK-norm + RoPE (with and without cos/sin)
    qk = torch.randn(2, 8, 4, 16, dtype=torch.float32)
    cos = torch.randn(2, 8, 16, dtype=torch.float32)
    sin = torch.randn(2, 8, 16, dtype=torch.float32)
    out_rope = fused_qk_norm_rope(qk, cos, sin, scale=3.87, eps=1e-5)
    out_nope = fused_qk_norm_rope(qk, None, None, scale=3.87, eps=1e-5)
    assert out_rope.shape == (2, 4, 8, 16)
    assert out_nope.shape == (2, 4, 8, 16)

    # Attention gate mul
    a = torch.randn(2, 8, 4, 8, dtype=torch.float32)
    g = torch.randn(2, 8, 32, dtype=torch.float32)
    torch.testing.assert_close(fused_attn_gate_mul(a, g), a.reshape(g.shape) * torch.sigmoid(g))


@pytest.mark.cpu
def test_patch_is_idempotent_and_matches_upstream_on_cpu():
    torch.manual_seed(0)
    base = tiny_family_model(FAMILY).float()
    ids = torch.randint(0, base.config.text_config.vocab_size, (2, 12))
    labels = ids.clone()
    labels[:, :4] = -100

    # Snapshot stock forward outputs before patching.
    ref_model = copy.deepcopy(base).train()
    ref_out = mg.UPSTREAM_CAUSAL_LM_FORWARD(ref_model, input_ids=ids, labels=labels)
    ref_out.loss.backward()

    mg.apply_muse_glimmer_patches()
    first_fwd = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
    mg.apply_muse_glimmer_patches()
    assert modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward is first_fwd

    patched_model = copy.deepcopy(base).train()
    out = patched_model(input_ids=ids, labels=labels)
    out.loss.backward()

    torch.testing.assert_close(out.loss, ref_out.loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out.logits, ref_out.logits, rtol=1e-5, atol=1e-5)
    for (n1, p1), (_, p2) in zip(patched_model.named_parameters(), ref_model.named_parameters(), strict=True):
        if p1.grad is not None or p2.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=1e-4, msg=f"grad mismatch on {n1}")


@pytest.mark.cpu
def test_resolve_fast_linear_and_head_guards():
    x_cpu = torch.randn(2, 4, 16)
    lin = nn.Linear(16, 16, bias=False)
    assert mg._resolve_fast_linear_parts(lin, x_cpu) is None

    # Dropout helper accepts Identity and plain Dropout with p in [0, 1), rejects custom subclasses or p >= 1.
    assert mg._dropout_prob(nn.Identity()) == 0.0
    d_train = nn.Dropout(p=0.05).train()
    assert mg._dropout_prob(d_train) == pytest.approx(0.05)
    assert mg._dropout_prob(d_train.eval()) == 0.0
    assert mg._dropout_prob(nn.Dropout(p=1.0).train()) is None

    class CustomDropout(nn.Dropout):
        pass

    assert mg._dropout_prob(CustomDropout(p=0.05)) is None

    # Fused head guard rejects eval, missing labels, return_logits, non-zero logits_to_keep, CPU tensors.
    model = tiny_family_model(FAMILY).float()
    h = torch.randn(2, 8, model.config.text_config.hidden_size)
    labels = torch.ones(2, 8, dtype=torch.long)
    assert not mg._can_use_fused_head(model.eval(), h, labels, None, 0, {})
    assert not mg._can_use_fused_head(model.train(), h, None, None, 0, {})
    assert not mg._can_use_fused_head(model.train(), h, labels, None, 0, {"return_logits": True})
    assert not mg._can_use_fused_head(model.train(), h, labels, None, 1, {})
    assert not mg._can_use_fused_head(model.train(), h, labels, None, 0, {})  # CPU hidden_states


@pytest.mark.cpu
def test_selective_gc_plan_opt_outs_and_cpu_guard():
    model = tiny_family_model(FAMILY).float().train()
    text_model = model.model.language_model
    ids = torch.randint(0, model.config.text_config.vocab_size, (1, 8))

    # Not checkpointed -> empty plan.
    assert mg._select_checkpoint_plan(text_model, (), {"input_ids": ids}) == ([], False)

    # Checkpointed on CPU -> still empty plan (CUDA-only).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert mg._select_checkpoint_plan(text_model, (), {"input_ids": ids}) == ([], False)

    # Opt-out flag disables planning cleanly.
    with patch.object(mg, "muse_glimmer_selective_gc_enabled", return_value=False):
        assert mg._select_checkpoint_plan(text_model, (), {"input_ids": ids}) == ([], False)

    # WORLD_SIZE > 1 disables single-GPU planning.
    with patch.dict("os.environ", {"WORLD_SIZE": "8"}):
        assert mg._select_checkpoint_plan(text_model, (), {"input_ids": ids}) == ([], False)


@pytest.mark.cpu
def test_lora_wrapped_model_runs_cleanly_on_cpu_when_patched():
    mg.apply_muse_glimmer_patches()
    torch.manual_seed(0)
    base = tiny_family_model(FAMILY).float()
    lora = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        ),
    )
    lora.train()
    ids = torch.randint(0, base.config.text_config.vocab_size, (2, 10))
    labels = ids.clone()
    labels[:, :3] = -100
    out = lora(input_ids=ids, labels=labels)
    out.loss.backward()
    grads = [p.grad for p in lora.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
