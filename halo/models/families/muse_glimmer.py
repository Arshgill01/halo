"""Fused Triton kernels and low-overhead LoRA / head-CE paths for Muse Glimmer. Idempotent; CPU, fp64, DTensor/TP
weights, LoRA with dropout/variants, eval, generation and head-probe calls stay on upstream's own forwards.
``HALO_MUSE_GLIMMER_KERNELS=0`` leaves upstream's classes untouched."""

from __future__ import annotations

import functools
import logging
import os

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as LoraLinear
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import is_silu_activation, resolve_fused_glu_mul
from halo.kernels.muse_glimmer import (
    OffloadSession,
    fast_lora_linear,
    fused_attn_gate_linear,
    fused_attn_gate_mul,
    fused_dual_lora_linear,
    fused_muse_head_ce,
    fused_post_residual_pre_norm,
    fused_qk_norm_rope,
    fused_qkvg_lora_linear,
    fused_rms_norm,
    fused_silu_mul_linear,
    graph_seed_context,
    muse_glimmer_cuda_graph_enabled,
    muse_glimmer_kernels_enabled,
    muse_glimmer_offload_enabled,
    muse_glimmer_selective_gc_enabled,
    offload_session_context,
    reset_graph_salt,
    warm_muse_glimmer_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_kernels"
_GLU_MUL_ATTR = "_halo_muse_glimmer_glu_mul"
_IS_SILU_ATTR = "_halo_muse_glimmer_is_silu"
_MEM_STATS_ATTR = "_halo_muse_glimmer_mem_stats"
_SUB_CKPT_ATTR = "_halo_muse_glimmer_sub_ckpt"
_MLP_OFFLOAD_ATTR = "_halo_muse_glimmer_mlp_offload"
_SLIM_NORM_ATTR = "_halo_muse_glimmer_slim_norm"
_GRAPH_STATE_ATTR = "_halo_muse_glimmer_graph_state"

# Memory safety bounds for dynamic submodule-level selective gradient checkpointing on single-GPU CUDA runs.
_SELECTIVE_GC_VRAM_FRACTION = 0.95
_OFFLOAD_VRAM_FRACTION = 0.88
_SELECTIVE_GC_LAYER_MARGIN = 1.04
_SELECTIVE_GC_MIN_WORKSPACE_BYTES = 5 * 1024**3
_OFFLOAD_HOST_RAM_FRACTION = 0.35
_OFFLOAD_HOST_RAM_CAP_BYTES = 80 * 1024**3
_OFFLOAD_MAX_LAYERS = 28
_GRAPH_MAX_BATCH_TOKENS = 8192
_GRAPH_SAFE_KWARGS = frozenset({"output_hidden_states", "output_attentions", "return_dict", "use_cache", "past_key_values"})

UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_ATTN_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_TEXT_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerTextModel.forward
UPSTREAM_CAUSAL_LM_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """False for DTensors (TP/FSDP-sharded views) so fused kernels never bypass distributed hooks."""
    return not hasattr(tensor, "_spec")


def _dropout_prob(mod: nn.Module) -> float | None:
    """Effective dropout probability for Identity / Dropout modules; ``None`` for custom dropout subclasses."""
    if isinstance(mod, nn.Identity):
        return 0.0
    if isinstance(mod, nn.Dropout) and type(mod) is nn.Dropout and 0.0 <= mod.p < 1.0:
        return float(mod.p) if mod.training else 0.0
    return None


def _resolve_fast_linear_parts(
    module: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, float, float] | None:
    """``(base_w, base_b, lora_a, lora_b, scaling, dropout_p)`` for a plain Linear or single-adapter LoRA Linear on
    CUDA; ``None`` when the module must run its own forward (TP/DTensor, DoRA, multi-adapter, CPU)."""
    if not x.is_cuda or x.dtype == torch.float64:
        return None
    if isinstance(module, nn.Linear) and type(module).forward is nn.Linear.forward:
        if _is_plain_tensor(module.weight) and (module.bias is None or _is_plain_tensor(module.bias)):
            return module.weight, module.bias, None, None, 1.0, 0.0
        return None
    if (
        isinstance(module, LoraLinear)
        and not module.disable_adapters
        and not module.merged
        and len(module.active_adapters) == 1
    ):
        adapter = module.active_adapters[0]
        dropout_p = _dropout_prob(module.lora_dropout[adapter]) if adapter in module.lora_dropout else None
        if (
            adapter in module.lora_A
            and module.lora_variant.get(adapter) is None
            and not module.use_dora.get(adapter, False)
            and dropout_p is not None
        ):
            base = module.get_base_layer()
            lora_a = module.lora_A[adapter]
            lora_b = module.lora_B[adapter]
            if (
                isinstance(base, nn.Linear)
                and type(base).forward is nn.Linear.forward
                and _is_plain_tensor(base.weight)
                and _is_plain_tensor(lora_a.weight)
                and _is_plain_tensor(lora_b.weight)
                and lora_b.bias is None
            ):
                autocast_on = torch.is_autocast_enabled("cuda")
                compute_dtype = torch.get_autocast_dtype("cuda") if autocast_on else x.dtype
                if (
                    autocast_on
                    or compute_dtype in (torch.bfloat16, torch.float16)
                    or lora_a.weight.dtype == compute_dtype
                ):
                    return base.weight, base.bias, lora_a.weight, lora_b.weight, float(module.scaling[adapter]), dropout_p
    return None


def _linear_forward(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast autocast-aware LoRA linear when eligible; otherwise ``module(x)``."""
    parts = _resolve_fast_linear_parts(module, x)
    if parts is not None and parts[2] is not None:
        base_w, base_b, lora_a, lora_b, scaling, dropout_p = parts
        autocast_on = torch.is_autocast_enabled("cuda")
        compute_dtype = torch.get_autocast_dtype("cuda") if autocast_on else x.dtype
        x_in = x if x.dtype == compute_dtype else x.to(compute_dtype)
        return fast_lora_linear(x_in, base_w, base_b, lora_a, lora_b, scaling, dropout_p)
    return module(x)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    weight = self.weight if self.with_scale else None
    if weight is not None and not _is_plain_tensor(weight):
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    return fused_rms_norm(hidden_states, weight, self.eps, centered=False)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.dtype == torch.float64 or not _is_plain_tensor(self.weight):
        return UPSTREAM_CENTERED_NORM_FORWARD(self, x)
    return fused_rms_norm(x, self.weight, self.eps, centered=True)


def _mlp_forward_impl(
    self,
    x: torch.Tensor,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 0.0,
) -> torch.Tensor:
    if not x.is_cuda or x.dtype == torch.float64:
        if norm_w is not None:
            x = fused_rms_norm(x, norm_w, norm_eps, centered=True)
        return UPSTREAM_MLP_FORWARD(self, x)
    if not hasattr(self, _IS_SILU_ATTR):
        act_fn = getattr(self, "act_fn", None)
        setattr(self, _IS_SILU_ATTR, is_silu_activation(act_fn))
        setattr(self, _GLU_MUL_ATTR, resolve_fused_glu_mul(act_fn))
    g_parts = _resolve_fast_linear_parts(self.gate_proj, x)
    u_parts = _resolve_fast_linear_parts(self.up_proj, x)
    if (
        g_parts is not None
        and u_parts is not None
        and g_parts[1] is None
        and u_parts[1] is None
        and g_parts[2] is not None
        and u_parts[2] is not None
        and g_parts[5] == u_parts[5]
    ):
        autocast_on = torch.is_autocast_enabled("cuda")
        compute_dtype = torch.get_autocast_dtype("cuda") if autocast_on else x.dtype
        x_in = x if x.dtype == compute_dtype else x.to(compute_dtype)
        gate, up = fused_dual_lora_linear(
            x_in,
            g_parts[0],
            g_parts[2],
            g_parts[3],
            g_parts[4],
            u_parts[0],
            u_parts[2],
            u_parts[3],
            u_parts[4],
            g_parts[5],
            norm_w,
            norm_eps,
        )
    else:
        if norm_w is not None:
            x = fused_rms_norm(x, norm_w, norm_eps, centered=True)
        gate = _linear_forward(self.gate_proj, x)
        up = _linear_forward(self.up_proj, x)
    if getattr(self, _IS_SILU_ATTR):
        parts = _resolve_fast_linear_parts(self.down_proj, gate)
        if parts is not None:
            return fused_silu_mul_linear(gate, up, *parts, offload=bool(getattr(self, _MLP_OFFLOAD_ATTR, False)))
    glu_mul = getattr(self, _GLU_MUL_ATTR)
    activated = glu_mul(gate, up) if glu_mul is not None else self.act_fn(gate) * up
    return _linear_forward(self.down_proj, activated)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    return _mlp_forward_impl(self, x)


def _attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
    fused_norm = kwargs.pop("_halo_fused_input_norm", None)
    if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
        if fused_norm is not None:
            hidden_states = fused_rms_norm(hidden_states, fused_norm[0], fused_norm[1], centered=True)
        return UPSTREAM_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_parts = _resolve_fast_linear_parts(self.q_proj, hidden_states)
    k_parts = _resolve_fast_linear_parts(self.k_proj, hidden_states)
    v_parts = _resolve_fast_linear_parts(self.v_proj, hidden_states)
    g_parts = _resolve_fast_linear_parts(self.gate_proj, hidden_states)
    if (
        q_parts is not None
        and k_parts is not None
        and v_parts is not None
        and g_parts is not None
        and q_parts[1] is None
        and k_parts[1] is None
        and v_parts[1] is None
        and g_parts[1] is None
        and q_parts[2] is not None
        and k_parts[2] is not None
        and v_parts[2] is not None
        and g_parts[2] is None
        and q_parts[5] == k_parts[5] == v_parts[5]
    ):
        autocast_on = torch.is_autocast_enabled("cuda")
        compute_dtype = torch.get_autocast_dtype("cuda") if autocast_on else hidden_states.dtype
        x_in = hidden_states if hidden_states.dtype == compute_dtype else hidden_states.to(compute_dtype)
        norm_w, norm_eps = fused_norm if fused_norm is not None else (None, 0.0)
        q_proj_out, k_proj_out, v_proj_out, gate = fused_qkvg_lora_linear(
            x_in,
            q_parts[0],
            q_parts[2],
            q_parts[3],
            q_parts[4],
            k_parts[0],
            k_parts[2],
            k_parts[3],
            k_parts[4],
            v_parts[0],
            v_parts[2],
            v_parts[3],
            v_parts[4],
            g_parts[0],
            q_parts[5],
            norm_w,
            norm_eps,
        )
        q_raw = q_proj_out.view(hidden_shape)
        k_raw = k_proj_out.view(hidden_shape)
        value_states = v_proj_out.view(hidden_shape).transpose(1, 2)
    else:
        if fused_norm is not None:
            hidden_states = fused_rms_norm(hidden_states, fused_norm[0], fused_norm[1], centered=True)
        q_raw = _linear_forward(self.q_proj, hidden_states).view(hidden_shape)
        k_raw = _linear_forward(self.k_proj, hidden_states).view(hidden_shape)
        value_states = _linear_forward(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)
        gate = None

    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    query_states = fused_qk_norm_rope(q_raw, cos, sin, scale=self.qk_scale_factor, eps=self.qk_norm.eps)
    key_states = fused_qk_norm_rope(k_raw, cos, sin, scale=1.0, eps=self.qk_norm.eps)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    if gate is None:
        gate = _linear_forward(self.gate_proj, hidden_states)
    o_parts = _resolve_fast_linear_parts(self.o_proj, gate)
    if o_parts is not None:
        attn_output = fused_attn_gate_linear(attn_output, gate, *o_parts)
    else:
        attn_output = fused_attn_gate_mul(attn_output, gate)
        attn_output = _linear_forward(self.o_proj, attn_output)
    return attn_output, attn_weights


def _can_fuse_centered_residual(norm: nn.Module, x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype != torch.float64
        and isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and _is_plain_tensor(norm.weight)
    )


def _run_attn_block(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    kwargs: dict,
    slim_norm: bool = False,
) -> torch.Tensor:
    residual = hidden_states
    if slim_norm and _can_fuse_centered_residual(self.input_layernorm, hidden_states):
        attn_out, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            _halo_fused_input_norm=(self.input_layernorm.weight, self.input_layernorm.eps),
            **kwargs,
        )
    else:
        normed = self.input_layernorm(hidden_states)
        attn_out, _ = self.self_attn(
            hidden_states=normed,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
    if _can_fuse_centered_residual(self.post_attention_layernorm, attn_out):
        return fused_rms_norm(
            attn_out,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
            centered=True,
            residual=residual,
        )
    return residual + self.post_attention_layernorm(attn_out)


def _run_mlp_block(self, hidden_states: torch.Tensor, slim_norm: bool = False) -> torch.Tensor:
    residual = hidden_states
    if slim_norm and _can_fuse_centered_residual(self.pre_feedforward_layernorm, hidden_states):
        mlp_out = _mlp_forward_impl(
            self.mlp,
            hidden_states,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm.eps,
        )
    else:
        mlp_out = self.mlp(self.pre_feedforward_layernorm(hidden_states))
    if _can_fuse_centered_residual(self.post_feedforward_layernorm, mlp_out):
        return fused_rms_norm(
            mlp_out,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
            centered=True,
            residual=residual,
        )
    return residual + self.post_feedforward_layernorm(mlp_out)


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
    if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
        return UPSTREAM_LAYER_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    sub_ckpt = getattr(self, _SUB_CKPT_ATTR, None)
    slim = bool(getattr(self, _SLIM_NORM_ATTR, False))
    if sub_ckpt == "attn":
        hidden_states = self._gradient_checkpointing_func(
            functools.partial(
                _run_attn_block,
                self,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                kwargs=kwargs,
                slim_norm=False,
            ),
            hidden_states,
        )
        return _run_mlp_block(self, hidden_states, slim_norm=slim)
    if sub_ckpt == "mlp":
        hidden_states = _run_attn_block(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache, kwargs, slim_norm=slim
        )
        return self._gradient_checkpointing_func(
            functools.partial(_run_mlp_block, self, slim_norm=False), hidden_states
        )

    if slim:
        hidden_states = _run_attn_block(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache, kwargs, slim_norm=True
        )
        return _run_mlp_block(self, hidden_states, slim_norm=True)

    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    if _can_fuse_centered_residual(self.post_attention_layernorm, hidden_states) and _can_fuse_centered_residual(
        self.pre_feedforward_layernorm, hidden_states
    ):
        residual, hidden_states = fused_post_residual_pre_norm(
            hidden_states,
            residual,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.eps,
        )
    else:
        if _can_fuse_centered_residual(self.post_attention_layernorm, hidden_states):
            hidden_states = fused_rms_norm(
                hidden_states,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.eps,
                centered=True,
                residual=residual,
            )
        else:
            hidden_states = residual + self.post_attention_layernorm(hidden_states)
        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)

    hidden_states = self.mlp(hidden_states)
    if _can_fuse_centered_residual(self.post_feedforward_layernorm, hidden_states):
        hidden_states = fused_rms_norm(
            hidden_states,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
            centered=True,
            residual=residual,
        )
    else:
        hidden_states = residual + self.post_feedforward_layernorm(hidden_states)
    return hidden_states


def _can_use_fused_head(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    kwargs: dict,
) -> bool:
    if not model.training or (labels is None and shift_labels is None):
        return False
    if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
        return False
    if isinstance(logits_to_keep, torch.Tensor) or logits_to_keep != 0:
        return False
    if kwargs.get("return_logits", False):
        return False
    head = model.lm_head
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward or head.bias is not None:
        return False
    if not _is_plain_tensor(head.weight):
        return False
    text = model.config.text_config
    if tuple(head.weight.shape) != (text.vocab_size, text.hidden_size):
        return False
    target = shift_labels if shift_labels is not None else labels
    return target is not None and tuple(target.shape) == tuple(hidden_states.shape[:2])


def _causal_lm_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs=None,
    **kwargs,
):
    shift_labels = kwargs.get("shift_labels")
    if not self.training or (labels is None and shift_labels is None) or kwargs.get("return_logits", False) or kwargs.get("return_dict") is False:
        return UPSTREAM_CAUSAL_LM_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    shift_labels = kwargs.pop("shift_labels", None)
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )
    hidden_states = outputs.last_hidden_state
    if _can_use_fused_head(self, hidden_states, labels, shift_labels, logits_to_keep, kwargs):
        text = self.config.text_config
        loss, token_accuracy = fused_muse_head_ce(
            hidden_states,
            self.lm_head.weight,
            labels,
            logit_scale=text.output_multiplier,
            softcap=text.final_logit_softcapping,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
        )
        result = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        # Read by DistributedSFTTrainer._record_loss_metrics so accuracy logs without materializing logits.
        result.token_accuracy = token_accuracy
        return result

    hidden_states = modeling_muse_glimmer.slice_logits_to_keep(hidden_states, logits_to_keep)
    logits = self.lm_head(hidden_states)
    text = self.config.text_config
    logits = logits * text.output_multiplier
    logits = logits / text.final_logit_softcapping
    logits = torch.tanh(logits)
    logits = logits * text.final_logit_softcapping

    loss_kwargs = dict(kwargs)
    if num_items_in_batch is not None:
        loss_kwargs["num_items_in_batch"] = num_items_in_batch
    if shift_labels is not None:
        loss_kwargs["shift_labels"] = shift_labels
    loss = self.loss_function(logits, labels, text.vocab_size, **loss_kwargs)
    return modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )


def _warm_muse_glimmer_model(model: nn.Module) -> None:
    config = getattr(model, "config", None)
    if config is None or not model_type_matches(config, "muse_glimmer"):
        return
    try:
        param = next(model.parameters())
    except StopIteration:
        return
    if param.device.type != "cuda" or param.dtype == torch.float64:
        return
    text = text_config(config)
    warm_muse_glimmer_kernels(param.device, param.dtype, text.hidden_size, text.head_dim)
    glu_mul = resolve_fused_glu_mul(modeling_muse_glimmer.ACT2FN[text.hidden_activation])
    if glu_mul is not None:
        gate = torch.randn((4, text.intermediate_size), device=param.device, dtype=param.dtype, requires_grad=True)
        up = torch.randn((4, text.intermediate_size), device=param.device, dtype=param.dtype, requires_grad=True)
        glu_mul(gate, up).sum().backward()
    # Warm liger_fused_linear_cross_entropy for both 16-aligned and unaligned supervised-token counts so Triton
    # never stalls a mid-training step when n_valid first hits a multiple of 16.
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        base = getattr(getattr(model, "base_model", None), "model", None)
        lm_head = getattr(base, "lm_head", None)
    head_w = getattr(lm_head, "weight", None)
    if isinstance(head_w, torch.Tensor) and head_w.is_cuda and _is_plain_tensor(head_w):
        w_warm = head_w.detach()
        for n_tok in (16, 15):
            h_warm = torch.randn((1, n_tok + 1, text.hidden_size), device=param.device, dtype=param.dtype, requires_grad=True)
            lbl_warm = torch.ones((1, n_tok + 1), device=param.device, dtype=torch.long)
            loss_warm, _ = fused_muse_head_ce(
                h_warm,
                w_warm,
                lbl_warm,
                logit_scale=text.output_multiplier,
                softcap=text.final_logit_softcapping,
            )
            loss_warm.backward()


def _install_method(owner: type, stock, replacement, expected_params: tuple[str, ...]) -> None:
    if getattr(owner.forward, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, expected_params, "apply_muse_glimmer_patches")

    @functools.wraps(stock)
    def wrapped(*args, **kwargs):
        return replacement(*args, **kwargs)

    setattr(wrapped, _PATCHED_ATTR, True)
    patch_layer_forward(owner, wrapped)


def _available_host_ram_bytes() -> int:
    """Available host RAM from Linux ``/proc/meminfo``, bounded by cgroup v2 memory limit when present."""
    avail = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        return 0
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="utf-8") as f:
            raw = f.read().strip()
        if raw != "max":
            limit = int(raw)
            with open("/sys/fs/cgroup/memory.current", encoding="utf-8") as f:
                used = int(f.read().strip())
            avail = min(avail, max(0, limit - used))
    except (OSError, ValueError):
        pass
    return avail


def _spread_indices(indices: list[int], count: int) -> set[int]:
    """Select ``count`` indices evenly across ``indices`` so async PCIe DMA spreads uniformly over the layer stack."""
    if count <= 0:
        return set()
    if count >= len(indices):
        return set(indices)
    step = len(indices) / count
    return {indices[min(len(indices) - 1, int((k + 0.5) * step))] for k in range(count)}


def _select_checkpoint_plan(
    model: nn.Module, args: tuple, kwargs: dict
) -> tuple[list[tuple[nn.Module, str | None, bool]], bool]:
    """Submodule-level knapsack plan returning ``(plan, can_graph)`` where ``plan`` holds ``(layer, sub_ckpt,
    offload_mlp)`` entries for layers moving off full checkpointing. ``sub_ckpt`` is ``None`` (both live), ``"attn"``
    (attention checkpointed, MLP live), or ``"mlp"`` (attention live, MLP checkpointed)."""
    if not muse_glimmer_selective_gc_enabled():
        return [], False
    if not getattr(model, "gradient_checkpointing", False) or not model.training or not torch.is_grad_enabled():
        return [], False
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        return [], False
    layers = list(model.layers[: model.config.num_hidden_layers])
    if not layers or not all(getattr(layer, "gradient_checkpointing", False) for layer in layers):
        return [], False

    sample = kwargs.get("inputs_embeds")
    if sample is None:
        sample = kwargs.get("input_ids")
    if sample is None and args:
        sample = args[0]
    if not isinstance(sample, torch.Tensor) or not sample.is_cuda or sample.ndim < 2:
        return [], False
    batch_tokens = int(sample.shape[0] * sample.shape[1])
    max_len_q = kwargs.get("max_length_q")
    seq_len = int(max_len_q) if max_len_q is not None else int(sample.shape[1])
    if batch_tokens <= 0 or seq_len <= 0:
        return [], False

    device = sample.device
    total_mem = torch.cuda.get_device_properties(device).total_memory
    current_alloc = torch.cuda.memory_allocated(device)
    stats = getattr(model, _MEM_STATS_ATTR, None)
    if stats is None:
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        stats = (current_alloc, trainable_params)
        setattr(model, _MEM_STATS_ATTR, stats)
    base_alloc, trainable_params = stats
    # Before the first optimizer step allocates AdamW's two fp32 state tensors (8 B/param) + grads (4 B/param).
    opt_reserved = max(0, 12 * trainable_params - max(0, current_alloc - base_alloc))

    cfg = model.config
    h_dim = cfg.hidden_size
    inter_dim = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim

    ckpt_in_bytes = batch_tokens * h_dim * 2
    # Non-slim fast path (1k-8k): keeps fused post_residual_pre_norm (zero norm recompute) + inverted-RoPE QK-norm.
    attn_bytes_fast = int(batch_tokens * (3 * h_dim + 3 * q_dim + 2 * kv_dim) * 2 * _SELECTIVE_GC_LAYER_MARGIN)
    mlp_bytes_fast = int(batch_tokens * (3 * h_dim + 2 * inter_dim) * 2 * _SELECTIVE_GC_LAYER_MARGIN)
    # Slim-norm path (16k-32k / max batch): drops normed_attn and normed_mlp after forward (-2*h per layer).
    attn_bytes = int(batch_tokens * (2 * h_dim + 3 * q_dim + 2 * kv_dim) * 2 * _SELECTIVE_GC_LAYER_MARGIN)
    mlp_bytes = int(batch_tokens * (2 * h_dim + 2 * inter_dim) * 2 * _SELECTIVE_GC_LAYER_MARGIN)
    mlp_offload_gpu_bytes = int(batch_tokens * (2 * h_dim) * 2 * _SELECTIVE_GC_LAYER_MARGIN)
    host_pair_bytes = batch_tokens * 2 * inter_dim * 2
    if attn_bytes <= 0 or mlp_bytes <= 0:
        return [], False

    # Head CE chunk (~3.5 GiB) + single-layer backward temporary buffers (~2.5x [N, inter] bf16).
    workspace = max(_SELECTIVE_GC_MIN_WORKSPACE_BYTES, int(3.5 * 1024**3 + 2.5 * batch_tokens * inter_dim * 2))
    budget = (
        int(_SELECTIVE_GC_VRAM_FRACTION * total_mem)
        - current_alloc
        - opt_reserved
        - workspace
        - len(layers) * ckpt_in_bytes
    )
    if budget <= 0:
        return [], False

    # Fast path: every whole layer fits in GPU HBM without offloading (eligible for full-stack CUDA graph).
    all_whole_fast_bytes = len(layers) * (attn_bytes_fast + mlp_bytes_fast - ckpt_in_bytes)
    if all_whole_fast_bytes <= budget:
        can_graph = batch_tokens <= _GRAPH_MAX_BATCH_TOKENS and (
            current_alloc + opt_reserved + workspace + len(layers) * ckpt_in_bytes + all_whole_fast_bytes
            <= int(0.85 * total_mem)
        )
        return [(layer, None, False) for layer in layers], can_graph

    # Slim-norm full HBM path: every whole layer fits once normed_attn / normed_mlp are dropped.
    all_whole_slim_bytes = len(layers) * (attn_bytes + mlp_bytes - ckpt_in_bytes)
    if all_whole_slim_bytes <= budget:
        return [(layer, None, False) for layer in layers], False

    # VRAM-constrained path: rank HBM submodules by cost per byte, then trade HBM MLPs for async PCIe offloaded MLPs.
    layer_types = getattr(cfg, "layer_types", None) or ()
    sliding_window = int(getattr(cfg, "sliding_window", seq_len) or seq_len)
    mlp_flops = 6.0 * h_dim * inter_dim
    attn_proj_flops = 2.0 * h_dim * (3.0 * q_dim + 2.0 * kv_dim)
    candidates: list[tuple[float, int, int, str]] = []
    for idx in range(len(layers)):
        is_full = idx < len(layer_types) and layer_types[idx] == "full_attention"
        eff_seq = seq_len if is_full else min(seq_len, sliding_window)
        attn_cost = attn_proj_flops + 5.0 * cfg.num_attention_heads * cfg.head_dim * eff_seq
        candidates.append((mlp_flops / mlp_bytes, mlp_bytes, idx, "mlp"))
        candidates.append((attn_cost / attn_bytes, attn_bytes, idx, "attn"))

    candidates.sort(key=lambda item: (-item[0], item[2]))
    live_attn: set[int] = set()
    live_mlp: set[int] = set()
    used = 0
    for _, cost_bytes, idx, kind in candidates:
        already_half_live = (idx in live_mlp) if kind == "attn" else (idx in live_attn)
        delta = max(0, cost_bytes - ckpt_in_bytes) if already_half_live else cost_bytes
        if used + delta <= budget:
            used += delta
            if kind == "attn":
                live_attn.add(idx)
            else:
                live_mlp.add(idx)

    offload_mlp: set[int] = set()
    full_attn_cost = attn_proj_flops + 5.0 * cfg.num_attention_heads * cfg.head_dim * seq_len
    keep_full_first = (full_attn_cost / attn_bytes) >= (mlp_flops / mlp_bytes)
    # Offload MLP (gate, up) pairs when MLP is the primary bottleneck (seq <= 8k max-batch); at long sequences
    # (16k/32k) full-attention FA4 kernels dominate VRAM and PCIe contention outweighs the smaller MLP gain.
    if muse_glimmer_offload_enabled() and not keep_full_first and len(live_mlp) < len(layers) and len(layers) > 2:
        host_avail = _available_host_ram_bytes()
        host_cap = min(int(_OFFLOAD_HOST_RAM_FRACTION * host_avail), _OFFLOAD_HOST_RAM_CAP_BYTES)
        max_offload = min(len(layers) - 2, host_cap // host_pair_bytes, _OFFLOAD_MAX_LAYERS) if host_pair_bytes > 0 else 0
        # Reserve 2 in-flight GPU pair buffers + allocator margin so record_stream never triggers alloc retries.
        inflight_gpu_bytes = 2 * host_pair_bytes
        offload_vram_budget = (
            int(_OFFLOAD_VRAM_FRACTION * total_mem)
            - current_alloc
            - opt_reserved
            - workspace
            - len(layers) * ckpt_in_bytes
        )
        if max_offload >= 2 and offload_vram_budget > inflight_gpu_bytes + mlp_offload_gpu_bytes:
            offload_budget = offload_vram_budget - inflight_gpu_bytes
            # Re-solve cleanly with offload slots: maximize live MLPs (HBM + Offload), then fill leftover with Attns.
            best_score = len(live_mlp) * mlp_flops + sum(
                attn_proj_flops
                + 5.0
                * cfg.num_attention_heads
                * cfg.head_dim
                * (seq_len if (i < len(layer_types) and layer_types[i] == "full_attention") else min(seq_len, sliding_window))
                for i in live_attn
            )
            attn_ranked = sorted(
                (
                    (
                        attn_proj_flops
                        + 5.0
                        * cfg.num_attention_heads
                        * cfg.head_dim
                        * (
                            seq_len
                            if (i < len(layer_types) and layer_types[i] == "full_attention")
                            else min(seq_len, sliding_window)
                        ),
                        i,
                    )
                    for i in range(len(layers))
                ),
                key=lambda item: (-item[0], item[1]),
            )
            cand_live_attn: set[int] = set()
            rem = offload_budget
            # Fill as many MLPs as possible using HBM first, then upgrading count with offload slots (3.1x less GPU RAM).
            # Each offloaded MLP costs mlp_offload_gpu_bytes (or -ckpt_in when its attn is also live); each HBM MLP
            # costs mlp_bytes. Maximize total live MLPs <= len(layers), with at most max_offload offloaded.
            n_layers = len(layers)
            best_pair = (0, 0)  # (n_total_mlp, n_hbm_mlp)
            for n_off in range(1, max_offload + 1):
                gpu_for_off = n_off * mlp_offload_gpu_bytes
                if gpu_for_off > rem:
                    break
                n_hbm = min(n_layers - n_off, (rem - gpu_for_off) // mlp_bytes)
                n_tot = n_off + n_hbm
                if (n_tot, n_hbm) > best_pair:
                    best_pair = (n_tot, n_hbm)
            n_tot_mlp, n_hbm_mlp = best_pair
            n_off_mlp = n_tot_mlp - n_hbm_mlp
            cand_score = n_tot_mlp * mlp_flops + sum(
                attn_proj_flops
                + 5.0
                * cfg.num_attention_heads
                * cfg.head_dim
                * (seq_len if (i < len(layer_types) and layer_types[i] == "full_attention") else min(seq_len, sliding_window))
                for i in cand_live_attn
            )
            if cand_score > best_score and n_off_mlp > 0:
                live_attn = cand_live_attn
                # Put HBM MLPs at the highest layers (especially last 2) so backward starts with zero H2D stall,
                # and spread offloaded MLPs evenly over the earlier layers so PCIe DMA overlaps evenly.
                early_pool = list(range(n_layers - 2))
                offload_mlp = _spread_indices(early_pool, n_off_mlp)
                hbm_candidates = [i for i in range(n_layers - 1, -1, -1) if i not in offload_mlp]
                hbm_mlp = set(hbm_candidates[:n_hbm_mlp])
                live_mlp = offload_mlp | hbm_mlp
                # Use any leftover GPU budget for extra top-ranked attentions (overlap-safe).
                used_gpu = (
                    len(live_attn) * attn_bytes
                    + len(hbm_mlp) * mlp_bytes
                    + len(offload_mlp) * mlp_offload_gpu_bytes
                    - len(live_attn & live_mlp) * ckpt_in_bytes
                )
                for _, i in attn_ranked:
                    if i in live_attn:
                        continue
                    delta = max(0, attn_bytes - ckpt_in_bytes) if i in live_mlp else attn_bytes
                    if used_gpu + delta <= offload_budget:
                        live_attn.add(i)
                        used_gpu += delta

    plan: list[tuple[nn.Module, str | None, bool]] = []
    for idx, layer in enumerate(layers):
        a_live = idx in live_attn
        m_live = idx in live_mlp
        m_off = idx in offload_mlp
        if a_live and m_live:
            plan.append((layer, None, m_off))
        elif m_live:
            plan.append((layer, "attn", m_off))
        elif a_live:
            plan.append((layer, "mlp", False))
    return plan, False


class _GraphedDecoderStack(nn.Module):
    """Lightweight wrapper around Muse Glimmer's decoder layers + final norm for ``make_graphed_callables``."""

    def __init__(self, layers: nn.ModuleList, norm: nn.Module, rope_thetas: tuple[float, ...]) -> None:
        super().__init__()
        self.layers = layers
        self.norm = norm
        self.rope_thetas = rope_thetas

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        reset_graph_salt()
        pos_emb = (cos, sin)
        for i, layer in enumerate(self.layers):
            pe = pos_emb if self.rope_thetas[i] else None
            hidden_states = layer(hidden_states, position_embeddings=pe, attention_mask=None)
        return self.norm(hidden_states)


def _try_graphed_text_forward(
    model: nn.Module, args: tuple, kwargs: dict, layers: list[nn.Module]
):
    """Run Muse Glimmer's 52-layer decoder through a lazily captured CUDA graph when inputs are fixed-shape causal
    CUDA tensors with all layers live in HBM. Returns ``None`` to fall back to eager."""
    if not muse_glimmer_cuda_graph_enabled():
        return None
    state = getattr(model, _GRAPH_STATE_ATTR, None)
    if state is None:
        state = {"seen": None, "key": None, "callable": None, "seed_buf": None, "disabled": False}
        setattr(model, _GRAPH_STATE_ATTR, state)
    if state["disabled"]:
        return None

    # Parse positional/keyword arguments matching MuseGlimmerTextModel.forward.
    input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
    attention_mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
    position_ids = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
    cache = kwargs.get("cache", kwargs.get("past_key_values", args[3] if len(args) > 3 else None))
    inputs_embeds = kwargs.get("inputs_embeds", args[4] if len(args) > 4 else None)
    use_cache = kwargs.get("use_cache", args[5] if len(args) > 5 else None)
    extra_keys = set(kwargs.keys()) - {
        "input_ids",
        "attention_mask",
        "position_ids",
        "cache",
        "inputs_embeds",
        "use_cache",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
        *_GRAPH_SAFE_KWARGS,
    }
    if (
        cache is not None
        or use_cache
        or position_ids is not None
        or extra_keys
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_attentions")
    ):
        return None
    if (input_ids is None) ^ (inputs_embeds is not None):
        return None

    if inputs_embeds is None:
        inputs_embeds = model.embed_tokens(input_ids)
    if not inputs_embeds.is_cuda or inputs_embeds.dtype == torch.float64 or not inputs_embeds.requires_grad:
        return None

    # Allow single-document full-length varlen metadata (cu_seq_lens=[0, T], max_length=T): identical to dense causal.
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    if cu_q is not None or cu_k is not None or max_q is not None or max_k is not None:
        seq_t = inputs_embeds.shape[1]
        if (
            inputs_embeds.shape[0] != 1
            or cu_q is None
            or cu_k is None
            or cu_q.numel() != 2
            or cu_k.numel() != 2
            or max_q != seq_t
            or max_k != seq_t
        ):
            return None

    position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

    if isinstance(attention_mask, dict):
        causal_mask_mapping = attention_mask
    else:
        mask_kwargs = {
            "config": model.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": modeling_muse_glimmer.create_causal_mask(**mask_kwargs),
            "sliding_attention": modeling_muse_glimmer.create_sliding_window_causal_mask(**mask_kwargs),
        }
    if causal_mask_mapping.get("full_attention") is not None or causal_mask_mapping.get("sliding_attention") is not None:
        return None

    cos, sin = model.rotary_emb(inputs_embeds, position_ids)
    key = (tuple(inputs_embeds.shape), inputs_embeds.dtype, tuple(cos.shape), cos.dtype)
    if state["key"] != key:
        # Step 1 for this shape always runs eagerly so kernels, optimizer states, and step1_loss stay untouched.
        if state["seen"] != key:
            state["seen"] = key
            return None
        # Step 2 for the same shape: capture the full decoder stack into a CUDA graph once.
        state["callable"] = None
        state["key"] = None
        seed_buf = torch.tensor(
            [int(torch.randint(0, 0x7FFFFFFF, (), dtype=torch.int64).item())],
            dtype=torch.int32,
            device=inputs_embeds.device,
        )
        rope_thetas = tuple(model.config.layer_rope_theta[: len(layers)])
        stack = _GraphedDecoderStack(nn.ModuleList(layers), model.norm, rope_thetas)
        sample_h = inputs_embeds.detach().clone().requires_grad_(True)
        sample_cos = cos.detach().clone()
        sample_sin = sin.detach().clone()
        for layer in layers:
            layer.gradient_checkpointing = False
            setattr(layer, _SUB_CKPT_ATTR, None)
            setattr(layer.mlp, _MLP_OFFLOAD_ATTR, False)
        try:
            torch.cuda.synchronize(inputs_embeds.device)
            with graph_seed_context(seed_buf):
                graphed = torch.cuda.make_graphed_callables(stack, (sample_h, sample_cos, sample_sin))
            state["callable"] = graphed
            state["seed_buf"] = seed_buf
            state["key"] = key
        except RuntimeError as exc:
            logger.warning("Disabling Muse Glimmer CUDA graph capture after error: %s", exc)
            state["disabled"] = True
            return None
        finally:
            for layer in layers:
                layer.gradient_checkpointing = True
                setattr(layer, _SUB_CKPT_ATTR, None)
                setattr(layer.mlp, _MLP_OFFLOAD_ATTR, False)

    state["seed_buf"].add_(1)
    hidden_states = state["callable"](inputs_embeds, cos, sin)
    return modeling_muse_glimmer.BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=None)


def _release_stale_graph(model: nn.Module, args: tuple, kwargs: dict) -> None:
    """Drop a previously captured CUDA graph (and its private memory pool) when the input shape changes."""
    state = getattr(model, _GRAPH_STATE_ATTR, None)
    if not state or state.get("callable") is None:
        return
    sample = kwargs.get("inputs_embeds")
    if sample is None:
        sample = kwargs.get("input_ids")
    if sample is None and args:
        sample = args[0]
    key = state.get("key")
    if not isinstance(sample, torch.Tensor) or sample.ndim < 2 or key is None or key[0][:2] != tuple(sample.shape[:2]):
        state["callable"] = None
        state["key"] = None
        torch.cuda.empty_cache()


def _text_model_forward(self, *args, **kwargs):
    _release_stale_graph(self, args, kwargs)
    plan, can_graph = _select_checkpoint_plan(self, args, kwargs)
    if not plan:
        return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)
    if can_graph:
        graphed_out = _try_graphed_text_forward(self, args, kwargs, [layer for layer, _, _ in plan])
        if graphed_out is not None:
            return graphed_out

    has_offload = any(off for _, _, off in plan)
    use_slim_norm = not can_graph
    session = OffloadSession(next(self.parameters()).device) if has_offload else None
    for layer, sub_ckpt, offload_mlp in plan:
        layer.gradient_checkpointing = False
        setattr(layer, _SUB_CKPT_ATTR, sub_ckpt)
        setattr(layer, _SLIM_NORM_ATTR, use_slim_norm)
        setattr(layer.mlp, _MLP_OFFLOAD_ATTR, offload_mlp)
    try:
        with offload_session_context(session):
            out = UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)
    finally:
        for layer, _, _ in plan:
            layer.gradient_checkpointing = True
            setattr(layer, _SUB_CKPT_ATTR, None)
            setattr(layer, _SLIM_NORM_ATTR, False)
            setattr(layer.mlp, _MLP_OFFLOAD_ATTR, False)
    if session is not None and session.slots:
        hidden = getattr(out, "last_hidden_state", None)
        if isinstance(hidden, torch.Tensor) and hidden.requires_grad:
            hidden.register_hook(lambda grad, s=session: (s.prefetch_initial(), grad)[1])
    return out


def apply_muse_glimmer_patches() -> None:
    """Install fused Muse Glimmer kernels on upstream classes and register load-time warm-ups. Idempotent."""
    if not muse_glimmer_kernels_enabled():
        return
    _install_method(
        modeling_muse_glimmer.MuseGlimmerRMSNorm,
        UPSTREAM_RMS_NORM_FORWARD,
        _rms_norm_forward,
        ("self", "hidden_states"),
    )
    _install_method(
        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm,
        UPSTREAM_CENTERED_NORM_FORWARD,
        _centered_rms_norm_forward,
        ("self", "x"),
    )
    _install_method(
        modeling_muse_glimmer.MuseGlimmerTextMLP,
        UPSTREAM_MLP_FORWARD,
        _mlp_forward,
        ("self", "x"),
    )
    _install_method(
        modeling_muse_glimmer.MuseGlimmerTextAttention,
        UPSTREAM_ATTN_FORWARD,
        _attn_forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
    )
    _install_method(
        modeling_muse_glimmer.MuseGlimmerTextDecoderLayer,
        UPSTREAM_LAYER_FORWARD,
        _decoder_layer_forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
    )
    if not getattr(modeling_muse_glimmer.MuseGlimmerTextModel.forward, _PATCHED_ATTR, False):

        @functools.wraps(UPSTREAM_TEXT_MODEL_FORWARD)
        def _wrapped_text_model_forward(self, *args, **kwargs):
            return _text_model_forward(self, *args, **kwargs)

        setattr(_wrapped_text_model_forward, _PATCHED_ATTR, True)
        patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextModel, _wrapped_text_model_forward)
    _install_method(
        modeling_muse_glimmer.MuseGlimmerForConditionalGeneration,
        UPSTREAM_CAUSAL_LM_FORWARD,
        _causal_lm_forward,
        (
            "self",
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "mm_encoder_outputs",
            "kwargs",
        ),
    )
    register_kernel_warmup(_warm_muse_glimmer_model)
    if is_global_main_process():
        logger.info("Patched Muse Glimmer onto fused Triton kernels and fused head CE")
