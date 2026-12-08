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
    fast_lora_linear,
    fused_attn_gate_linear,
    fused_attn_gate_mul,
    fused_muse_head_ce,
    fused_qk_norm_rope,
    fused_rms_norm,
    fused_silu_mul_linear,
    muse_glimmer_kernels_enabled,
    muse_glimmer_selective_gc_enabled,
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

# Memory safety bounds for dynamic selective gradient checkpointing on single-GPU CUDA runs.
_SELECTIVE_GC_VRAM_FRACTION = 0.88
_SELECTIVE_GC_LAYER_MARGIN = 1.12
_SELECTIVE_GC_MIN_WORKSPACE_BYTES = 8 * 1024**3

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


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.dtype == torch.float64:
        return UPSTREAM_MLP_FORWARD(self, x)
    if not hasattr(self, _IS_SILU_ATTR):
        act_fn = getattr(self, "act_fn", None)
        setattr(self, _IS_SILU_ATTR, is_silu_activation(act_fn))
        setattr(self, _GLU_MUL_ATTR, resolve_fused_glu_mul(act_fn))
    gate = _linear_forward(self.gate_proj, x)
    up = _linear_forward(self.up_proj, x)
    if getattr(self, _IS_SILU_ATTR):
        parts = _resolve_fast_linear_parts(self.down_proj, gate)
        if parts is not None:
            return fused_silu_mul_linear(gate, up, *parts)
    glu_mul = getattr(self, _GLU_MUL_ATTR)
    activated = glu_mul(gate, up) if glu_mul is not None else self.act_fn(gate) * up
    return _linear_forward(self.down_proj, activated)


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
    if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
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

    q_raw = _linear_forward(self.q_proj, hidden_states).view(hidden_shape)
    k_raw = _linear_forward(self.k_proj, hidden_states).view(hidden_shape)
    value_states = _linear_forward(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)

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


def _install_method(owner: type, stock, replacement, expected_params: tuple[str, ...]) -> None:
    if getattr(owner.forward, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, expected_params, "apply_muse_glimmer_patches")

    @functools.wraps(stock)
    def wrapped(*args, **kwargs):
        return replacement(*args, **kwargs)

    setattr(wrapped, _PATCHED_ATTR, True)
    patch_layer_forward(owner, wrapped)


def _select_uncheckpointed_layers(model: nn.Module, args: tuple, kwargs: dict) -> list[nn.Module]:
    """Layers safe to run uncheckpointed on a single-GPU CUDA training step, prioritizing full-attention layers first."""
    if not muse_glimmer_selective_gc_enabled():
        return []
    if not getattr(model, "gradient_checkpointing", False) or not model.training or not torch.is_grad_enabled():
        return []
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        return []
    layers = list(model.layers[: model.config.num_hidden_layers])
    if not layers or not all(getattr(layer, "gradient_checkpointing", False) for layer in layers):
        return []

    sample = kwargs.get("inputs_embeds")
    if sample is None:
        sample = kwargs.get("input_ids")
    if sample is None and args:
        sample = args[0]
    if not isinstance(sample, torch.Tensor) or not sample.is_cuda or sample.ndim < 2:
        return []
    batch_tokens = int(sample.shape[0] * sample.shape[1])
    if batch_tokens <= 0:
        return []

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
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    elems_per_tok = 6 * cfg.hidden_size + 4 * q_dim + 4 * kv_dim + 2 * cfg.intermediate_size
    per_layer_bytes = int(batch_tokens * elems_per_tok * 2 * _SELECTIVE_GC_LAYER_MARGIN)
    per_ckpt_in_bytes = batch_tokens * cfg.hidden_size * 2
    delta_bytes = per_layer_bytes - per_ckpt_in_bytes
    if delta_bytes <= 0:
        return []
    workspace = max(_SELECTIVE_GC_MIN_WORKSPACE_BYTES, 2 * per_layer_bytes)
    usable = (
        int(_SELECTIVE_GC_VRAM_FRACTION * total_mem)
        - current_alloc
        - opt_reserved
        - workspace
        - len(layers) * per_ckpt_in_bytes
    )
    n_uncheckpointed = max(0, min(len(layers), usable // delta_bytes))
    if n_uncheckpointed == 0:
        return []

    layer_types = getattr(cfg, "layer_types", None) or ()
    full_indices = [i for i in range(len(layers)) if i < len(layer_types) and layer_types[i] == "full_attention"]
    other_indices = [i for i in range(len(layers)) if i not in full_indices]
    chosen = (full_indices + other_indices)[:n_uncheckpointed]
    return [layers[i] for i in chosen]


def _text_model_forward(self, *args, **kwargs):
    uncheckpointed = _select_uncheckpointed_layers(self, args, kwargs)
    if not uncheckpointed:
        return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)
    for layer in uncheckpointed:
        layer.gradient_checkpointing = False
    try:
        return UPSTREAM_TEXT_MODEL_FORWARD(self, *args, **kwargs)
    finally:
        for layer in uncheckpointed:
            layer.gradient_checkpointing = True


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
