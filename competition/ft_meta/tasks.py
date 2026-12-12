"""Procedural PyTorch -> Fused Triton GPU kernel benchmark (GlimmerKernelBench).

Generates deterministic, contamination-free PyTorch reference modules across 18 GPU kernel archetypes:
- 12 training archetypes (procedurally parameterized into 1,200+ distinct training problems)
- 30 held-out in-distribution (eval_id) tasks with unseen op compositions and shapes
- 30 held-out out-of-distribution (eval_ood) tasks from 6 completely unseen kernel archetypes

Every task ships with runnable reference PyTorch code, 3 correctness test shapes (including a
non-power-of-2 tail shape), and a realistic LLM-scale benchmark shape for latency comparison.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class KernelTask:
    task_id: str
    split: str  # "train" | "eval_id" | "eval_ood"
    archetype: str
    difficulty: str  # "medium" | "hard"
    dtype: str  # "bfloat16" | "float32"
    prompt: str
    ref_code: str
    rtol: float
    atol: float
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KernelTask:
        return cls(**data)


SYSTEM_PROMPT = """You are an expert NVIDIA GPU kernel engineer specializing in OpenAI Triton.
Given a PyTorch reference function `ref_fn`, write a functionally equivalent, high-performance fused Triton implementation named `triton_fn` with the exact same signature, input/output dtypes, shapes, and numerical semantics.

Strict requirements:
1. Define at least one `@triton.jit` kernel using `tl.load` / `tl.store` and call it from `triton_fn`.
2. Do NOT call the reference PyTorch ops to bypass writing the Triton kernel.
3. Handle arbitrary tensor shapes safely, including non-power-of-2 row/column dimensions, with proper boundary masks.
4. Perform reductions, norms, activations, and exponentials in `tl.float32` before casting back to the input/output dtype.
5. Minimize HBM traffic by fusing all elementwise and reduction steps into as few passes as possible.
6. Output your complete, self-contained Python code (including `import torch`, `import triton`, `import triton.language as tl`) inside a single ```python ... ``` code block."""


def _make_prompt(title: str, ref_fn_src: str, dtype: str, notes: str) -> str:
    return (
        f"Implement a fused Triton GPU kernel `triton_fn` that matches the PyTorch reference `ref_fn` below "
        f"({title}).\n\n"
        f"Target dtype: `torch.{dtype}` on CUDA.\n"
        f"Constraints: {notes}\n\n"
        f"```python\n{ref_fn_src.strip()}\n```\n\n"
        f"Return a single ```python ... ``` block containing `import torch`, `import triton`, "
        f"`import triton.language as tl`, your `@triton.jit` kernel(s), and `def triton_fn(...)` "
        f"with the exact same signature and return value as `ref_fn`."
    )


def _act_expr(act: str, var: str) -> str:
    if act == "none":
        return var
    if act == "silu":
        return f"F.silu({var})"
    if act == "gelu":
        return f"F.gelu({var})"
    if act == "gelu_tanh":
        return f"F.gelu({var}, approximate='tanh')"
    if act == "relu":
        return f"F.relu({var})"
    if act == "sigmoid":
        return f"torch.sigmoid({var})"
    if act == "tanh":
        return f"torch.tanh({var})"
    if act == "mish":
        return f"F.mish({var})"
    if act == "relu2":
        return f"F.relu({var}).pow(2)"
    raise ValueError(f"Unknown act: {act}")


def _tol(dtype: str, loose: bool = False) -> tuple[float, float]:
    if dtype == "bfloat16":
        return (2e-2, 2e-2) if loose else (1.5e-2, 1.5e-2)
    return (2e-3, 2e-3) if loose else (1e-3, 1e-3)


def _build_task(
    *,
    task_id: str,
    split: str,
    archetype: str,
    difficulty: str,
    dtype: str,
    title: str,
    ref_fn_src: str,
    make_inputs_src: str,
    test_shapes: list[tuple[int, ...]],
    bench_shape: tuple[int, ...],
    notes: str,
    loose_tol: bool = False,
) -> KernelTask:
    ref_code = (
        "import math\n"
        "import torch\n"
        "import torch.nn.functional as F\n\n"
        f"DTYPE = torch.{dtype}\n"
        f"TEST_SHAPES = {test_shapes!r}\n"
        f"BENCH_SHAPE = {bench_shape!r}\n\n"
        f"{ref_fn_src.strip()}\n\n"
        f"{make_inputs_src.strip()}\n"
    )
    prompt = _make_prompt(title, ref_fn_src, dtype, notes)
    fp = hashlib.sha256(f"{archetype}|{ref_fn_src.strip()}|{dtype}".encode()).hexdigest()[:16]
    rtol, atol = _tol(dtype, loose=loose_tol)
    return KernelTask(
        task_id=task_id,
        split=split,
        archetype=archetype,
        difficulty=difficulty,
        dtype=dtype,
        prompt=prompt,
        ref_code=ref_code,
        rtol=rtol,
        atol=atol,
        fingerprint=fp,
    )


# ---------------------------------------------------------------------------
# 12 Training Archetypes (also sampled with disjoint params for eval_id)
# ---------------------------------------------------------------------------


def _gen_rmsnorm_residual_act(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    acts = ["gelu_tanh", "mish", "relu2"] if eval_mode else ["none", "silu", "gelu", "relu", "tanh"]
    act = rng.choice(acts)
    has_bias = rng.choice([True, False])
    pre_add = rng.choice([True, False])
    eps = rng.choice([1e-5, 1e-6, 1e-8])
    scale = round(rng.uniform(0.5, 2.0), 2) if rng.random() < 0.5 else 1.0

    sig = "x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor" + (", bias: torch.Tensor" if has_bias else "")
    body = [f"def ref_fn({sig}) -> torch.Tensor:"]
    if pre_add:
        body.append("    h = x.float() + residual.float()")
        body.append(f"    rstd = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + {eps})")
        body.append(f"    y = h * rstd * (weight.float() * {scale})")
    else:
        body.append("    xf = x.float()")
        body.append(f"    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + {eps})")
        body.append(f"    y = xf * rstd * (weight.float() * {scale}) + residual.float()")
    if has_bias:
        body.append("    y = y + bias.float()")
    if act != "none":
        body.append(f"    y = {_act_expr(act, 'y')}")
    body.append("    return y.to(x.dtype)")
    ref_fn_src = "\n".join(body)

    bias_gen = "    bias = torch.randn((D,), device=device, dtype=DTYPE) * 0.1\n" if has_bias else ""
    ret = "(x, residual, weight, bias)" if has_bias else "(x, residual, weight)"
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, D = shape\n"
        "    x = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    residual = torch.randn((M, D), generator=g, device=device, dtype=DTYPE) * 0.5\n"
        "    weight = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
        f"{bias_gen}"
        f"    return {ret}\n"
    )
    tail_d = rng.choice([768, 1536, 3072, 5120] if eval_mode else [384, 640, 1152, 2304, 3584])
    test_shapes = [(64, 256), (512, 1024), (137, tail_d)]
    bench_shape = (4096, 4096 if not eval_mode else 5120)
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_rmsnorm_residual_act",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused RMSNorm + {'pre' if pre_add else 'post'}-residual + {act}",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=test_shapes,
        bench_shape=bench_shape,
        notes="Inputs are 2D [M, D] (and 1D [D] params). Support any M and any D <= 8192.",
    )


def _gen_layernorm_gate(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    gate_act = rng.choice(["mish", "gelu_tanh"] if eval_mode else ["sigmoid", "silu", "tanh", "gelu"])
    has_res = rng.choice([True, False])
    eps = rng.choice([1e-5, 1e-6])
    gate_scale = round(rng.uniform(0.5, 2.0), 2)
    sig = "x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor" + (
        ", residual: torch.Tensor" if has_res else ""
    )
    lines = [
        f"def ref_fn({sig}) -> torch.Tensor:",
        "    xf = x.float()",
        "    mean = xf.mean(dim=-1, keepdim=True)",
        "    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)",
        f"    normed = (xf - mean) * torch.rsqrt(var + {eps}) * weight.float() + bias.float()",
        f"    out = normed * {_act_expr(gate_act, f'(gate.float() * {gate_scale})')}",
    ]
    if has_res:
        lines.append("    out = out + residual.float()")
    lines.append("    return out.to(x.dtype)")
    ref_fn_src = "\n".join(lines)
    res_gen = "    residual = torch.randn((M, D), generator=g, device=device, dtype=DTYPE) * 0.5\n" if has_res else ""
    ret = "(x, gate, weight, bias, residual)" if has_res else "(x, gate, weight, bias)"
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, D = shape\n"
        "    x = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    gate = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    weight = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
        "    bias = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        f"{res_gen}"
        f"    return {ret}\n"
    )
    tail_d = rng.choice([1536, 3072] if eval_mode else [512, 768, 1280, 2560])
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_layernorm_gate",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused LayerNorm + {gate_act} gating",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (256, 1024), (113, tail_d)],
        bench_shape=(4096, 4096),
        notes="Compute mean/variance in fp32, apply affine + gate in a single fused kernel.",
    )


def _gen_glu_mlp_act(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    act = rng.choice(["mish", "relu2", "gelu_tanh"] if eval_mode else ["silu", "gelu", "relu", "sigmoid", "tanh"])
    has_bias = rng.choice([True, False])
    clamp_val = rng.choice([None, 7.0, 10.0])
    alpha = round(rng.uniform(0.7, 1.7), 2)
    sig = "gate: torch.Tensor, up: torch.Tensor" + (", b_gate: torch.Tensor, b_up: torch.Tensor" if has_bias else "")
    lines = [
        f"def ref_fn({sig}) -> torch.Tensor:",
        "    gf = gate.float()",
        "    uf = up.float()",
    ]
    if has_bias:
        lines.append("    gf = gf + b_gate.float()")
        lines.append("    uf = uf + b_up.float()")
    if clamp_val is not None:
        lines.append(f"    gf = gf.clamp(min=-{clamp_val}, max={clamp_val})")
        lines.append(f"    uf = uf.clamp(min=-{clamp_val}, max={clamp_val})")
    lines.append(f"    out = {_act_expr(act, f'(gf * {alpha})')} * uf")
    lines.append("    return out.to(gate.dtype)")
    ref_fn_src = "\n".join(lines)
    b_gen = (
        "    b_gate = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        "    b_up = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        if has_bias
        else ""
    )
    ret = "(gate, up, b_gate, b_up)" if has_bias else "(gate, up)"
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, D = shape\n"
        "    gate = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    up = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        f"{b_gen}"
        f"    return {ret}\n"
    )
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_glu_mlp_act",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused GLU ({act}) activation",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 512), (256, 4096), (99, 6656 if eval_mode else 3072)],
        bench_shape=(4096, 14336),
        notes="Inputs are 2D [M, D] (biases 1D [D] if present). Fuse all elementwise ops in one pass.",
    )


def _gen_qk_norm_rope(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    scale = round(rng.uniform(1.0, 4.0), 2)
    eps = rng.choice([1e-5, 1e-6])
    transpose_out = rng.choice([True, False])
    interleaved = eval_mode and rng.random() < 0.5
    lines = [
        "def ref_fn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:",
        "    # x: [B, T, H, D], cos/sin: [B, T, D]",
        "    xf = x.float()",
        f"    normed = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + {eps})) * {scale}",
        "    c = cos.float().unsqueeze(2)",
        "    s = sin.float().unsqueeze(2)",
    ]
    if interleaved:
        lines += [
            "    x_even = normed[..., 0::2]",
            "    x_odd = normed[..., 1::2]",
            "    c_e = c[..., 0::2]",
            "    s_e = s[..., 0::2]",
            "    out = torch.stack((x_even * c_e - x_odd * s_e, x_even * s_e + x_odd * c_e), dim=-1).flatten(-2)",
        ]
    else:
        lines += [
            "    half = normed.shape[-1] // 2",
            "    rot = torch.cat((-normed[..., half:], normed[..., :half]), dim=-1)",
            "    out = normed * c + rot * s",
        ]
    if transpose_out:
        lines.append("    return out.transpose(1, 2).contiguous().to(x.dtype)")
    else:
        lines.append("    return out.to(x.dtype)")
    ref_fn_src = "\n".join(lines)
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    B, T, H, D = shape\n"
        "    x = torch.randn((B, T, H, D), generator=g, device=device, dtype=DTYPE)\n"
        "    theta = torch.randn((B, T, D // 2), generator=g, device=device, dtype=torch.float32)\n"
        "    emb = torch.cat((theta, theta), dim=-1)\n"
        "    cos = emb.cos().to(DTYPE)\n"
        "    sin = emb.sin().to(DTYPE)\n"
        "    return (x, cos, sin)\n"
    )
    head_d = rng.choice([64, 128])
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_qk_norm_rope",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused QK-RMSNorm + scale={scale} + {'interleaved' if interleaved else 'half-split'} RoPE",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(2, 32, 8, head_d), (4, 128, 16, head_d), (3, 77, 12, head_d)],
        bench_shape=(4, 2048, 32, head_d),
        notes="Head dim D is power-of-2 (64 or 128). Fuse QK-norm, scaling, RoPE, and optional [B,T,H,D]->[B,H,T,D] transpose.",
    )


def _gen_softcap_masked_softmax(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    temp = round(rng.uniform(0.25, 2.0), 2)
    softcap = rng.choice([15.0, 20.0, 30.0, 50.0] if not eval_mode else [12.0, 25.0, 40.0])
    has_mask = rng.choice([True, False])
    sig = "x: torch.Tensor, mask: torch.Tensor" if has_mask else "x: torch.Tensor"
    lines = [
        f"def ref_fn({sig}) -> torch.Tensor:",
        f"    s = (x.float() * {temp})",
        f"    s = torch.tanh(s / {softcap}) * {softcap}",
    ]
    if has_mask:
        lines.append("    s = s.masked_fill(mask == 0, float('-inf'))")
    lines.append("    return torch.softmax(s, dim=-1).to(x.dtype)")
    ref_fn_src = "\n".join(lines)
    if has_mask:
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, N = shape\n"
            "    x = torch.randn((M, N), generator=g, device=device, dtype=DTYPE) * 2.0\n"
            "    mask = (torch.rand((M, N), generator=g, device=device) > 0.25).to(torch.int8)\n"
            "    mask[:, 0] = 1\n"
            "    return (x, mask)\n"
        )
    else:
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, N = shape\n"
            "    x = torch.randn((M, N), generator=g, device=device, dtype=DTYPE) * 2.0\n"
            "    return (x,)\n"
        )
    tail_n = rng.choice([1537, 3001] if eval_mode else [333, 777, 1500, 2055])
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_softcap_masked_softmax",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused softcapped ({softcap}) {'masked ' if has_mask else ''}softmax",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 128), (256, 1024), (73, tail_n)],
        bench_shape=(4096, 4096),
        notes="Numerically stable rowwise softmax in fp32 after scaling, tanh softcapping, and optional binary mask.",
    )


def _gen_rowwise_kl_or_ce(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["kl", "entropy"] if eval_mode else ["ce", "kl", "entropy"])
    temp = round(rng.uniform(0.5, 2.0), 2)
    if mode == "ce":
        ref_fn_src = (
            "def ref_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:\n"
            f"    scaled = logits.float() / {temp}\n"
            "    log_probs = F.log_softmax(scaled, dim=-1)\n"
            "    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)\n"
            "    return nll.to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, V = shape\n"
            "    logits = torch.randn((M, V), generator=g, device=device, dtype=DTYPE)\n"
            "    targets = torch.randint(0, V, (M,), generator=g, device=device, dtype=torch.int64)\n"
            "    return (logits, targets)\n"
        )
    elif mode == "kl":
        ref_fn_src = (
            "def ref_fn(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:\n"
            f"    lp = F.log_softmax(p_logits.float() / {temp}, dim=-1)\n"
            f"    lq = F.log_softmax(q_logits.float() / {temp}, dim=-1)\n"
            "    p = lp.exp()\n"
            "    return (p * (lp - lq)).sum(dim=-1).to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, V = shape\n"
            "    p_logits = torch.randn((M, V), generator=g, device=device, dtype=DTYPE)\n"
            "    q_logits = torch.randn((M, V), generator=g, device=device, dtype=DTYPE)\n"
            "    return (p_logits, q_logits)\n"
        )
    else:
        ref_fn_src = (
            "def ref_fn(logits: torch.Tensor) -> torch.Tensor:\n"
            f"    lp = F.log_softmax(logits.float() / {temp}, dim=-1)\n"
            "    return -(lp.exp() * lp).sum(dim=-1).to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, V = shape\n"
            "    logits = torch.randn((M, V), generator=g, device=device, dtype=DTYPE)\n"
            "    return (logits,)\n"
        )
    tail_v = rng.choice([1536, 3072] if eval_mode else [500, 1003, 2048, 3000])
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_rowwise_kl_or_ce",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused rowwise {mode.upper()} (temp={temp})",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (256, 1024), (91, tail_v)],
        bench_shape=(4096, 4096),
        notes="Return 1D float32 tensor [M]. Use online or row-resident fp32 logsumexp for numerical stability.",
    )


def _gen_dropout_res_norm(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    # Deterministic binary mask input so ref_fn and triton_fn match bit-for-bit without RNG divergence
    dtype = rng.choice(["bfloat16", "float32"])
    p = round(rng.uniform(0.12, 0.38) if eval_mode else rng.uniform(0.05, 0.45), 2)
    inv_keep = round(1.0 / (1.0 - p), 6)
    use_ln = rng.choice([True, False])
    res_scale = round(rng.uniform(0.5, 1.5), 2)
    eps = rng.choice([1e-5, 1e-6])
    if use_ln:
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, mask: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:\n"
            f"    dropped = torch.where(mask > 0, x.float() * {inv_keep}, 0.0)\n"
            f"    h = dropped + residual.float() * {res_scale}\n"
            "    m = h.mean(dim=-1, keepdim=True)\n"
            "    v = (h - m).pow(2).mean(dim=-1, keepdim=True)\n"
            f"    y = (h - m) * torch.rsqrt(v + {eps}) * weight.float() + bias.float()\n"
            "    return y.to(x.dtype)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, D = shape\n"
            "    x = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            f"    mask = (torch.rand((M, D), generator=g, device=device) >= {p}).to(torch.uint8)\n"
            "    residual = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    weight = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
            "    bias = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
            "    return (x, mask, residual, weight, bias)\n"
        )
    else:
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, mask: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n"
            f"    dropped = torch.where(mask > 0, x.float() * {inv_keep}, 0.0)\n"
            f"    h = dropped + residual.float() * {res_scale}\n"
            f"    rstd = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + {eps})\n"
            "    return (h * rstd * weight.float()).to(x.dtype)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, D = shape\n"
            "    x = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            f"    mask = (torch.rand((M, D), generator=g, device=device) >= {p}).to(torch.uint8)\n"
            "    residual = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    weight = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
            "    return (x, mask, residual, weight)\n"
        )
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_dropout_res_norm",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused masked dropout (p={p}) + residual + {'LayerNorm' if use_ln else 'RMSNorm'}",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (256, 1024), (83, 1536 if eval_mode else 1280)],
        bench_shape=(4096, 4096),
        notes="Fuse mask scaling, residual addition, and normalization in one single Triton kernel.",
    )


def _gen_optimizer_step(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    opt_kind = rng.choice(["lion", "adamw_clipped"] if eval_mode else ["adamw", "sgd_mom", "lion"])
    lr = round(rng.uniform(5e-5, 2e-3), 6)
    wd = round(rng.uniform(0.005, 0.12), 4)
    if opt_kind in ("adamw", "adamw_clipped"):
        b1, b2, eps, step = 0.9, 0.999, 1e-8, rng.choice([5, 10, 50])
        bc1 = 1.0 - b1**step
        bc2 = 1.0 - b2**step
        clip_line = "    g = g.clamp(-1.0, 1.0)\n" if opt_kind == "adamw_clipped" else ""
        ref_fn_src = (
            "def ref_fn(param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor, exp_avg_sq: torch.Tensor):\n"
            "    p = param.float()\n"
            "    g = grad.float()\n"
            f"{clip_line}"
            f"    m = {b1} * exp_avg.float() + {1.0 - b1} * g\n"
            f"    v = {b2} * exp_avg_sq.float() + {1.0 - b2} * (g * g)\n"
            f"    p_new = p * (1.0 - {lr * wd}) - {lr} * (m / {bc1}) / (torch.sqrt(v / {bc2}) + {eps})\n"
            "    return p_new, m, v\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    (N,) = shape\n"
            "    param = torch.randn((N,), generator=g, device=device, dtype=torch.float32)\n"
            "    grad = torch.randn((N,), generator=g, device=device, dtype=torch.float32) * 0.5\n"
            "    exp_avg = torch.randn((N,), generator=g, device=device, dtype=torch.float32) * 0.1\n"
            "    exp_avg_sq = torch.rand((N,), generator=g, device=device, dtype=torch.float32) * 0.1 + 1e-4\n"
            "    return (param, grad, exp_avg, exp_avg_sq)\n"
        )
    elif opt_kind == "lion":
        b1, b2 = 0.9, 0.99
        ref_fn_src = (
            "def ref_fn(param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor):\n"
            "    p = param.float()\n"
            "    g = grad.float()\n"
            "    m = exp_avg.float()\n"
            f"    upd = torch.sign({b1} * m + {round(1.0 - b1, 4)} * g)\n"
            f"    p_new = p * (1.0 - {lr * wd}) - {lr} * upd\n"
            f"    m_new = {b2} * m + {round(1.0 - b2, 4)} * g\n"
            "    return p_new, m_new\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    (N,) = shape\n"
            "    param = torch.randn((N,), generator=g, device=device, dtype=torch.float32)\n"
            "    grad = torch.randn((N,), generator=g, device=device, dtype=torch.float32) * 0.5\n"
            "    exp_avg = torch.randn((N,), generator=g, device=device, dtype=torch.float32) * 0.1\n"
            "    return (param, grad, exp_avg)\n"
        )
    else:
        mom = 0.9
        ref_fn_src = (
            "def ref_fn(param: torch.Tensor, grad: torch.Tensor, buf: torch.Tensor):\n"
            "    p = param.float()\n"
            "    g = grad.float()\n"
            f"    b_new = {mom} * buf.float() + g\n"
            f"    p_new = p * (1.0 - {lr * wd}) - {lr} * b_new\n"
            "    return p_new, b_new\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    (N,) = shape\n"
            "    param = torch.randn((N,), generator=g, device=device, dtype=torch.float32)\n"
            "    grad = torch.randn((N,), generator=g, device=device, dtype=torch.float32) * 0.5\n"
            "    buf = torch.randn((N,), generator=g, device=device, dtype=torch.float32) * 0.1\n"
            "    return (param, grad, buf)\n"
        )
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_optimizer_step",
        difficulty="medium",
        dtype="float32",
        title=f"Fused {opt_kind} optimizer update (out-of-place)",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(1024,), (65536,), (131071,)],
        bench_shape=(16777216,),
        notes="Return newly allocated updated tensors (do NOT mutate inputs in place so ref_fn and triton_fn compare cleanly).",
    )


def _gen_online_stats_affine(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    stat = rng.choice(["l2_norm", "max_abs", "zscore"] if not eval_mode else ["l2_norm_silu", "zscore_gelu"])
    eps = rng.choice([1e-5, 1e-6])
    gain = round(rng.uniform(0.5, 2.5), 2)
    if stat in ("l2_norm", "l2_norm_silu"):
        extra = "\n    y = F.silu(y)" if stat == "l2_norm_silu" else ""
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:\n"
            "    xf = x.float()\n"
            f"    inv_norm = torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + {eps})\n"
            f"    y = xf * inv_norm * (scale.float() * {gain}) + shift.float(){extra}\n"
            "    return y.to(x.dtype)\n"
        )
    elif stat == "max_abs":
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:\n"
            "    xf = x.float()\n"
            f"    denom = xf.abs().amax(dim=-1, keepdim=True).clamp(min={eps})\n"
            f"    y = (xf / denom) * (scale.float() * {gain}) + shift.float()\n"
            "    return y.to(x.dtype)\n"
        )
    else:
        extra = "\n    y = F.gelu(y)" if stat == "zscore_gelu" else ""
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:\n"
            "    xf = x.float()\n"
            "    m = xf.mean(dim=-1, keepdim=True)\n"
            f"    rstd = torch.rsqrt((xf - m).pow(2).mean(dim=-1, keepdim=True) + {eps})\n"
            f"    y = (xf - m) * rstd * (scale.float() * {gain}) + shift.float(){extra}\n"
            "    return y.to(x.dtype)\n"
        )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, D = shape\n"
        "    x = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    scale = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
        "    shift = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        "    return (x, scale, shift)\n"
    )
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_online_stats_affine",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused rowwise {stat} + affine",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (256, 1024), (101, 1536 if eval_mode else 768)],
        bench_shape=(4096, 4096),
        notes="Fuse rowwise reduction, normalization, affine scale+shift, and optional activation in one pass.",
    )


def _gen_attn_gate_postnorm(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    temp = round(rng.uniform(0.5, 1.5), 2)
    centered = rng.choice([True, False])
    eps = 1e-6
    w_expr = "(1.0 + weight.float())" if centered else "weight.float()"
    ref_fn_src = (
        "def ref_fn(attn_out: torch.Tensor, gate: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n"
        f"    gated = attn_out.float() * torch.sigmoid(gate.float() * {temp})\n"
        f"    rstd = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + {eps})\n"
        f"    y = residual.float() + gated * rstd * {w_expr}\n"
        "    return y.to(attn_out.dtype)\n"
    )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, D = shape\n"
        "    attn_out = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    gate = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    residual = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    weight = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        "    return (attn_out, gate, residual, weight)\n"
    )
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_attn_gate_postnorm",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused sigmoid attention gate + {'centered ' if centered else ''}post-RMSNorm + residual",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (256, 2048), (111, 3072 if eval_mode else 1536)],
        bench_shape=(4096, 4096),
        notes="Fuse sigmoid gating, RMSNorm reduction, and residual addition in one Triton kernel.",
    )


def _gen_block_quant_dequant(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    qmax = rng.choice([63.0, 127.0, 240.0, 448.0] if not eval_mode else [31.0, 127.0, 448.0])
    group_size = rng.choice([32, 64, 128] if not eval_mode else [32, 128])
    eps = rng.choice([1e-5, 1e-6, 1e-7])
    scale_mult = round(rng.uniform(0.8, 1.25), 2)
    ref_fn_src = (
        "def ref_fn(x: torch.Tensor):\n"
        f"    # Per-group (G={group_size}) symmetric absmax quantization -> (deq, scale)\n"
        "    M, D = x.shape\n"
        f"    G = {group_size}\n"
        "    xg = x.float().view(M, D // G, G)\n"
        f"    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min={eps})\n"
        f"    scale = (amax / {qmax}) * {scale_mult}\n"
        f"    q = torch.round(xg / scale).clamp(-{qmax}, {qmax})\n"
        "    deq = (q * scale).view(M, D).to(x.dtype)\n"
        "    return deq, scale.squeeze(-1).to(torch.float32)\n"
    )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, D = shape\n"
        "    x = torch.randn((M, D), generator=g, device=device, dtype=DTYPE) * 2.0\n"
        "    return (x,)\n"
    )
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_block_quant_dequant",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused per-group (G={group_size}, qmax={qmax}) quantize-dequantize",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (256, 1024), (77, 1536)],
        bench_shape=(4096, 4096),
        notes=f"D is divisible by {group_size}. Return (dequantized [M, D] in x.dtype, scale [M, D // {group_size}] in fp32).",
        loose_tol=True,
    )


def _gen_2d_bias_act_res(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    act = rng.choice(["mish", "gelu_tanh"] if eval_mode else ["silu", "gelu", "relu", "tanh"])
    has_row_scale = rng.choice([True, False])
    res_alpha = round(rng.uniform(0.5, 1.5), 2)
    sig = "x: torch.Tensor, row_bias: torch.Tensor, col_bias: torch.Tensor, residual: torch.Tensor" + (
        ", row_scale: torch.Tensor" if has_row_scale else ""
    )
    lines = [
        f"def ref_fn({sig}) -> torch.Tensor:",
        "    h = x.float() + row_bias.float().unsqueeze(1) + col_bias.float().unsqueeze(0)",
    ]
    if has_row_scale:
        lines.append("    h = h * row_scale.float().unsqueeze(1)")
    lines.append(f"    y = {_act_expr(act, 'h')} + residual.float() * {res_alpha}")
    lines.append("    return y.to(x.dtype)")
    ref_fn_src = "\n".join(lines)
    rs_gen = "    row_scale = torch.randn((M,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n" if has_row_scale else ""
    ret = "(x, row_bias, col_bias, residual, row_scale)" if has_row_scale else "(x, row_bias, col_bias, residual)"
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, N = shape\n"
        "    x = torch.randn((M, N), generator=g, device=device, dtype=DTYPE)\n"
        "    row_bias = torch.randn((M,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        "    col_bias = torch.randn((N,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        "    residual = torch.randn((M, N), generator=g, device=device, dtype=DTYPE) * 0.5\n"
        f"{rs_gen}"
        f"    return {ret}\n"
    )
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_2d_bias_act_res",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused 2D row+col broadcast bias + {act} + residual",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(64, 128), (512, 1024), (139, 1533)],
        bench_shape=(4096, 4096),
        notes="Fuse 2D tiled load with row [M] and col [N] broadcast vectors, activation, and residual add.",
    )


def _gen_weighted_cumsum_or_pool(rng: random.Random, tid: str, split: str, eval_mode: bool) -> KernelTask:
    # Causal 3-tap depthwise conv1d + activation + residual (fast 1D sequence fusion)
    dtype = rng.choice(["bfloat16", "float32"])
    act = rng.choice(["gelu", "tanh"] if eval_mode else ["silu", "relu", "none"])
    res_scale = round(rng.uniform(0.5, 1.5), 2)
    ref_fn_src = (
        "def ref_fn(x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:\n"
        "    # Causal 3-tap depthwise 1D conv on [B, T, D] with per-channel taps w0, w1, w2 ([D]) + residual\n"
        "    xf = x.float()\n"
        "    x_prev1 = F.pad(xf[:, :-1, :], (0, 0, 1, 0))\n"
        "    x_prev2 = F.pad(xf[:, :-2, :], (0, 0, 2, 0))\n"
        "    y = xf * w0.float() + x_prev1 * w1.float() + x_prev2 * w2.float()\n"
        f"    y = {_act_expr(act, 'y')} + xf * {res_scale}\n"
        "    return y.to(x.dtype)\n"
    )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    B, T, D = shape\n"
        "    x = torch.randn((B, T, D), generator=g, device=device, dtype=DTYPE)\n"
        "    w0 = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.3\n"
        "    w1 = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.3\n"
        "    w2 = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.3\n"
        "    return (x, w0, w1, w2)\n"
    )
    return _build_task(
        task_id=tid,
        split=split,
        archetype="fused_causal_conv3_act_res",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused causal 3-tap depthwise conv1d + {act} + residual",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(2, 64, 256), (4, 512, 1024), (3, 137, 777)],
        bench_shape=(4, 2048, 2048),
        notes="Zero-pad t < 1 (for t-1) and t < 2 (for t-2). Fuse all 3 taps, activation, and residual in one kernel.",
    )


# ---------------------------------------------------------------------------
# 6 Strictly Held-Out OOD Eval Archetypes (NEVER seen in training!)
# ---------------------------------------------------------------------------


def _gen_ood_centered_post_res_pre_norm(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    eps_post = rng.choice([1e-8, 1e-6])
    eps_pre = rng.choice([1e-5, 1e-6])
    ref_fn_src = (
        "def ref_fn(x: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor, w_pre: torch.Tensor):\n"
        "    xf = x.float()\n"
        f"    rstd_p = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + {eps_post})\n"
        "    res_out = (residual.float() + (xf * rstd_p * (1.0 + w_post.float())).to(x.dtype).float()).to(x.dtype)\n"
        "    rf = res_out.float()\n"
        f"    rstd_pre = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + {eps_pre})\n"
        "    norm_out = (rf * rstd_pre * (1.0 + w_pre.float())).to(x.dtype)\n"
        "    return res_out, norm_out\n"
    )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, D = shape\n"
        "    x = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    residual = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    w_post = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        "    w_pre = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        "    return (x, residual, w_post, w_pre)\n"
    )
    tail_d = rng.choice([1536, 3072, 6656])
    return _build_task(
        task_id=tid,
        split="eval_ood",
        archetype="ood_centered_post_res_pre_norm",
        difficulty="hard",
        dtype=dtype,
        title="Fused centered post-RMSNorm + residual + centered pre-RMSNorm (dual output)",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (256, 2048), (97, tail_d)],
        bench_shape=(4096, 6656),
        notes="Return (res_out, norm_out) in one row-resident kernel reading x and residual once.",
    )


def _gen_ood_group_norm_act(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    num_groups = rng.choice([8, 16, 32])
    act = rng.choice(["silu", "gelu", "none"])
    eps = 1e-5
    ref_fn_src = (
        "def ref_fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:\n"
        f"    # x: [B, C, L], GroupNorm with G={num_groups} groups + affine + {act}\n"
        f"    y = F.group_norm(x.float(), {num_groups}, weight.float(), bias.float(), eps={eps})\n"
        f"    y = {_act_expr(act, 'y')}\n"
        "    return y.to(x.dtype)\n"
    )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    B, C, L = shape\n"
        "    x = torch.randn((B, C, L), generator=g, device=device, dtype=DTYPE)\n"
        "    weight = torch.randn((C,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
        "    bias = torch.randn((C,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        "    return (x, weight, bias)\n"
    )
    return _build_task(
        task_id=tid,
        split="eval_ood",
        archetype="ood_group_norm_act",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused GroupNorm (G={num_groups}) + {act}",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(2, 64, 32), (4, 256, 64), (3, 128, 53)],
        bench_shape=(16, 512, 256),
        notes=f"C is divisible by {num_groups}. Compute per-(b, group) mean/variance over (C//G)*L elements in fp32.",
    )


def _gen_ood_moe_topk_router(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    temp = round(rng.uniform(0.5, 1.5), 2)
    ref_fn_src = (
        "def ref_fn(logits: torch.Tensor):\n"
        "    # MoE Top-2 softmax router: returns (renorm_weights [M, 2] fp32, top2_indices [M, 2] int64)\n"
        f"    probs = torch.softmax(logits.float() / {temp}, dim=-1)\n"
        "    vals, idx = torch.topk(probs, k=2, dim=-1)\n"
        "    weights = vals / vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)\n"
        "    return weights, idx\n"
    )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, E = shape\n"
        "    logits = torch.randn((M, E), generator=g, device=device, dtype=DTYPE)\n"
        "    return (logits,)\n"
    )
    n_exp = rng.choice([8, 16, 32, 64])
    return _build_task(
        task_id=tid,
        split="eval_ood",
        archetype="ood_moe_topk_router",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused MoE Top-2 softmax router (temp={temp})",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(64, n_exp), (1024, n_exp), (257, n_exp)],
        bench_shape=(16384, n_exp),
        notes="Return (weights [M, 2] float32, indices [M, 2] int64). Fuse softmax + top-2 argmax + renormalization.",
    )


def _gen_ood_huber_or_focal_loss(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    kind = rng.choice(["huber", "focal"])
    if kind == "huber":
        delta = round(rng.choice([0.5, 1.0, 2.0]), 2)
        ref_fn_src = (
            "def ref_fn(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n"
            "    diff = (pred.float() - target.float()).abs()\n"
            f"    loss = torch.where(diff < {delta}, 0.5 * diff * diff, {delta} * (diff - 0.5 * {delta}))\n"
            "    return (loss * weight.float()).to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, D = shape\n"
            "    pred = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    target = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    weight = torch.rand((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    return (pred, target, weight)\n"
        )
    else:
        gamma = round(rng.choice([1.5, 2.0, 2.5]), 2)
        alpha = round(rng.choice([0.25, 0.5, 0.75]), 2)
        ref_fn_src = (
            "def ref_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:\n"
            "    # Binary focal loss from logits\n"
            "    x = logits.float()\n"
            "    y = targets.float()\n"
            "    bce = F.binary_cross_entropy_with_logits(x, y, reduction='none')\n"
            "    p = torch.sigmoid(x)\n"
            "    pt = torch.where(y > 0.5, p, 1.0 - p)\n"
            f"    at = torch.where(y > 0.5, {alpha}, {round(1.0 - alpha, 4)})\n"
            f"    return (at * (1.0 - pt).pow({gamma}) * bce).to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, D = shape\n"
            "    logits = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    targets = (torch.rand((M, D), generator=g, device=device) > 0.5).to(DTYPE)\n"
            "    return (logits, targets)\n"
        )
    return _build_task(
        task_id=tid,
        split="eval_ood",
        archetype="ood_huber_or_focal_loss",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused elementwise {kind} loss",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(64, 256), (512, 1024), (113, 1537)],
        bench_shape=(4096, 4096),
        notes="Return float32 tensor with same shape as inputs. Fuse all ops into a single Triton pass.",
    )


def _gen_ood_gated_linear_recurrence(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    gate_bias = round(rng.uniform(-0.5, 1.0), 2)
    ref_fn_src = (
        "def ref_fn(x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:\n"
        "    # Causal per-feature EMA / gated linear recurrence on [B, T, D]: h_t = g_t * h_{t-1} + (1 - g_t) * x_t\n"
        "    B, T, D = x.shape\n"
        "    xf = x.float()\n"
        f"    gf = torch.sigmoid(gate_logits.float() + {gate_bias})\n"
        "    out = torch.empty_like(xf)\n"
        "    h = torch.zeros((B, D), device=x.device, dtype=torch.float32)\n"
        "    for t in range(T):\n"
        "        g_t = gf[:, t, :]\n"
        "        h = g_t * h + (1.0 - g_t) * xf[:, t, :]\n"
        "        out[:, t, :] = h\n"
        "    return out.to(x.dtype)\n"
    )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    B, T, D = shape\n"
        "    x = torch.randn((B, T, D), generator=g, device=device, dtype=DTYPE)\n"
        "    gate_logits = torch.randn((B, T, D), generator=g, device=device, dtype=DTYPE)\n"
        "    return (x, gate_logits)\n"
    )
    return _build_task(
        task_id=tid,
        split="eval_ood",
        archetype="ood_gated_linear_recurrence",
        difficulty="hard",
        dtype=dtype,
        title="Fused causal gated linear recurrence (EMA scan over T)",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(2, 64, 128), (4, 256, 512), (3, 131, 385)],
        bench_shape=(8, 1024, 1024),
        notes="Parallelize over (B, D) blocks and scan sequentially across T in fp32 registers.",
    )


def _gen_ood_cosine_sim_temp(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    temp = round(rng.uniform(0.05, 0.2), 3)
    margin = round(rng.uniform(0.0, 0.3), 2)
    ref_fn_src = (
        "def ref_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
        "    # Rowwise cosine similarity scaled by 1/temp with margin shift -> [M] float32\n"
        "    af = a.float()\n"
        "    bf = b.float()\n"
        "    dot = (af * bf).sum(dim=-1)\n"
        "    na = torch.rsqrt(af.pow(2).sum(dim=-1) + 1e-8)\n"
        "    nb = torch.rsqrt(bf.pow(2).sum(dim=-1) + 1e-8)\n"
        f"    return ((dot * na * nb - {margin}) / {temp}).to(torch.float32)\n"
    )
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    M, D = shape\n"
        "    a = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    b = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
        "    return (a, b)\n"
    )
    return _build_task(
        task_id=tid,
        split="eval_ood",
        archetype="ood_cosine_sim_temp",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused rowwise cosine similarity (temp={temp}, margin={margin})",
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (512, 1024), (109, 1536)],
        bench_shape=(8192, 4096),
        notes="Compute dot, ||a||^2, ||b||^2 in a single fused pass over a and b; return 1D float32 [M].",
    )


TRAIN_GENERATORS = [
    _gen_rmsnorm_residual_act,
    _gen_layernorm_gate,
    _gen_glu_mlp_act,
    _gen_qk_norm_rope,
    _gen_softcap_masked_softmax,
    _gen_rowwise_kl_or_ce,
    _gen_dropout_res_norm,
    _gen_optimizer_step,
    _gen_online_stats_affine,
    _gen_attn_gate_postnorm,
    _gen_block_quant_dequant,
    _gen_2d_bias_act_res,
    _gen_weighted_cumsum_or_pool,
]

OOD_GENERATORS = [
    _gen_ood_centered_post_res_pre_norm,
    _gen_ood_group_norm_act,
    _gen_ood_moe_topk_router,
    _gen_ood_huber_or_focal_loss,
    _gen_ood_gated_linear_recurrence,
    _gen_ood_cosine_sim_temp,
]


# ---------------------------------------------------------------------------
# 4 Additional General-Primitive Training Archetypes (v3) — STRICTLY DISJOINT
# from all 6 eval_ood archetypes (no GroupNorm, no MoE Top-2 softmax router,
# no sigmoid-gated EMA recurrence, no cosine sim, no Huber/Focal).
# ---------------------------------------------------------------------------


def _gen_v3_3d_channel_pool_norm(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["instance_zscore_act", "spatial_rms_over_c", "channel_max_mean_mix"])
    eps = rng.choice([1e-5, 1e-6])
    if mode == "instance_zscore_act":
        act = rng.choice(["silu", "relu", "tanh", "none"])
        lines = [
            "def ref_fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:",
            "    # Per-(b, c) z-score normalization over spatial axis L on [B, C, L]",
            "    xf = x.float()",
            "    mean = xf.mean(dim=-1, keepdim=True)",
            "    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)",
            f"    y = (xf - mean) * torch.rsqrt(var + {eps}) * weight.float().view(1, -1, 1) + bias.float().view(1, -1, 1)",
        ]
        if act != "none":
            lines.append(f"    y = {_act_expr(act, 'y')}")
        lines.append("    return y.to(x.dtype)")
        ref_fn_src = "\n".join(lines)
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    B, C, L = shape\n"
            "    x = torch.randn((B, C, L), generator=g, device=device, dtype=DTYPE)\n"
            "    weight = torch.randn((C,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
            "    bias = torch.randn((C,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
            "    return (x, weight, bias)\n"
        )
        title = f"Fused 3D [B,C,L] per-channel z-score norm over L + {act}"
        notes = "Input x is 3D [B, C, L], weight/bias are 1D [C]. Reduce over L in fp32 per (b, c)."
    elif mode == "spatial_rms_over_c":
        scale = round(rng.uniform(0.5, 2.0), 2)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:\n"
            "    # Per-(b, l) RMSNorm across channel axis C (dim=1) on [B, C, L]\n"
            "    xf = x.float()\n"
            f"    rstd = torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + {eps})\n"
            f"    y = xf * rstd * (weight.float().view(1, -1, 1) * {scale}) + residual.float()\n"
            "    return y.to(x.dtype)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    B, C, L = shape\n"
            "    x = torch.randn((B, C, L), generator=g, device=device, dtype=DTYPE)\n"
            "    weight = torch.randn((C,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
            "    residual = torch.randn((B, C, L), generator=g, device=device, dtype=DTYPE) * 0.5\n"
            "    return (x, weight, residual)\n"
        )
        title = "Fused 3D [B,C,L] strided channel-axis RMSNorm (dim=1) + residual"
        notes = "Reduce across non-contiguous dim=1 (C) for each (b, l) using proper 3D strides in fp32."
    else:
        alpha = round(rng.uniform(0.3, 0.8), 2)
        beta = round(1.0 - alpha, 2)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:\n"
            "    # Fused per-(b, c) spatial max+mean blend over L -> [B, C] float32\n"
            "    xf = x.float()\n"
            "    m_max = xf.max(dim=-1).values\n"
            "    m_mean = xf.mean(dim=-1)\n"
            f"    return ({alpha} * m_max + {beta} * m_mean + bias.float().view(1, -1)).to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    B, C, L = shape\n"
            "    x = torch.randn((B, C, L), generator=g, device=device, dtype=DTYPE)\n"
            "    bias = torch.randn((C,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
            "    return (x, bias)\n"
        )
        title = "Fused 3D [B,C,L] spatial max+mean pooling over L"
        notes = "Compute max and mean over L in a single pass per (b, c); return [B, C] float32."
    return _build_task(
        task_id=tid,
        split="train",
        archetype="v3_3d_channel_pool_norm",
        difficulty="hard",
        dtype=dtype,
        title=title,
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(2, 64, 32), (4, 128, 128), (3, 96, 77)],
        bench_shape=(16, 256, 256),
        notes=notes,
    )


def _gen_v3_rowwise_argmax_select(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["argmax_margin", "argmin_lse_gap", "thresh_frac_argmax"])
    if mode == "argmax_margin":
        scale = round(rng.uniform(0.5, 2.0), 2)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor):\n"
            "    # Rowwise top-1 vs top-2 margin and argmax index -> (margin [M] fp32, idx [M] int64)\n"
            f"    xf = x.float() * {scale}\n"
            "    vals, idxs = torch.topk(xf, k=2, dim=-1)\n"
            "    margin = (vals[:, 0] - vals[:, 1]).to(torch.float32)\n"
            "    return margin, idxs[:, 0].to(torch.int64)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, N = shape\n"
            "    x = torch.randn((M, N), generator=g, device=device, dtype=DTYPE)\n"
            "    return (x,)\n"
        )
        title = f"Fused rowwise top1-top2 margin + argmax (scale={scale})"
        notes = "Return (margin [M] float32, argmax_idx [M] int64). Mask out argmax index in registers to find top-2."
    elif mode == "argmin_lse_gap":
        temp = round(rng.uniform(0.5, 2.0), 2)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor):\n"
            "    # Rowwise (logsumexp(x/T) - min(x/T)) and argmin index -> (gap [M] fp32, argmin [M] int64)\n"
            f"    xf = x.float() / {temp}\n"
            "    lse = torch.logsumexp(xf, dim=-1)\n"
            "    min_vals, min_idx = xf.min(dim=-1)\n"
            "    return (lse - min_vals).to(torch.float32), min_idx.to(torch.int64)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, N = shape\n"
            "    x = torch.randn((M, N), generator=g, device=device, dtype=DTYPE)\n"
            "    return (x,)\n"
        )
        title = f"Fused rowwise logsumexp-min gap + argmin (temp={temp})"
        notes = "Return (gap [M] float32, argmin_idx [M] int64). Compute stable logsumexp and argmin in fp32."
    else:
        thresh = round(rng.uniform(-0.5, 0.8), 2)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, bias: torch.Tensor):\n"
            "    # Rowwise fraction of entries > thresh and argmax index -> (frac [M] fp32, argmax [M] int64)\n"
            "    xf = x.float() + bias.float()\n"
            f"    frac = (xf > {thresh}).float().mean(dim=-1).to(torch.float32)\n"
            "    idx = xf.argmax(dim=-1).to(torch.int64)\n"
            "    return frac, idx\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, N = shape\n"
            "    x = torch.randn((M, N), generator=g, device=device, dtype=DTYPE)\n"
            "    bias = torch.randn((N,), generator=g, device=device, dtype=DTYPE) * 0.2\n"
            "    return (x, bias)\n"
        )
        title = f"Fused rowwise threshold fraction (>{thresh}) + argmax"
        notes = "Return (frac [M] float32, argmax_idx [M] int64) in one fused rowwise Triton kernel."
    n_cols = rng.choice([32, 64, 128, 256, 512])
    return _build_task(
        task_id=tid,
        split="train",
        archetype="v3_rowwise_argmax_select",
        difficulty="hard",
        dtype=dtype,
        title=title,
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(64, n_cols), (512, n_cols), (137, max(16, n_cols - 13))],
        bench_shape=(16384, n_cols),
        notes=notes,
    )


def _gen_v3_causal_prefix_scan(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["const_decay_accum", "running_max_gap", "reset_masked_accum"])
    if mode == "const_decay_accum":
        decay = round(rng.uniform(0.60, 0.98), 3)
        in_scale = round(rng.uniform(0.5, 1.5), 2)
        clip = rng.choice([None, 5.0, 8.0, 12.0])
        lines = [
            "def ref_fn(x: torch.Tensor) -> torch.Tensor:",
            f"    # Causal leaky integrator over T on [B, T, D]: h_t = {decay} * h_{{t-1}} + {in_scale} * x_t",
            "    B, T, D = x.shape",
            "    xf = x.float()",
            "    out = torch.empty_like(xf)",
            "    h = torch.zeros((B, D), device=x.device, dtype=torch.float32)",
            "    for t in range(T):",
            f"        h = {decay} * h + {in_scale} * xf[:, t, :]",
        ]
        if clip is not None:
            lines.append(f"        h = h.clamp(min=-{clip}, max={clip})")
        lines.append("        out[:, t, :] = h")
        lines.append("    return out.to(x.dtype)")
        ref_fn_src = "\n".join(lines)
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    B, T, D = shape\n"
            "    x = torch.randn((B, T, D), generator=g, device=device, dtype=DTYPE) * 0.5\n"
            "    return (x,)\n"
        )
        title = f"Fused causal leaky-decay prefix scan (decay={decay})"
    elif mode == "running_max_gap":
        use_exp = rng.choice([True, False])
        lines = [
            "def ref_fn(x: torch.Tensor) -> torch.Tensor:",
            "    # Causal running-max gap over T on [B, T, D]: m_t = max(m_{t-1}, x_t)",
            "    B, T, D = x.shape",
            "    xf = x.float()",
            "    out = torch.empty_like(xf)",
            "    m = torch.full((B, D), float('-inf'), device=x.device, dtype=torch.float32)",
            "    for t in range(T):",
            "        xt = xf[:, t, :]",
            "        m = torch.maximum(m, xt)",
            f"        out[:, t, :] = {'torch.exp(xt - m)' if use_exp else '(xt - m)'}",
            "    return out.to(x.dtype)",
        ]
        ref_fn_src = "\n".join(lines)
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    B, T, D = shape\n"
            "    x = torch.randn((B, T, D), generator=g, device=device, dtype=DTYPE)\n"
            "    return (x,)\n"
        )
        title = f"Fused causal running-max {'exp-' if use_exp else ''}gap scan over T"
    else:
        decay = round(rng.uniform(0.60, 0.97), 3)
        in_scale = round(rng.uniform(0.5, 1.5), 2)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:\n"
            f"    # Reset-masked causal decay scan over T on [B, T, D]: h_t = keep_t * {decay} * h_{{t-1}} + {in_scale} * x_t\n"
            "    B, T, D = x.shape\n"
            "    xf = x.float()\n"
            "    mf = keep_mask.float()\n"
            "    out = torch.empty_like(xf)\n"
            "    h = torch.zeros((B, D), device=x.device, dtype=torch.float32)\n"
            "    for t in range(T):\n"
            f"        h = mf[:, t, :] * {decay} * h + {in_scale} * xf[:, t, :]\n"
            "        out[:, t, :] = h\n"
            "    return out.to(x.dtype)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    B, T, D = shape\n"
            "    x = torch.randn((B, T, D), generator=g, device=device, dtype=DTYPE) * 0.5\n"
            "    keep_mask = (torch.rand((B, T, D), generator=g, device=device) > 0.2).to(DTYPE)\n"
            "    return (x, keep_mask)\n"
        )
        title = f"Fused reset-masked causal decay scan over T (decay={decay})"
    return _build_task(
        task_id=tid,
        split="train",
        archetype="v3_causal_prefix_scan",
        difficulty="hard",
        dtype=dtype,
        title=title,
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(2, 48, 128), (4, 192, 384), (3, 97, 261)],
        bench_shape=(8, 512, 1024),
        notes="Parallelize over (B, D) blocks with a sequential `for t in range(T):` loop in fp32 registers.",
    )


def _gen_v3_pairwise_stat_or_act(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["l1_l2_hybrid_dist", "softplus_sym_div", "gated_elu_softplus"])
    if mode == "l1_l2_hybrid_dist":
        w1 = round(rng.uniform(0.2, 0.8), 2)
        w2 = round(1.0 - w1, 2)
        eps = rng.choice([1e-6, 1e-8])
        ref_fn_src = (
            "def ref_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
            "    # Rowwise weighted L1 + RMS distance -> [M] float32\n"
            "    diff = a.float() - b.float()\n"
            "    l1 = diff.abs().mean(dim=-1)\n"
            f"    rms = torch.sqrt((diff * diff).mean(dim=-1) + {eps})\n"
            f"    return ({w1} * l1 + {w2} * rms).to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, D = shape\n"
            "    a = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    b = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    return (a, b)\n"
        )
        title = f"Fused rowwise L1+RMS hybrid distance ({w1}/{w2})"
        notes = "Compute L1 and RMS difference in one fused pass; return 1D [M] float32."
    elif mode == "softplus_sym_div":
        beta = round(rng.uniform(0.8, 2.0), 2)
        ref_fn_src = (
            "def ref_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
            "    # Rowwise symmetric Jeffreys-like divergence on softplus-transformed pairs -> [M] float32\n"
            f"    p = F.softplus(a.float(), beta={beta}) + 1e-4\n"
            f"    q = F.softplus(b.float(), beta={beta}) + 1e-4\n"
            "    return ((p - q) * (torch.log(p) - torch.log(q))).mean(dim=-1).to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, D = shape\n"
            "    a = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    b = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    return (a, b)\n"
        )
        title = f"Fused rowwise softplus symmetric divergence (beta={beta})"
        notes = "Implement numerically stable softplus using tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z))); avoid tl.log1p."
    else:
        use_elu = rng.choice([True, False])
        alpha = round(rng.uniform(0.5, 1.8), 2)
        if use_elu:
            ref_fn_src = (
                "def ref_fn(x: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:\n"
                f"    xf = x.float() + bias.float()\n"
                f"    act = F.elu(xf, alpha={alpha})\n"
                "    return (act * torch.sigmoid(gate.float())).to(x.dtype)\n"
            )
            title = f"Fused bias + ELU(alpha={alpha}) + sigmoid gate"
        else:
            ref_fn_src = (
                "def ref_fn(x: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:\n"
                f"    xf = x.float() + bias.float()\n"
                f"    act = F.softplus(xf, beta={alpha})\n"
                "    return (act * torch.tanh(gate.float())).to(x.dtype)\n"
            )
            title = f"Fused bias + Softplus(beta={alpha}) + tanh gate"
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, D = shape\n"
            "    x = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    gate = torch.randn((M, D), generator=g, device=device, dtype=DTYPE)\n"
            "    bias = torch.randn((D,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
            "    return (x, gate, bias)\n"
        )
        notes = "Fuse all elementwise ops in one pass using tl.exp / tl.log (avoid tl.log1p and ** operator)."
    tail_d = rng.choice([384, 777, 1537, 2305])
    return _build_task(
        task_id=tid,
        split="train",
        archetype="v3_pairwise_stat_or_act",
        difficulty="medium",
        dtype=dtype,
        title=title,
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(32, 256), (256, 1024), (91, tail_d)],
        bench_shape=(4096, 4096),
        notes=notes,
    )


V3_TRAIN_GENERATORS = [
    _gen_v3_3d_channel_pool_norm,
    _gen_v3_rowwise_argmax_select,
    _gen_v3_causal_prefix_scan,
    _gen_v3_pairwise_stat_or_act,
]


def generate_v3_train_tasks(
    *,
    n_new_archetypes: int = 440,
    n_hard_existing: int = 160,
    seed: int = 202812,
    eval_seed: int = 202612,
) -> list[KernelTask]:
    """Generate v3 training tasks across the 4 new general-primitive archetypes + hard existing archetypes,
    strictly verified disjoint from the canonical held-out eval split."""
    _, canonical_eval = generate_benchmark_splits(seed=eval_seed)
    eval_fps = {t.fingerprint for t in canonical_eval}
    rng = random.Random(seed)
    tasks: list[KernelTask] = []
    seen_fps: set[str] = set()

    attempts = 0
    while len(tasks) < n_new_archetypes and attempts < n_new_archetypes * 30:
        gen = V3_TRAIN_GENERATORS[attempts % len(V3_TRAIN_GENERATORS)]
        t = gen(rng, f"train_v3_{len(tasks):04d}")
        attempts += 1
        if t.fingerprint in eval_fps or t.fingerprint in seen_fps:
            continue
        seen_fps.add(t.fingerprint)
        tasks.append(t)

    hard_existing = [
        _gen_qk_norm_rope,
        _gen_softcap_masked_softmax,
        _gen_rowwise_kl_or_ce,
        _gen_block_quant_dequant,
        _gen_weighted_cumsum_or_pool,
        _gen_online_stats_affine,
    ]
    attempts = 0
    target_total = len(tasks) + n_hard_existing
    while len(tasks) < target_total and attempts < n_hard_existing * 30:
        gen = hard_existing[attempts % len(hard_existing)]
        t = gen(rng, f"train_v3_{len(tasks):04d}", "train", False)
        attempts += 1
        if t.fingerprint in eval_fps or t.fingerprint in seen_fps:
            continue
        seen_fps.add(t.fingerprint)
        tasks.append(t)

    verify_zero_overlap(tasks, canonical_eval)
    return tasks


# ---------------------------------------------------------------------------
# Frozen OOD v2 archetypes (eval_ood2). Written on 2026-12-10, after all training
# data was final and before any model was evaluated on them. They test memory
# patterns no training archetype uses: indirect row gathers, scatter-adds into
# segments, and a transpose of the two innermost dimensions.
# ---------------------------------------------------------------------------


def _gen_ood2_embedding_bag(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["sum", "mean"])
    weighted = rng.choice([True, False])
    pad_frac = rng.choice([0.0, 0.1, 0.25])
    out_scale = round(rng.uniform(0.5, 2.0), 2)
    sig = "table: torch.Tensor, idx: torch.Tensor" + (", w: torch.Tensor" if weighted else "")
    lines = [
        f"def ref_fn({sig}) -> torch.Tensor:",
        "    # table [V, D]; idx [B, L] int64, -1 marks a padding slot; one pooled row per bag -> [B, D]",
        "    valid = idx >= 0",
        "    rows = table.float()[idx.clamp(min=0)]",
        "    coef = torch.where(valid, w.float(), 0.0)" if weighted else "    coef = valid.float()",
        "    out = (rows * coef.unsqueeze(-1)).sum(dim=1)",
    ]
    if mode == "mean":
        lines.append("    out = out / valid.sum(dim=1, keepdim=True).clamp(min=1).float()")
    lines.append(f"    return (out * {out_scale}).to(table.dtype)")
    w_gen = "    w = torch.rand((B, L), generator=g, device=device, dtype=DTYPE)\n" if weighted else ""
    ret = "(table, idx, w)" if weighted else "(table, idx)"
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    B, L, V, D = shape\n"
        "    table = torch.randn((V, D), generator=g, device=device, dtype=DTYPE)\n"
        "    idx = torch.randint(0, V, (B, L), generator=g, device=device, dtype=torch.int64)\n"
        f"    pad = torch.rand((B, L), generator=g, device=device) < {pad_frac}\n"
        "    idx = torch.where(pad, torch.full_like(idx, -1), idx)\n"
        f"{w_gen}"
        f"    return {ret}\n"
    )
    tail_d = rng.choice([96, 200, 300])
    return _build_task(
        task_id=tid,
        split="eval_ood2",
        archetype="ood2_embedding_bag",
        difficulty="hard",
        dtype=dtype,
        title=f"Fused {'weighted ' if weighted else ''}embedding-bag {mode} pooling",
        ref_fn_src="\n".join(lines),
        make_inputs_src=make_inputs_src,
        test_shapes=[(16, 8, 1000, 128), (64, 32, 4096, 256), (37, 13, 777, tail_d)],
        bench_shape=(4096, 64, 65536, 256),
        notes="idx is int64 [B, L]; an entry of -1 is padding: it adds nothing and is not counted by a mean. Output is [B, D] in table dtype.",
    )


def _gen_ood2_segment_reduce(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["sum", "mean"])
    weighted = rng.choice([True, False])
    sorted_ids = rng.choice([True, False])
    n_seg = rng.choice([37, 64, 100, 257])
    sig = "values: torch.Tensor, seg_ids: torch.Tensor" + (", row_w: torch.Tensor" if weighted else "")
    lines = [
        f"def ref_fn({sig}) -> torch.Tensor:",
        f"    # values [N, D]; seg_ids [N] int64 in [0, {n_seg}){' sorted ascending' if sorted_ids else ''}; per-segment {mode} -> [{n_seg}, D] float32",
        "    v = values.float()",
    ]
    if weighted:
        lines.append("    v = v * row_w.float().unsqueeze(-1)")
    lines.append(f"    out = torch.zeros(({n_seg}, v.shape[1]), device=v.device, dtype=torch.float32).index_add_(0, seg_ids, v)")
    if mode == "mean":
        lines.append(f"    counts = torch.bincount(seg_ids, minlength={n_seg}).clamp(min=1).to(torch.float32)")
        lines.append("    out = out / counts.unsqueeze(-1)")
    lines.append("    return out")
    sort_line = "    seg_ids = torch.sort(seg_ids).values\n" if sorted_ids else ""
    w_gen = "    row_w = torch.rand((N,), generator=g, device=device, dtype=DTYPE)\n" if weighted else ""
    ret = "(values, seg_ids, row_w)" if weighted else "(values, seg_ids)"
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    N, D = shape\n"
        "    values = torch.randn((N, D), generator=g, device=device, dtype=DTYPE)\n"
        f"    seg_ids = torch.randint(0, {n_seg}, (N,), generator=g, device=device, dtype=torch.int64)\n"
        f"{sort_line}"
        f"{w_gen}"
        f"    return {ret}\n"
    )
    tail_d = rng.choice([96, 130, 200])
    return _build_task(
        task_id=tid,
        split="eval_ood2",
        archetype="ood2_segment_reduce",
        difficulty="hard",
        dtype=dtype,
        title=f"Segment {mode} reduction ({n_seg} segments{', sorted ids' if sorted_ids else ''})",
        ref_fn_src="\n".join(lines),
        make_inputs_src=make_inputs_src,
        test_shapes=[(256, 64), (4096, 256), (1031, tail_d)],
        bench_shape=(262144, 256),
        notes=f"seg_ids is int64 [N] with values in [0, {n_seg}). Segments that receive no row are 0. Return a new float32 tensor [{n_seg}, D].",
    )


def _gen_ood2_transpose_epilogue(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    act = rng.choice(["none", "silu", "gelu_tanh", "relu"])
    has_res = rng.choice([True, False])
    gain = round(rng.uniform(0.5, 2.0), 2)
    res_alpha = round(rng.uniform(0.5, 1.5), 2)
    sig = "x: torch.Tensor, col_scale: torch.Tensor, row_shift: torch.Tensor" + (", residual: torch.Tensor" if has_res else "")
    lines = [
        f"def ref_fn({sig}) -> torch.Tensor:",
        "    # x [B, M, N] -> out [B, N, M]: the two innermost dims are swapped, output contiguous",
        f"    y = x.float() * (col_scale.float().view(1, 1, -1) * {gain}) + row_shift.float().view(1, -1, 1)",
    ]
    if act != "none":
        lines.append(f"    y = {_act_expr(act, 'y')}")
    lines.append("    y = y.transpose(1, 2)")
    if has_res:
        lines.append(f"    y = y + residual.float() * {res_alpha}")
    lines.append("    return y.contiguous().to(x.dtype)")
    res_gen = "    residual = torch.randn((B, N, M), generator=g, device=device, dtype=DTYPE) * 0.5\n" if has_res else ""
    ret = "(x, col_scale, row_shift, residual)" if has_res else "(x, col_scale, row_shift)"
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    B, M, N = shape\n"
        "    x = torch.randn((B, M, N), generator=g, device=device, dtype=DTYPE)\n"
        "    col_scale = torch.randn((N,), generator=g, device=device, dtype=DTYPE) * 0.2 + 1.0\n"
        "    row_shift = torch.randn((M,), generator=g, device=device, dtype=DTYPE) * 0.1\n"
        f"{res_gen}"
        f"    return {ret}\n"
    )
    return _build_task(
        task_id=tid,
        split="eval_ood2",
        archetype="ood2_transpose_epilogue",
        difficulty="medium",
        dtype=dtype,
        title=f"Fused scale/shift + {act} + last-two-dims transpose{' + residual' if has_res else ''}",
        ref_fn_src="\n".join(lines),
        make_inputs_src=make_inputs_src,
        test_shapes=[(2, 64, 128), (4, 512, 768), (3, rng.choice([129, 200]), rng.choice([257, 333]))],
        bench_shape=(8, 2048, 2048),
        notes="x is [B, M, N]; col_scale is [N], row_shift is [M]; residual (if present) is already [B, N, M]. Return a contiguous [B, N, M] tensor in x.dtype.",
    )


OOD2_GENERATORS = [
    _gen_ood2_embedding_bag,
    _gen_ood2_segment_reduce,
    _gen_ood2_transpose_epilogue,
]

# ---------------------------------------------------------------------------
# Frozen OOD v3 archetypes (eval_ood3). Written on 2026-12-12, after eval_ood2 was demoted to a selection
# set and before any model was evaluated on them. Each uses a pattern no training archetype, old eval_ood
# or eval_ood2 archetype uses: a reduction over the whole tensor (across programs) to a scalar, a 2D
# neighbourhood stencil with halo handling, and int4 bit packing/unpacking checked bit-exactly.
# ---------------------------------------------------------------------------


def _gen_ood3_global_reduce(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["global_l2_rescale", "mean_abs_pow", "global_absmax_sum"])
    if mode == "global_l2_rescale":
        eps = rng.choice([1e-6, 1e-8])
        scale = round(rng.uniform(0.5, 4.0), 2)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor) -> torch.Tensor:\n"
            "    # Divide every element by the L2 norm of the WHOLE tensor (all elements), then scale\n"
            "    xf = x.float()\n"
            f"    norm = torch.sqrt((xf * xf).sum() + {eps})\n"
            f"    return (xf / norm * {scale}).to(x.dtype)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    return (torch.randn(shape, generator=g, device=device, dtype=DTYPE),)\n"
        )
        title = f"Whole-tensor L2 normalization (scale={scale})"
        notes = "The norm runs over every element of x, not per row. Output has x's shape and dtype."
    elif mode == "mean_abs_pow":
        p = rng.choice([1, 2, 3])
        w = round(rng.uniform(0.5, 2.0), 2)
        ref_fn_src = (
            "def ref_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
            f"    # Scalar loss: mean over ALL elements of |a - b|^{p}, times {w}\n"
            f"    d = (a.float() - b.float()).abs().pow({p})\n"
            f"    return (d.mean() * {w}).to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    a = torch.randn(shape, generator=g, device=device, dtype=DTYPE)\n"
            "    b = torch.randn(shape, generator=g, device=device, dtype=DTYPE)\n"
            "    return (a, b)\n"
        )
        title = f"Scalar mean |a-b|^{p} loss over the whole tensor"
        notes = "Return a 0-dim float32 tensor (shape torch.Size([])). The mean runs over every element."
    else:
        shift = round(rng.uniform(-0.5, 0.5), 2)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor):\n"
            f"    # Over the WHOLE tensor: (max |x - {shift}|, sum of x) as two 0-dim float32 tensors\n"
            "    xf = x.float()\n"
            f"    return (xf - {shift}).abs().max().to(torch.float32), xf.sum().to(torch.float32)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    return (torch.randn(shape, generator=g, device=device, dtype=DTYPE),)\n"
        )
        title = f"Whole-tensor abs-max (shift={shift}) and sum"
        notes = "Return (absmax, total), each a 0-dim float32 tensor (shape torch.Size([])), over every element."
    return _build_task(
        task_id=tid,
        split="eval_ood3",
        archetype="ood3_global_reduce",
        difficulty="hard",
        dtype=dtype,
        title=title,
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(64, 256), (1000, 1000), (777, 333)],
        bench_shape=(8192, 8192),
        notes=notes + " Inputs are 2D [M, N] and may be large; use many programs.",
    )


def _gen_ood3_stencil2d(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    points = rng.choice([5, 9])
    pad = rng.choice(["constant", "replicate"])
    c0 = round(rng.uniform(-4.0, 1.0), 2)
    c1 = round(rng.uniform(0.1, 1.0), 2)
    c2 = round(rng.uniform(0.05, 0.5), 2)
    lines = [
        "def ref_fn(x: torch.Tensor) -> torch.Tensor:",
        f"    # {points}-point 2D stencil over the last two dims of x [B, H, W], {'zero' if pad == 'constant' else 'edge-replicate'} padding",
        f"    xp = F.pad(x.float(), (1, 1, 1, 1), mode='{pad}')",
        "    c = xp[:, 1:-1, 1:-1]",
        "    nsew = xp[:, :-2, 1:-1] + xp[:, 2:, 1:-1] + xp[:, 1:-1, :-2] + xp[:, 1:-1, 2:]",
        f"    y = {c0} * c + {c1} * nsew",
    ]
    if points == 9:
        lines.append("    diag = xp[:, :-2, :-2] + xp[:, :-2, 2:] + xp[:, 2:, :-2] + xp[:, 2:, 2:]")
        lines.append(f"    y = y + {c2} * diag")
    lines.append("    return y.to(x.dtype)")
    make_inputs_src = (
        "def make_inputs(shape, device, seed=0):\n"
        "    g = torch.Generator(device=device).manual_seed(seed)\n"
        "    return (torch.randn(shape, generator=g, device=device, dtype=DTYPE),)\n"
    )
    return _build_task(
        task_id=tid,
        split="eval_ood3",
        archetype="ood3_stencil2d",
        difficulty="hard",
        dtype=dtype,
        title=f"{points}-point 2D stencil with {'zero' if pad == 'constant' else 'replicate'} padding",
        ref_fn_src="\n".join(lines),
        make_inputs_src=make_inputs_src,
        test_shapes=[(2, 32, 32), (4, 256, 256), (3, 77, 131)],
        bench_shape=(16, 1024, 1024),
        notes="x is [B, H, W]; output has the same shape and dtype. Neighbours outside the H x W grid follow the padding mode.",
    )


def _gen_ood3_int4_pack(rng: random.Random, tid: str) -> KernelTask:
    dtype = rng.choice(["bfloat16", "float32"])
    mode = rng.choice(["pack_sym", "pack_asym", "unpack_sym", "unpack_asym"])
    gain = round(rng.uniform(0.5, 2.0), 2)
    if mode.startswith("pack"):
        lo, hi, zp = (-8, 7, 0) if mode == "pack_sym" else (0, 15, 8)
        ref_fn_src = (
            "def ref_fn(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:\n"
            f"    # Quantize x [M, N] to 4 bits with per-row scale [M] ({'signed, two-complement nibbles' if zp == 0 else 'unsigned, zero point 8'}),\n"
            "    # then pack two values per byte: even column in the low nibble, odd column in the high nibble -> [M, N // 2] uint8\n"
            f"    q = torch.round(x.float() * {gain} / scale.float().unsqueeze(1)) + {zp}\n"
            f"    q = q.clamp({lo}, {hi}).to(torch.int32) & 15\n"
            "    return (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, N = shape\n"
            "    scale = torch.rand((M,), generator=g, device=device, dtype=torch.float32) * 0.5 + 0.05\n"
            f"    k = torch.randint({lo - zp - 1}, {hi - zp + 2}, (M, N), generator=g, device=device).float()\n"
            "    u = (torch.rand((M, N), generator=g, device=device) - 0.5) * 0.6\n"
            f"    x = ((k + u) * scale.unsqueeze(1) / {gain}).to(DTYPE)\n"
            "    return (x, scale)\n"
        )
        title = f"Per-row int4 quantize + pack two nibbles per byte ({mode})"
        notes = "N is even. Return a new uint8 tensor [M, N // 2]; it is compared bit-exactly."
    else:
        zp = 0 if mode == "unpack_sym" else 8
        signed = "    v = torch.where(v > 7, v - 16, v)\n" if zp == 0 else "    v = v - 8\n"
        ref_fn_src = (
            "def ref_fn(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:\n"
            f"    # packed [M, K] uint8 holds two 4-bit values per byte (low nibble = even column); {'signed two-complement' if zp == 0 else 'unsigned with zero point 8'}\n"
            "    p = packed.to(torch.int32)\n"
            "    v = torch.stack((p & 15, p >> 4), dim=-1).flatten(1)\n"
            f"{signed}"
            f"    return (v.float() * scale.float().unsqueeze(1) * {gain}).to(DTYPE)\n"
        )
        make_inputs_src = (
            "def make_inputs(shape, device, seed=0):\n"
            "    g = torch.Generator(device=device).manual_seed(seed)\n"
            "    M, N = shape\n"
            "    packed = torch.randint(0, 256, (M, N // 2), generator=g, device=device).to(torch.uint8)\n"
            "    scale = torch.rand((M,), generator=g, device=device, dtype=torch.float32) * 0.5 + 0.05\n"
            "    return (packed, scale)\n"
        )
        title = f"Unpack int4 nibbles + per-row dequantize ({mode})"
        notes = f"Output is [M, 2 * K] in torch.{dtype} (DTYPE). The byte at column j holds output columns 2j (low nibble) and 2j+1 (high nibble)."
    return _build_task(
        task_id=tid,
        split="eval_ood3",
        archetype="ood3_int4_pack",
        difficulty="hard",
        dtype=dtype,
        title=title,
        ref_fn_src=ref_fn_src,
        make_inputs_src=make_inputs_src,
        test_shapes=[(64, 128), (512, 1024), (77, 258)],
        bench_shape=(8192, 8192),
        notes=notes,
    )


OOD3_GENERATORS = [
    _gen_ood3_global_reduce,
    _gen_ood3_stencil2d,
    _gen_ood3_int4_pack,
]

CANONICAL_TASK_SEED = 202612
# The eval_ood2 seed follows the task seed, so a fresh --task-seed also gives fresh eval_ood2 items.
OOD2_SEED_OFFSET = 20_261_210 - CANONICAL_TASK_SEED
OOD3_SEED_OFFSET = 20_261_212 - CANONICAL_TASK_SEED
DEV_SEED = 20_261_211


def _fill(
    gens: list[Any],
    make: Any,
    n: int,
    exclude: set[str],
) -> list[KernelTask]:
    """Draw n tasks round-robin over `gens` (balanced per generator), redrawing any fingerprint in `exclude`."""
    out: list[KernelTask] = []
    for i in range(n):
        gen = gens[i % len(gens)]
        for _ in range(50):
            t = make(gen, i)
            if t.fingerprint not in exclude:
                break
        else:
            raise RuntimeError(f"{gen.__name__}: no unseen fingerprint in 50 draws")
        exclude.add(t.fingerprint)
        out.append(t)
    return out


def generate_ood2_tasks(
    *, seed: int = CANONICAL_TASK_SEED + OOD2_SEED_OFFSET, n_per_archetype: int = 16, exclude_fps: frozenset[str] = frozenset()
) -> list[KernelTask]:
    rng = random.Random(seed)
    return _fill(OOD2_GENERATORS, lambda g, i: g(rng, f"eval_ood2_{i:03d}"), n_per_archetype * len(OOD2_GENERATORS), set(exclude_fps))


def _eval_splits(task_seed: int, exclude_fps: frozenset[str]) -> dict[str, list[KernelTask]]:
    _, eval_tasks = generate_benchmark_splits(seed=task_seed, exclude_fps=exclude_fps)
    taken = frozenset(exclude_fps | {t.fingerprint for t in eval_tasks})
    ood2 = generate_ood2_tasks(seed=task_seed + OOD2_SEED_OFFSET, exclude_fps=taken)
    taken = frozenset(taken | {t.fingerprint for t in ood2})
    return {
        "eval_id": [t for t in eval_tasks if t.split == "eval_id"],
        "eval_ood": [t for t in eval_tasks if t.split == "eval_ood"],
        "eval_ood2": ood2,
        "eval_ood3": generate_ood3_tasks(seed=task_seed + OOD3_SEED_OFFSET, exclude_fps=taken),
    }


def generate_ood3_tasks(
    *, seed: int = CANONICAL_TASK_SEED + OOD3_SEED_OFFSET, n_per_archetype: int = 16, exclude_fps: frozenset[str] = frozenset()
) -> list[KernelTask]:
    rng = random.Random(seed)
    return _fill(OOD3_GENERATORS, lambda g, i: g(rng, f"eval_ood3_{i:03d}"), n_per_archetype * len(OOD3_GENERATORS), set(exclude_fps))


def generate_dev_tasks(
    *, seed: int = DEV_SEED, n_per_archetype: int = 5, exclude_fps: frozenset[str] = frozenset()
) -> list[KernelTask]:
    """Model-selection split, never reported as a result: dev_id (65) + the canonical eval_ood (30).

    dev_id draws the 13 original archetypes, which every candidate trained on, with their held-out
    (eval_mode) parameters: the distribution of eval_id. The 4 v3 archetypes are left out: they have no
    held-out parameters, so their items repeat v3 training templates and would favour the v3 candidates.
    eval_ood informed the v3 data design, so it is no longer a test; it is the generalization signal of the
    selection. `exclude_fps` should hold every training fingerprint.
    """
    splits = _eval_splits(CANONICAL_TASK_SEED, exclude_fps)
    taken = set(exclude_fps) | {t.fingerprint for ts in splits.values() for t in ts}
    rng = random.Random(seed)
    dev_id = _fill(
        TRAIN_GENERATORS,
        lambda g, i: g(rng, f"dev_id_{i:03d}", "dev_id", True),
        n_per_archetype * len(TRAIN_GENERATORS),
        taken,
    )
    return dev_id + splits["eval_ood"]


def generate_test_tasks(
    *, task_seed: int = CANONICAL_TASK_SEED, exclude_fps: frozenset[str] = frozenset()
) -> list[KernelTask]:
    """The test suite: eval_ood3 (48, the holdout of preregistration v3), eval_ood2 (48, a selection set since
    v3) and eval_id (30, in-distribution: near-duplicate of training). Pick one with `--splits`.

    The canonical task seed reproduces the frozen items. Any other seed draws fresh items from the same
    generators; `exclude_fps` (the training fingerprints) keeps them out of the training set.
    """
    splits = _eval_splits(task_seed, exclude_fps)
    return splits["eval_ood3"] + splits["eval_ood2"] + splits["eval_id"]


def generate_benchmark_splits(
    *,
    n_train: int = 1200,
    n_eval_id: int = 30,
    n_eval_ood: int = 30,
    seed: int = 202612,
    exclude_fps: frozenset[str] = frozenset(),
) -> tuple[list[KernelTask], list[KernelTask]]:
    """Generate strictly disjoint (train_tasks, eval_tasks) where eval = eval_id + eval_ood."""
    # Generate eval FIRST so train can strictly exclude every eval fingerprint.
    eval_rng = random.Random(seed + 99991)
    eval_tasks: list[KernelTask] = []
    eval_fps: set[str] = set()

    # 30 eval_id tasks from disjoint eval_mode parameterizations across the 13 training archetypes
    idx = 0
    while len(eval_tasks) < n_eval_id:
        gen = TRAIN_GENERATORS[idx % len(TRAIN_GENERATORS)]
        t = gen(eval_rng, f"eval_id_{len(eval_tasks):03d}", "eval_id", True)
        idx += 1
        if t.fingerprint in eval_fps or t.fingerprint in exclude_fps:
            continue
        eval_fps.add(t.fingerprint)
        eval_tasks.append(t)

    # 30 eval_ood tasks from 6 completely unseen archetypes
    idx = 0
    while len(eval_tasks) < n_eval_id + n_eval_ood:
        gen = OOD_GENERATORS[idx % len(OOD_GENERATORS)]
        t = gen(eval_rng, f"eval_ood_{len(eval_tasks) - n_eval_id:03d}")
        idx += 1
        if t.fingerprint in eval_fps or t.fingerprint in exclude_fps:
            continue
        eval_fps.add(t.fingerprint)
        eval_tasks.append(t)

    # Generate train tasks strictly disjoint from eval_fps and deduplicated within train
    train_rng = random.Random(seed)
    train_tasks: list[KernelTask] = []
    train_fps: set[str] = set()
    attempts = 0
    max_attempts = n_train * 30
    while len(train_tasks) < n_train and attempts < max_attempts:
        gen = TRAIN_GENERATORS[attempts % len(TRAIN_GENERATORS)]
        t = gen(train_rng, f"train_{len(train_tasks):04d}", "train", False)
        attempts += 1
        if t.fingerprint in eval_fps or t.fingerprint in train_fps:
            continue
        train_fps.add(t.fingerprint)
        train_tasks.append(t)

    verify_zero_overlap(train_tasks, eval_tasks)
    return train_tasks, eval_tasks


def verify_zero_overlap(train_tasks: list[KernelTask], eval_tasks: list[KernelTask]) -> None:
    """Assert zero exact prompt, reference-code, or fingerprint overlap between train and eval."""
    train_fps = {t.fingerprint for t in train_tasks}
    eval_fps = {t.fingerprint for t in eval_tasks}
    if train_fps & eval_fps:
        raise AssertionError(f"Train/eval fingerprint overlap: {len(train_fps & eval_fps)}")
    train_prompts = {t.prompt for t in train_tasks}
    eval_prompts = {t.prompt for t in eval_tasks}
    if train_prompts & eval_prompts:
        raise AssertionError(f"Train/eval prompt overlap: {len(train_prompts & eval_prompts)}")
    ood_archs = {t.archetype for t in eval_tasks if t.split == "eval_ood"}
    train_archs = {t.archetype for t in train_tasks}
    if ood_archs & train_archs:
        raise AssertionError(f"OOD archetype leaked into train: {ood_archs & train_archs}")


def save_tasks_jsonl(tasks: list[KernelTask], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict()) + "\n")


def load_tasks_jsonl(path: str | Path) -> list[KernelTask]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [KernelTask.from_dict(json.loads(line)) for line in f if line.strip()]


if __name__ == "__main__":
    train, ev = generate_benchmark_splits()
    print(f"Generated train={len(train)}, eval={len(ev)} (eval_id={sum(t.split=='eval_id' for t in ev)}, eval_ood={sum(t.split=='eval_ood' for t in ev)})")
    print("Zero-overlap verification PASSED.")
