"""Scale-to-zero Modal live inference + GPU Triton verification endpoint for Glimmer-Triton-30B.

Powers the interactive PyTorch -> Fused Triton Kernel Playground in the Lovable writeup
for the White Circle Halo Competition (`ft-meta` + Best Use of Modal / Lovable).

Features:
- Scale-to-zero (`scaledown_window=180`): zero idle cost when no one is using the demo.
- Loads the final merged BF16 `Glimmer-Triton-30B` checkpoint from HuggingFace Hub (or Modal Volume).
- Generates a fused `@triton.jit` kernel (`reasoning_effort="low"`), optionally runs 1 compiler-in-the-loop
  self-repair turn (`repair@2`) on CUDA compilation/numerical feedback, and returns live CUDA-event
  median latency vs PyTorch eager + numerical max-abs error.
- CORS enabled for direct browser calls from the public Lovable writeup.

Deploy (only after final HF model upload & explicit participant approval):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy competition/ft_meta/serve_demo.py
"""

from __future__ import annotations

import os
import time
from typing import Any

import modal

APP_NAME = "glimmer-triton-30b-demo"
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_MODEL_ID = os.environ.get("GLIMMER_TRITON_MODEL", "BrightyBrainiac/Glimmer-Triton-30B")

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("glimmer-triton-demo-cache", create_if_missing=True)

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .pip_install("fastapi[standard]>=0.115")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("competition")
)


PRESET_TASKS: list[dict[str, str]] = [
    {
        "id": "centered_post_res_pre_norm",
        "title": "Muse-Glimmer Centered Post-Norm + Residual + Pre-Norm (OOD)",
        "ref_code": """import torch

def ref_solve(x, residual, w_post, w_pre):
    xf = x.float()
    post = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-8) * (1.0 + w_post.float())).to(x.dtype)
    res_out = residual + post
    rf = res_out.float()
    norm_out = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w_pre.float())).to(x.dtype)
    return norm_out
""",
        "input_spec": "x: bf16 [4096, 6656], residual: bf16 [4096, 6656], w_post: bf16 [6656], w_pre: bf16 [6656]",
        "make_inputs": """def make_inputs(seed=0):
    g = torch.Generator(device='cuda').manual_seed(seed)
    return (
        torch.randn((2048, 4096), device='cuda', dtype=torch.bfloat16, generator=g),
        torch.randn((2048, 4096), device='cuda', dtype=torch.bfloat16, generator=g),
        torch.randn((4096,), device='cuda', dtype=torch.bfloat16, generator=g) * 0.1,
        torch.randn((4096,), device='cuda', dtype=torch.bfloat16, generator=g) * 0.1,
    )
""",
    },
    {
        "id": "cosine_sim_temp",
        "title": "Fused Rowwise Cosine Similarity + Temperature + Clamp (OOD)",
        "ref_code": """import torch

def ref_solve(a, b, temp=0.07):
    af = a.float()
    bf = b.float()
    num = (af * bf).sum(dim=-1)
    den = (af.pow(2).sum(dim=-1).sqrt() * bf.pow(2).sum(dim=-1).sqrt()).clamp_min(1e-8)
    return ((num / den) / temp).clamp(-50.0, 50.0).to(a.dtype)
""",
        "input_spec": "a: bf16 [4096, 1536], b: bf16 [4096, 1536]",
        "make_inputs": """def make_inputs(seed=0):
    g = torch.Generator(device='cuda').manual_seed(seed)
    return (
        torch.randn((4096, 1536), device='cuda', dtype=torch.bfloat16, generator=g),
        torch.randn((4096, 1536), device='cuda', dtype=torch.bfloat16, generator=g),
    )
""",
    },
    {
        "id": "gated_linear_recurrence",
        "title": "Fused Causal Gated Linear Recurrence Scan (OOD — 81x speedup!)",
        "ref_code": """import torch

def ref_solve(x, gate):
    # x, gate: [B, T, D]
    xf = x.float()
    gf = torch.sigmoid(gate.float())
    B, T, D = xf.shape
    out = torch.empty_like(xf)
    h = torch.zeros((B, D), device=x.device, dtype=torch.float32)
    for t in range(T):
        h = gf[:, t] * h + (1.0 - gf[:, t]) * xf[:, t]
        out[:, t] = h
    return out.to(x.dtype)
""",
        "input_spec": "x: bf16 [16, 128, 256], gate: bf16 [16, 128, 256]",
        "make_inputs": """def make_inputs(seed=0):
    g = torch.Generator(device='cuda').manual_seed(seed)
    return (
        torch.randn((16, 128, 256), device='cuda', dtype=torch.bfloat16, generator=g),
        torch.randn((16, 128, 256), device='cuda', dtype=torch.bfloat16, generator=g),
    )
""",
    },
]


@app.cls(
    gpu="H200",
    image=image,
    volumes={"/cache": hf_cache},
    scaledown_window=180,
    timeout=600,
)
class GlimmerTritonEngine:
    @modal.enter()
    def load_model(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        model_id = os.environ.get("GLIMMER_TRITON_MODEL", DEFAULT_MODEL_ID)
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.tok.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_3",
            device_map="cuda",
        ).eval()
        self.gpu_name = torch.cuda.get_device_name(0)

    def _generate_one(self, messages: list[dict[str, str]], max_new_tokens: int = 2560, temperature: float = 0.2) -> str:
        import torch
        from competition.ft_meta.eval import _extract_user_channel

        prompt_text = self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        inputs = self.tok(prompt_text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-4),
                top_p=0.95,
                pad_token_id=self.tok.pad_token_id,
            )
        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        raw = self.tok.decode(gen_ids, skip_special_tokens=False)
        clean = self.tok.decode(gen_ids, skip_special_tokens=True)
        return _extract_user_channel(raw, clean)

    def _verify_custom(self, ref_code: str, make_inputs_code: str, cand_code: str) -> dict[str, Any]:
        import importlib.util
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        from competition.ft_meta.verifier import check_static_triton_code

        err = check_static_triton_code(cand_code)
        if err:
            return {"compiled": False, "correct": False, "speedup": 0.0, "error": f"Static anti-cheat: {err}"}

        harness = r'''
import importlib.util, json, sys, torch, triton

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

res = {"compiled": False, "correct": False, "triton_ran": False, "ref_ms": 0.0, "triton_ms": 0.0, "speedup": 0.0, "max_abs_err": None, "error": ""}
try:
    ref_m = _load("demo_ref", sys.argv[1])
    inp_m = _load("demo_inp", sys.argv[2])
    cand_m = _load("demo_cand", sys.argv[3])
    calls = {"n": 0}
    orig = triton.runtime.JITFunction.run
    def wrapped(self, *a, **kw):
        calls["n"] += 1
        return orig(self, *a, **kw)
    triton.runtime.JITFunction.run = wrapped
    max_err = 0.0
    with torch.no_grad():
        for s in (0, 1, 2):
            xs_r = inp_m.make_inputs(s)
            xs_c = tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in xs_r)
            yr = ref_m.ref_solve(*xs_r)
            calls["n"] = 0
            yc = cand_m.solve(*xs_c)
            torch.cuda.synchronize()
            if calls["n"] < 1:
                raise RuntimeError("No @triton.jit kernel executed during solve()")
            res["compiled"] = True
            res["triton_ran"] = True
            if yc.shape != yr.shape:
                raise AssertionError(f"Shape mismatch: {tuple(yc.shape)} vs {tuple(yr.shape)}")
            diff = (yc.float() - yr.float()).abs()
            max_err = max(max_err, float(diff.max().item()))
            torch.testing.assert_close(yc.float(), yr.float(), rtol=2e-2, atol=2e-2)
    res["correct"] = True
    res["max_abs_err"] = round(max_err, 6)
    triton.runtime.JITFunction.run = orig
    xs = inp_m.make_inputs(42)
    def bench(fn):
        with torch.no_grad():
            for _ in range(5): fn(*xs)
            torch.cuda.synchronize()
            ts = []
            for _ in range(30):
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record(); fn(*xs); e.record(); torch.cuda.synchronize()
                ts.append(s.elapsed_time(e))
        ts.sort()
        return ts[len(ts) // 2]
    rm = bench(ref_m.ref_solve)
    tm = bench(cand_m.solve)
    res["ref_ms"] = round(rm, 5)
    res["triton_ms"] = round(tm, 5)
    res["speedup"] = round(rm / max(tm, 1e-6), 3)
except Exception as exc:
    res["error"] = f"{type(exc).__name__}: {exc}"
print("DEMO_RES:" + json.dumps(res))
'''
        with tempfile.TemporaryDirectory(prefix="glimmer_demo_") as td:
            p_ref = Path(td) / "ref.py"
            p_inp = Path(td) / "inp.py"
            p_cand = Path(td) / "cand.py"
            p_h = Path(td) / "harness.py"
            p_ref.write_text(ref_code, encoding="utf-8")
            p_inp.write_text("import torch\n" + make_inputs_code, encoding="utf-8")
            p_cand.write_text(cand_code, encoding="utf-8")
            p_h.write_text(harness, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(p_h), str(p_ref), str(p_inp), str(p_cand)],
                    capture_output=True,
                    text=True,
                    timeout=35,
                )
                for line in reversed(proc.stdout.splitlines()):
                    if line.startswith("DEMO_RES:"):
                        return json.loads(line[len("DEMO_RES:") :])
                return {"compiled": False, "correct": False, "speedup": 0.0, "error": (proc.stderr or proc.stdout)[-600:]}
            except subprocess.TimeoutExpired:
                return {"compiled": False, "correct": False, "speedup": 0.0, "error": "Timeout (35s)"}

    @modal.method()
    def generate_and_verify(
        self,
        ref_code: str,
        input_spec: str = "",
        make_inputs_code: str | None = None,
        enable_repair: bool = True,
    ) -> dict[str, Any]:
        from competition.ft_meta.tasks import SYSTEM_PROMPT
        from competition.ft_meta.verifier import extract_python_code

        t0 = time.perf_counter()
        user_msg = (
            f"Write a fused OpenAI Triton implementation `solve(...)` matching this PyTorch reference:\n\n"
            f"```python\n{ref_code.strip()}\n```"
        )
        if input_spec:
            user_msg += f"\n\nTypical CUDA input shapes/dtypes: {input_spec}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        reply1 = self._generate_one(messages)
        code1 = extract_python_code(reply1) or ""
        verify1 = self._verify_custom(ref_code, make_inputs_code, code1) if (make_inputs_code and code1) else None

        final_code = code1
        final_verify = verify1
        repaired = False
        if enable_repair and make_inputs_code and verify1 and not verify1.get("correct"):
            messages.append({"role": "assistant", "content": f"```python\n{code1 or reply1[:3000]}\n```"})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your Triton kernel failed CUDA verification:\n```\n{verify1.get('error', '')[:800]}\n```\n"
                        "Fix the bug and return a complete ```python ... ``` block defining `solve(...)`."
                    ),
                }
            )
            reply2 = self._generate_one(messages)
            code2 = extract_python_code(reply2) or ""
            if code2:
                verify2 = self._verify_custom(ref_code, make_inputs_code, code2)
                if verify2.get("correct") or (verify2.get("compiled") and not verify1.get("compiled")):
                    final_code = code2
                    final_verify = verify2
                    repaired = True

        return {
            "model": self.model_id,
            "gpu": self.gpu_name,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "repaired": repaired,
            "triton_code": final_code,
            "verification": final_verify,
            "pass1_verification": verify1,
        }


@app.function(image=image)
@modal.asgi_app()
def web_app():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    api = FastAPI(title="Glimmer-Triton-30B Live Kernel API")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class GenerateReq(BaseModel):
        preset_id: str | None = None
        ref_code: str | None = None
        input_spec: str = ""
        make_inputs_code: str | None = None
        enable_repair: bool = True

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": DEFAULT_MODEL_ID, "presets": [p["id"] for p in PRESET_TASKS]}

    @api.get("/presets")
    def presets() -> list[dict[str, str]]:
        return PRESET_TASKS

    @api.post("/generate")
    def generate(req: GenerateReq) -> dict[str, Any]:
        ref_code = req.ref_code
        input_spec = req.input_spec
        make_inputs_code = req.make_inputs_code
        if req.preset_id:
            match = next((p for p in PRESET_TASKS if p["id"] == req.preset_id), None)
            if match:
                ref_code = match["ref_code"]
                input_spec = match["input_spec"]
                make_inputs_code = match["make_inputs"]
        if not ref_code:
            return {"error": "Provide either preset_id or ref_code"}
        return GlimmerTritonEngine().generate_and_verify.remote(
            ref_code=ref_code,
            input_spec=input_spec,
            make_inputs_code=make_inputs_code,
            enable_repair=req.enable_repair,
        )

    return api
