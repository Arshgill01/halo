"""Deterministic GPU execution, anti-cheat, numerical accuracy, and CUDA-event speedup verifier
for PyTorch -> Fused Triton kernels (GlimmerKernelBench)."""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from competition.ft_meta.tasks import KernelTask

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclasses.dataclass
class VerifyResult:
    task_id: str
    compiled: bool
    correct: bool
    speedup: float
    ref_ms: float
    triton_ms: float
    reward: float
    error: str = ""
    max_abs_diff: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def extract_python_code(text: str) -> str:
    """Extract the last fenced Python code block (or raw text if no fences)."""
    matches = CODE_BLOCK_RE.findall(text)
    if matches:
        # Prefer the last block containing def triton_fn, else the last block overall.
        for block in reversed(matches):
            if "def triton_fn" in block and "triton.jit" in block:
                return block.strip()
        return matches[-1].strip()
    return text.strip()


def check_triton_ast_anti_cheat(code: str) -> str | None:
    """Return an error string if the candidate fails static anti-cheat requirements, else None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    has_triton_fn = False
    has_jit_kernel = False
    has_tl_load = False
    has_tl_store = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name == "triton_fn":
                has_triton_fn = True
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src or dec_src == "jit":
                    has_jit_kernel = True
        elif isinstance(node, ast.Attribute):
            if node.attr == "load":
                has_tl_load = True
            elif node.attr == "store":
                has_tl_store = True
        elif isinstance(node, ast.ImportFrom) and node.module and "reference" in node.module:
            return "Disallowed import from reference module"
        elif isinstance(node, ast.Call):
            fn_src = ast.unparse(node.func)
            if fn_src in ("ref_fn", "eval", "exec", "__import__"):
                return f"Disallowed call: {fn_src}"

    if not has_triton_fn:
        return "Missing required entrypoint `def triton_fn(...)`"
    if not has_jit_kernel:
        return "Missing `@triton.jit` kernel definition"
    if not (has_tl_load and has_tl_store):
        return "Triton kernel must perform both `tl.load` and `tl.store`"
    return None


def compute_reward(*, compiled: bool, correct: bool, speedup: float) -> float:
    """Deterministic shaped execution + speedup reward in [0.0, 1.0] for Offline GRPO."""
    if not compiled:
        return 0.0
    if not correct:
        return 0.15
    # Numerically exact across all 3 shapes -> base 0.60, plus up to +0.40 for beating PyTorch eager (saturates ~2.83x).
    bonus = 0.0
    if speedup > 1.0 and math.isfinite(speedup):
        bonus = 0.40 * min(1.0, max(0.0, math.log2(speedup) / 1.5))
    return round(0.60 + bonus, 6)


_RUNNER_SCRIPT = r'''
import importlib.util
import json
import sys
import traceback
import torch
import triton

ref_path, cand_path, rtol_s, atol_s, bench_iters_s = sys.argv[1:6]
rtol = float(rtol_s)
atol = float(atol_s)
bench_iters = int(bench_iters_s)

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def as_tuple(out):
    return out if isinstance(out, (tuple, list)) else (out,)

result = {
    "compiled": False,
    "correct": False,
    "speedup": 0.0,
    "ref_ms": 0.0,
    "triton_ms": 0.0,
    "error": "",
    "max_abs_diff": None,
}

try:
    ref_mod = load_mod("ref_mod", ref_path)
    cand_mod = load_mod("cand_mod", cand_path)
    if not hasattr(cand_mod, "triton_fn"):
        raise RuntimeError("Candidate module has no `triton_fn`")

    # Track that at least one Triton JIT kernel is actually invoked during triton_fn
    jit_calls = [0]
    orig_jit_run = triton.runtime.JITFunction.run
    def tracked_run(self, *args, **kwargs):
        jit_calls[0] += 1
        return orig_jit_run(self, *args, **kwargs)
    triton.runtime.JITFunction.run = tracked_run

    device = torch.device("cuda")
    max_diff_all = 0.0

    for idx, shape in enumerate(ref_mod.TEST_SHAPES):
        inputs_ref = ref_mod.make_inputs(shape, device, seed=100 + idx)
        inputs_cand = tuple(t.clone() for t in inputs_ref)
        with torch.no_grad():
            ref_out = as_tuple(ref_mod.ref_fn(*inputs_ref))
            jit_before = jit_calls[0]
            cand_out = as_tuple(cand_mod.triton_fn(*inputs_cand))
            torch.cuda.synchronize()
            if jit_calls[0] <= jit_before:
                raise RuntimeError("triton_fn did not invoke any @triton.jit kernel on CUDA")
        result["compiled"] = True

        if len(cand_out) != len(ref_out):
            raise AssertionError(f"Output arity mismatch on shape {shape}: got {len(cand_out)}, expected {len(ref_out)}")
        for oi, (got, exp) in enumerate(zip(cand_out, ref_out)):
            if not isinstance(got, torch.Tensor):
                raise AssertionError(f"Output {oi} is not a Tensor")
            if got.shape != exp.shape:
                raise AssertionError(f"Shape mismatch on shape {shape} out[{oi}]: got {tuple(got.shape)}, expected {tuple(exp.shape)}")
            if got.dtype != exp.dtype:
                raise AssertionError(f"Dtype mismatch on shape {shape} out[{oi}]: got {got.dtype}, expected {exp.dtype}")
            if exp.is_floating_point():
                if not torch.isfinite(got).all():
                    raise AssertionError(f"Non-finite values in output[{oi}] on shape {shape}")
                diff = (got.float() - exp.float()).abs().max().item()
                if diff > max_diff_all:
                    max_diff_all = diff
                torch.testing.assert_close(got, exp, rtol=rtol, atol=atol)
            else:
                if not torch.equal(got, exp):
                    raise AssertionError(f"Integer mismatch on shape {shape} out[{oi}]")

    result["correct"] = True
    result["max_abs_diff"] = float(max_diff_all)

    # Benchmark median latency on BENCH_SHAPE with CUDA events
    if bench_iters > 0:
        b_inputs = ref_mod.make_inputs(ref_mod.BENCH_SHAPE, device, seed=777)
        with torch.no_grad():
            for _ in range(5):
                ref_mod.ref_fn(*b_inputs)
                cand_mod.triton_fn(*b_inputs)
            torch.cuda.synchronize()

            def measure_ms(fn):
                times = []
                for _ in range(bench_iters):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    fn(*b_inputs)
                    e.record()
                    torch.cuda.synchronize()
                    times.append(s.elapsed_time(e))
                times.sort()
                return times[len(times) // 2]

            ref_ms = measure_ms(ref_mod.ref_fn)
            tri_ms = measure_ms(cand_mod.triton_fn)
            result["ref_ms"] = float(ref_ms)
            result["triton_ms"] = float(tri_ms)
            result["speedup"] = float(ref_ms / tri_ms) if tri_ms > 0 else 0.0
except Exception as exc:
    tb = traceback.format_exc()
    # Keep the last 1200 chars of traceback for concise compiler/runtime feedback
    result["error"] = f"{type(exc).__name__}: {exc}\n{tb[-1200:]}"

print("__VERIFY_JSON__" + json.dumps(result))
'''


def verify_kernel_on_gpu(
    task: KernelTask,
    response_text: str,
    *,
    timeout_s: int = 30,
    bench_iters: int = 25,
) -> VerifyResult:
    """Execute and benchmark a candidate Triton kernel in an isolated GPU subprocess."""
    code = extract_python_code(response_text)
    ast_err = check_triton_ast_anti_cheat(code)
    if ast_err is not None:
        return VerifyResult(
            task_id=task.task_id,
            compiled=False,
            correct=False,
            speedup=0.0,
            ref_ms=0.0,
            triton_ms=0.0,
            reward=0.0,
            error=ast_err,
        )

    with tempfile.TemporaryDirectory(prefix="triton_verify_") as tmpdir:
        tmp = Path(tmpdir)
        ref_path = tmp / "ref_mod.py"
        cand_path = tmp / "cand_mod.py"
        runner_path = tmp / "runner.py"
        ref_path.write_text(task.ref_code, encoding="utf-8")
        cand_path.write_text(code, encoding="utf-8")
        runner_path.write_text(_RUNNER_SCRIPT, encoding="utf-8")

        env = os.environ.copy()
        env.setdefault("TRITON_CACHE_DIR", str(tmp / "triton_cache"))
        try:
            proc = subprocess.run(
                [sys.executable, str(runner_path), str(ref_path), str(cand_path), str(task.rtol), str(task.atol), str(bench_iters)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(
                task_id=task.task_id,
                compiled=False,
                correct=False,
                speedup=0.0,
                ref_ms=0.0,
                triton_ms=0.0,
                reward=0.0,
                error=f"TimeoutExpired after {timeout_s}s",
            )

        payload = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__VERIFY_JSON__"):
                payload = json.loads(line[len("__VERIFY_JSON__") :])
                break
        if payload is None:
            err_msg = (proc.stderr or proc.stdout or f"Subprocess exited {proc.returncode}")[-1200:]
            return VerifyResult(
                task_id=task.task_id,
                compiled=False,
                correct=False,
                speedup=0.0,
                ref_ms=0.0,
                triton_ms=0.0,
                reward=0.0,
                error=err_msg,
            )

        compiled = bool(payload["compiled"])
        correct = bool(payload["correct"])
        speedup = float(payload["speedup"])
        return VerifyResult(
            task_id=task.task_id,
            compiled=compiled,
            correct=correct,
            speedup=speedup,
            ref_ms=float(payload["ref_ms"]),
            triton_ms=float(payload["triton_ms"]),
            reward=compute_reward(compiled=compiled, correct=correct, speedup=speedup),
            error=str(payload.get("error", "")),
            max_abs_diff=payload.get("max_abs_diff"),
        )
