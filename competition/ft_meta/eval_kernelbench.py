"""External Stanford KernelBench Level 1 evaluator for Glimmer-Triton-30B.

Evaluates any model (Base meta-models/Muse-Glimmer-30B vs Glimmer-Triton-30B) on the
complete, un-cherry-picked non-GEMM / non-Conv / non-Pool Triton-native slice of
`ScalingIntelligence/KernelBench` Level 1 (41 public tasks: activations 19-32 & 88,
normalizations 33-40, reductions & scans 47-49, 51-53, 89-93, losses & attention 94-100).

Each generated `ModelNew(nn.Module)` must:
  1. Define and execute at least one real `@triton.jit` kernel (AST + runtime JITFunction.run check).
  2. Match `Model` outputs on `get_inputs()` across 3 random input seeds (`rtol=1e-2, atol=1e-2`).
  3. Benchmark median CUDA-event latency against PyTorch eager `Model`.
Supports optional `--repair-turns 1` for compiler-in-the-loop self-repair (`repair@2`).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset

from competition.ft_meta.eval import _generate_batch, _load_model_and_tokenizer, gpu_name, parse_seed_outputs
from competition.ft_meta.verifier import extract_python_code


def _check_kb_ast_anti_cheat(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    has_model_new = False
    has_jit = False
    has_load = False
    has_store = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            has_model_new = True
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src or dec_src == "jit":
                    has_jit = True
        elif isinstance(node, ast.Attribute):
            if node.attr == "load":
                has_load = True
            elif node.attr == "store":
                has_store = True
        elif isinstance(node, ast.Call):
            fn_src = ast.unparse(node.func)
            if fn_src in ("eval", "exec", "__import__"):
                return f"Disallowed call: {fn_src}"
    if not has_model_new:
        return "Missing `class ModelNew(nn.Module)`"
    if not has_jit:
        return "Missing `@triton.jit` kernel definition"
    if not (has_load and has_store):
        return "Triton kernel must perform both `tl.load` and `tl.store`"
    return None

# All 41 non-GEMM / non-Conv / non-Pool tasks in ScalingIntelligence/KernelBench level_1
KERNELBENCH_L1_TRITON_IDS: tuple[int, ...] = (
    *range(19, 41),   # 19-32 activations, 33-40 norms (22 tasks)
    47, 48, 49,       # sum, mean, max reductions (3 tasks)
    51, 52, 53,       # argmax, argmin, min reductions (3 tasks)
    *range(88, 101),  # MinGPTNewGelu, cumsum/cumprod/scans, losses, SDPA (13 tasks)
)

KB_SYSTEM_PROMPT = """You are an expert NVIDIA GPU kernel engineer specializing in OpenAI Triton.
Given a PyTorch reference `Model(nn.Module)` from KernelBench (along with `get_inputs()` and `get_init_inputs()`), write a functionally equivalent, high-performance fused Triton replacement class named `ModelNew(nn.Module)` with the exact same `__init__` signature and parameter/buffer names/shapes (so `model_new.load_state_dict(model_ref.state_dict())` or identical init works) and exact same `forward` semantics.

Strict requirements:
1. Define at least one `@triton.jit` kernel using `tl.load` / `tl.store` and invoke it in `ModelNew.forward`.
2. Do NOT call the reference PyTorch op to bypass writing the Triton kernel.
3. Handle arbitrary tensor shapes safely with proper boundary masks and `tl.float32` accumulation for reductions/norms/exponentials.
4. Output complete, self-contained Python code (`import torch`, `import torch.nn as nn`, `import triton`, `import triton.language as tl`, your `@triton.jit` kernel(s), and `class ModelNew(nn.Module)`) inside a single ```python ... ``` code block."""

_KB_HARNESS = r'''
import importlib.util, json, sys, traceback
import torch, triton

def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

bench_iters = int(sys.argv[3])

res = {"compiled": False, "correct": False, "triton_ran": False, "ref_ms": 0.0, "triton_ms": 0.0, "speedup": 0.0, "error": ""}

try:
    ref_mod = _load_mod("kb_ref_mod", sys.argv[1])
    Model = ref_mod.Model
    get_inputs = ref_mod.get_inputs
    get_init_inputs = ref_mod.get_init_inputs

    cand_mod = _load_mod("kb_cand_mod", sys.argv[2])
    if not hasattr(cand_mod, "ModelNew"):
        raise ValueError("Candidate does not define `class ModelNew`")
    ModelNew = cand_mod.ModelNew

    init_args = get_init_inputs()
    if not isinstance(init_args, (list, tuple)):
        init_args = [init_args]

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    ref_m = Model(*init_args).cuda().eval()
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    cand_m = ModelNew(*init_args).cuda().eval()
    # Copy parameters/buffers if state_dict keys match so random weights align
    try:
        cand_m.load_state_dict(ref_m.state_dict(), strict=False)
    except Exception:
        pass

    triton_calls = {"count": 0}
    orig_jit_run = triton.runtime.JITFunction.run
    def _wrapped_run(self, *args, **kwargs):
        triton_calls["count"] += 1
        return orig_jit_run(self, *args, **kwargs)
    triton.runtime.JITFunction.run = _wrapped_run

    def _to_cuda(xs):
        out = []
        for x in xs:
            out.append(x.cuda() if isinstance(x, torch.Tensor) else x)
        return out

    def _assert_close_chunked(a, b, rtol=1e-2, atol=1e-2, chunk=16_000_000):
        if a.shape != b.shape:
            raise AssertionError(f"Shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
        af = a.reshape(-1)
        bf = b.reshape(-1)
        n = af.numel()
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            ac = af[start:end].float()
            bc = bf[start:end].float()
            if torch.isnan(ac).any() or torch.isinf(ac).any():
                raise AssertionError("Candidate output contains NaN or Inf")
            diff = (ac - bc).abs()
            tol = atol + rtol * bc.abs()
            if (diff > tol).any():
                bad = (diff > tol)
                max_abs = float(diff[bad].max().item())
                max_rel = float((diff[bad] / bc.abs()[bad].clamp_min(1e-8)).max().item())
                raise AssertionError(f"Mismatch (max_abs={max_abs:.4g}, max_rel={max_rel:.4g}, rtol={rtol}, atol={atol})")

    # Correctness across 3 seeds
    with torch.no_grad():
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            xs_ref = _to_cuda(get_inputs())
            xs_cand = [x.clone() if isinstance(x, torch.Tensor) else x for x in xs_ref]
            y_ref = ref_m(*xs_ref)
            triton_calls["count"] = 0
            y_cand = cand_m(*xs_cand)
            torch.cuda.synchronize()
            if triton_calls["count"] < 1:
                raise RuntimeError("No @triton.jit kernel executed during ModelNew.forward (fallback/cheat rejected)")
            res["compiled"] = True
            res["triton_ran"] = True
            if isinstance(y_ref, torch.Tensor):
                _assert_close_chunked(y_cand, y_ref, rtol=1e-2, atol=1e-2)
            else:
                for a, b in zip(y_cand, y_ref, strict=True):
                    _assert_close_chunked(a, b, rtol=1e-2, atol=1e-2)
            del xs_ref, xs_cand, y_ref, y_cand
            torch.cuda.empty_cache()

    res["correct"] = True

    # Latency benchmark
    triton.runtime.JITFunction.run = orig_jit_run
    torch.manual_seed(42)
    xs = _to_cuda(get_inputs())
    def _bench(fn):
        with torch.no_grad():
            for _ in range(5):
                fn(*xs)
            torch.cuda.synchronize()
            times = []
            for _ in range(bench_iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn(*xs)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
        times.sort()
        return times[len(times) // 2]

    ref_ms = _bench(ref_m)
    tri_ms = _bench(cand_m)
    res["ref_ms"] = round(ref_ms, 5)
    res["triton_ms"] = round(tri_ms, 5)
    res["speedup"] = round(ref_ms / max(tri_ms, 1e-6), 4)
except Exception as exc:
    res["error"] = f"{type(exc).__name__}: {exc}"

print("KB_RESULT_JSON:" + json.dumps(res))
'''


def verify_kb_task(problem_id: int, name: str, ref_code: str, candidate_text: str, timeout_s: int = 40) -> dict[str, Any]:
    code = extract_python_code(candidate_text)
    if not code:
        return {"problem_id": problem_id, "name": name, "compiled": False, "correct": False, "speedup": 0.0, "error": "No Python code block"}
    err_reason = _check_kb_ast_anti_cheat(code)
    if err_reason:
        return {"problem_id": problem_id, "name": name, "compiled": False, "correct": False, "speedup": 0.0, "error": f"Static anti-cheat: {err_reason}"}

    with tempfile.TemporaryDirectory(prefix="kb_eval_") as td:
        ref_p = Path(td) / "ref.py"
        cand_p = Path(td) / "cand.py"
        harn_p = Path(td) / "harness.py"
        ref_p.write_text(ref_code, encoding="utf-8")
        cand_p.write_text(code, encoding="utf-8")
        harn_p.write_text(_KB_HARNESS, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(harn_p), str(ref_p), str(cand_p), "20"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            for line in reversed(proc.stdout.splitlines()):
                if line.startswith("KB_RESULT_JSON:"):
                    out = json.loads(line[len("KB_RESULT_JSON:") :])
                    out["problem_id"] = problem_id
                    out["name"] = name
                    return out
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}")[-800:]
            return {"problem_id": problem_id, "name": name, "compiled": False, "correct": False, "speedup": 0.0, "error": err}
        except subprocess.TimeoutExpired:
            return {"problem_id": problem_id, "name": name, "compiled": False, "correct": False, "speedup": 0.0, "error": f"Timeout ({timeout_s}s)"}


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    comp = sum(r["compiled"] for r in rows)
    corr = sum(r["correct"] for r in rows)
    fast = sum(r["correct"] and r["speedup"] >= 1.0 for r in rows)
    sp = [r["speedup"] for r in rows if r["correct"] and r["speedup"] > 0]
    geo = math.exp(sum(math.log(s) for s in sp) / len(sp)) if sp else 0.0
    return {
        "n": len(rows),
        "compile_at_1": round(comp / n, 4),
        "correct_at_1": round(corr / n, 4),
        "fast_1_0x_at_1": round(fast / n, 4),
        "geo_speedup_correct": round(geo, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="External Stanford KernelBench Level-1 evaluator")
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default=None, help="Comma-separated sampling seeds scored from one model load; --out needs {seed}.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repair-turns", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = parse_seed_outputs(args.seeds, args.seed, args.out)
    if args.repair_turns > 0 and len(runs) > 1:
        raise ValueError("--repair-turns needs a single seed")
    t0 = time.perf_counter()
    ds = load_dataset("ScalingIntelligence/KernelBench", split="level_1")
    wanted = set(KERNELBENCH_L1_TRITON_IDS)
    tasks = sorted([row for row in ds if row["problem_id"] in wanted], key=lambda r: r["problem_id"])
    print(f"[KernelBench] Loaded {len(tasks)} external Level-1 Triton tasks")

    rev = None if args.revision in ("", "none", "null") else args.revision
    model, tok = _load_model_and_tokenizer(args.model, rev, args.adapter, args.chat_template)

    prompts = [
        [
            {"role": "system", "content": KB_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Implement `class ModelNew(nn.Module)` using fused OpenAI Triton kernels matching this "
                    f"KernelBench Level-1 PyTorch reference (`{t['name']}`):\n\n```python\n{t['code'].strip()}\n```"
                ),
            },
        ]
        for t in tasks
    ]
    responses_by_seed = {
        seed: _generate_batch(
            model, tok, prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=seed,
            batch_size=args.batch_size,
            reasoning_effort=args.reasoning_effort,
        )
        for seed, _ in runs
    }

    if args.repair_turns == 0:
        del model
        torch.cuda.empty_cache()

    for seed, out in runs:
        responses = responses_by_seed[seed]
        pass1 = [verify_kb_task(t["problem_id"], t["name"], t["code"], resp) for t, resp in zip(tasks, responses, strict=True)]

        repaired: list[dict[str, Any]] | None = None
        if args.repair_turns > 0:
            current = [dict(r) for r in pass1]
            histories = [
                p + [{"role": "assistant", "content": f"```python\n{extract_python_code(resp) or resp[:4000]}\n```"}]
                for p, resp in zip(prompts, responses, strict=True)
            ]
            for turn in range(1, args.repair_turns + 1):
                fails = [i for i, r in enumerate(current) if not r["correct"]]
                if not fails:
                    break
                rep_prompts = [
                    histories[i]
                    + [
                        {
                            "role": "user",
                            "content": (
                                f"Your `ModelNew` Triton implementation failed verification on CUDA:\n"
                                f"```\n{current[i].get('error', 'unknown')[:1000]}\n```\n"
                                f"Fix the issue and return a complete, working ```python ... ``` block defining `ModelNew`."
                            ),
                        }
                    ]
                    for i in fails
                ]
                rep_resps = _generate_batch(
                    model, tok, rep_prompts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    seed=seed + 1000 * turn,
                    batch_size=args.batch_size,
                    reasoning_effort=args.reasoning_effort,
                )
                for idx, rr in zip(fails, rep_resps, strict=True):
                    r2 = verify_kb_task(tasks[idx]["problem_id"], tasks[idx]["name"], tasks[idx]["code"], rr)
                    if r2["correct"] or (r2["compiled"] and not current[idx]["compiled"]):
                        current[idx] = r2
            del model
            torch.cuda.empty_cache()
            repaired = current

        summary: dict[str, Any] = {
            "benchmark": "ScalingIntelligence/KernelBench@level_1 (41 non-GEMM/Conv/Pool ops)",
            "model": args.model,
            "adapter": args.adapter,
            "gpu": gpu_name(),
            "seed": seed,
            "batch_size": args.batch_size,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "pass1": _agg(pass1),
        }
        if repaired is not None:
            summary["repair_at_2"] = _agg(repaired)
        for rec, resp in zip(pass1, responses, strict=True):
            rec["response"] = resp
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "pass1": pass1, "repaired": repaired}, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
