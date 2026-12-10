"""v3 Execution-Verified PyTorch -> Fused Triton Data Pipeline (Nebius Token Factory + HF Jobs GPU Verifier).

Zero Modal usage:
  - Phase `synth-r1`: Generates 600 strictly-disjoint v3 GlimmerKernelBench train tasks (4 new general-primitive
    archetypes + hard existing archetypes) + 160 synthetic `Model(nn.Module) -> ModelNew(nn.Module)` tasks
    derived purely from our own procedural training tasks (0% overlap with eval_id, eval_ood, GSM8K, or
    Stanford KernelBench L1), then calls Nebius multi-teacher models in parallel.
  - Phase `verify-local`: Verifies candidates in parallel on any CUDA GPU (e.g. HF Jobs `rtx-pro-6000`) using
    a multi-process worker pool (`verify_kernel_on_gpu` for `triton_fn` tasks and `_verify_module_task` for
    `ModelNew` tasks).
  - Phase `synth-r2`: Feeds exact compiler tracebacks, numerical diffs, and slow speedups from `r1_results.jsonl`
    to `DeepSeek-V4-Pro-0813` on Nebius for Round-2 repair & optimization.
  - Phase `export`: Merges R1 + R2 verified single-turn and multi-turn repair trajectories (and optional existing
    v2 SFT JSONL) into a clean Halo SFT JSONL with programmatic zero-overlap verification.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from competition.ft_meta.tasks import (
    SYSTEM_PROMPT,
    KernelTask,
    generate_benchmark_splits,
    generate_v3_train_tasks,
)
from competition.ft_meta.verifier import compute_reward, extract_python_code, verify_kernel_on_gpu

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
ROUND1_SPECS: list[tuple[str, dict[str, Any]]] = [
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017-fast", {"reasoning_effort": "low", "max_tokens": 8192}),
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017-fast", {"reasoning_effort": "low", "max_tokens": 8192}),
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017-fast", {"reasoning_effort": "low", "max_tokens": 8192}),
    ("Qwen/Qwen3.8-27B", {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 4096}),
    ("openai/gpt-oss-120b", {"reasoning_effort": "low", "max_tokens": 4096}),
]
REFINE_MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
REFINE_EXTRA: dict[str, Any] = {"max_tokens": 8192}


def load_nebius_api_key() -> str:
    key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not key:
        key_file = Path.home() / ".nebius_api_key"
        if key_file.is_file():
            raw = key_file.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            key = raw.split("=", 1)[1].strip().strip('"').strip("'") if "=" in raw else raw
    if not key:
        raise RuntimeError("Set NEBIUS_API_KEY or write your key to ~/.nebius_api_key")
    return key


def call_nebius_chat(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.25,
    max_tokens: int = 4096,
    extra_body: dict[str, Any] | None = None,
    retries: int = 3,
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra_body:
        body.update(extra_body)
    payload = json.dumps(body)
    last_err = ""
    for attempt in range(retries):
        proc = subprocess.run(
            [
                "curl",
                "-fsS",
                "--max-time",
                "65",
                "-H",
                f"Authorization: Bearer {api_key}",
                "-H",
                "Content-Type: application/json",
                "-d",
                payload,
                f"{NEBIUS_BASE_URL}/chat/completions",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            try:
                data = json.loads(proc.stdout)
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                if content:
                    return content
                last_err = f"empty content: {proc.stdout[:200]}"
            except Exception as exc:
                last_err = f"parse error: {exc}"
        else:
            last_err = proc.stderr[:300]
        time.sleep(1.5 * (attempt + 1))
    return f"# NEBIUS_ERROR: {last_err}"


def build_feedback_message(res: dict[str, Any]) -> str:
    if not res["compiled"]:
        return (
            "Your Triton kernel failed to compile or run on CUDA:\n"
            f"```\n{res['error'][:900]}\n```\n"
            "Fix the bug and return the corrected complete self-contained ```python ... ``` implementation."
        )
    if not res["correct"]:
        return (
            "Your Triton kernel compiled but failed numerical accuracy verification against `ref_fn` across the test shapes:\n"
            f"```\n{res['error'][:900]}\n```\n"
            "Fix the math, fp32 accumulation, broadcasting, or tail boundary masks and return the corrected complete ```python ... ``` implementation."
        )
    return (
        f"Your Triton kernel passed all accuracy checks, but achieved only {res['speedup']:.2f}x speedup "
        f"(PyTorch eager: {res['ref_ms']:.3f} ms, Triton: {res['triton_ms']:.3f} ms). "
        "Optimize memory coalescing, BLOCK_SIZE / num_warps, vectorization, or single-pass fusion so it runs significantly faster, "
        "and return the improved complete ```python ... ``` implementation."
    )

MODULE_SYSTEM_PROMPT = """You are an expert NVIDIA GPU kernel engineer specializing in OpenAI Triton.
Given a PyTorch reference `Model(nn.Module)` (along with `get_inputs()` and `get_init_inputs()`), write a functionally equivalent, high-performance fused Triton replacement class named `ModelNew(nn.Module)` with the exact same `__init__` signature, parameter/buffer names and shapes (so `model_new.load_state_dict(model_ref.state_dict())` works), and exact same `forward` semantics.

Strict requirements:
1. Define at least one `@triton.jit` kernel using `tl.load` / `tl.store` and invoke it in `ModelNew.forward`.
2. Do NOT call the reference PyTorch op to bypass writing the Triton kernel.
3. Handle arbitrary tensor shapes safely with proper boundary masks and `tl.float32` accumulation for reductions, norms, and exponentials.
4. Avoid unsupported Triton ops (`tl.log1p`, Python `**` inside kernels — use `x * x`, `tl.exp`, `tl.log`; keep `tl.arange` sizes as `tl.constexpr`).
5. Output complete, self-contained Python code (`import torch`, `import torch.nn as nn`, `import triton`, `import triton.language as tl`, your `@triton.jit` kernel(s), and `class ModelNew(nn.Module)`) inside a single ```python ... ``` code block."""


def _make_module_wrapper_task(base_task: KernelTask, tid: str) -> dict[str, Any]:
    """Convert a synthetic procedural GlimmerKernelBench train task into a `Model(nn.Module)` wrapper task."""
    # Extract def ref_fn(...) and def make_inputs(...) from base_task.ref_code
    src = base_task.ref_code
    ref_match = re.search(r"(def ref_fn\([^\n]*\n(?:    [^\n]*\n|\n)*)", src)
    mi_match = re.search(r"(def make_inputs\([^\n]*\n(?:    [^\n]*\n|\n)*)", src)
    assert ref_match and mi_match, f"Failed to parse ref_code for {base_task.task_id}"
    ref_fn_block = ref_match.group(1).rstrip()
    mi_block = mi_match.group(1).rstrip()

    sig_line = ref_fn_block.splitlines()[0]
    args_str = sig_line[sig_line.index("(") + 1 : sig_line.rindex(")")]
    arg_names = [a.split(":")[0].strip() for a in args_str.split(",") if a.strip()]
    body_lines = ref_fn_block.splitlines()[1:]
    indented_body = "\n".join("    " + ln for ln in body_lines)

    # Check if we can expose 1D weight/bias parameters cleanly via __init__ or keep stateless forward.
    bench_shape_match = re.search(r"BENCH_SHAPE = ([^\n]+)", src)
    bench_shape_str = bench_shape_match.group(1).strip() if bench_shape_match else "(256, 512)"
    dtype_match = re.search(r"DTYPE = ([^\n]+)", src)
    dtype_str = dtype_match.group(1).strip() if dtype_match else "torch.float32"

    # Use a slightly smaller shape for fast 3-seed verification while staying realistic
    # Convert tuple args cleanly
    params_sig = ", ".join(arg_names)
    ref_module_src = (
        "import math\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n\n"
        f"DTYPE = {dtype_str}\n"
        f"SHAPE = {bench_shape_str}\n\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n\n"
        f"    def forward(self, {params_sig}):\n"
        f"{indented_body}\n\n"
        f"{mi_block}\n\n"
        "def get_inputs():\n"
        "    return list(make_inputs(SHAPE, 'cuda', seed=0))\n\n"
        "def get_init_inputs():\n"
        "    return []\n"
    )
    prompt = (
        f"Replace the PyTorch `Model(nn.Module)` below (`{base_task.archetype}`, dtype `{dtype_str}`) "
        f"with an optimized fused Triton `ModelNew(nn.Module)`.\n\n"
        f"```python\n{ref_module_src.strip()}\n```\n\n"
        f"Return a single ```python ... ``` code block containing `import torch`, `import torch.nn as nn`, "
        f"`import triton`, `import triton.language as tl`, your `@triton.jit` kernel(s), and `class ModelNew(nn.Module)`."
    )
    return {
        "task_id": tid,
        "format": "module",
        "archetype": f"{base_task.archetype}_module",
        "dtype": base_task.dtype,
        "prompt": prompt,
        "ref_code": ref_module_src,
        "rtol": base_task.rtol,
        "atol": base_task.atol,
        "fingerprint": base_task.fingerprint,
    }


def verify_module_on_gpu(task_dict: dict[str, Any], response_text: str, *, timeout_s: int = 35, bench_iters: int = 15) -> dict[str, Any]:
    """Verify a `ModelNew(nn.Module)` candidate using the KernelBench-style GPU harness."""
    from competition.ft_meta.eval_kernelbench import _KB_HARNESS, _check_kb_ast_anti_cheat

    code = extract_python_code(response_text)
    ast_err = _check_kb_ast_anti_cheat(code)
    if ast_err is not None:
        return {
            "task_id": task_dict["task_id"],
            "compiled": False,
            "correct": False,
            "speedup": 0.0,
            "ref_ms": 0.0,
            "triton_ms": 0.0,
            "reward": 0.0,
            "error": ast_err,
        }
    with tempfile.TemporaryDirectory(prefix="triton_mod_verify_") as tmpdir:
        tmp = Path(tmpdir)
        ref_p = tmp / "ref_mod.py"
        cand_p = tmp / "cand_mod.py"
        har_p = tmp / "harness.py"
        ref_p.write_text(task_dict["ref_code"], encoding="utf-8")
        cand_p.write_text(code, encoding="utf-8")
        har_p.write_text(_KB_HARNESS, encoding="utf-8")
        env = os.environ.copy()
        env.setdefault("TRITON_CACHE_DIR", str(tmp / "triton_cache"))
        try:
            proc = subprocess.run(
                [sys.executable, str(har_p), str(ref_p), str(cand_p), str(bench_iters)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {
                "task_id": task_dict["task_id"],
                "compiled": False,
                "correct": False,
                "speedup": 0.0,
                "ref_ms": 0.0,
                "triton_ms": 0.0,
                "reward": 0.0,
                "error": f"TimeoutExpired after {timeout_s}s",
            }
        payload = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("KB_RESULT_JSON:"):
                payload = json.loads(line[len("KB_RESULT_JSON:") :])
                break
        if payload is None:
            err_msg = (proc.stderr or proc.stdout or f"Exit {proc.returncode}")[-1200:]
            return {
                "task_id": task_dict["task_id"],
                "compiled": False,
                "correct": False,
                "speedup": 0.0,
                "ref_ms": 0.0,
                "triton_ms": 0.0,
                "reward": 0.0,
                "error": err_msg,
            }
        compiled = bool(payload.get("compiled")) and bool(payload.get("triton_ran"))
        correct = bool(payload.get("correct"))
        speedup = float(payload.get("speedup") or 0.0)
        return {
            "task_id": task_dict["task_id"],
            "compiled": compiled,
            "correct": correct,
            "speedup": speedup,
            "ref_ms": float(payload.get("ref_ms") or 0.0),
            "triton_ms": float(payload.get("triton_ms") or 0.0),
            "reward": compute_reward(compiled=compiled, correct=correct, speedup=speedup),
            "error": str(payload.get("error", "")),
        }


def _verify_one_worker(item: tuple[dict[str, Any], str, int]) -> dict[str, Any]:
    task_dict, response, bench_iters = item
    if task_dict.get("format") == "module":
        return verify_module_on_gpu(task_dict, response, timeout_s=35, bench_iters=bench_iters)
    kt = KernelTask(
        task_id=task_dict["task_id"],
        split=task_dict.get("split", "train"),
        archetype=task_dict["archetype"],
        difficulty=task_dict.get("difficulty", "hard"),
        dtype=task_dict["dtype"],
        prompt=task_dict["prompt"],
        ref_code=task_dict["ref_code"],
        rtol=float(task_dict["rtol"]),
        atol=float(task_dict["atol"]),
        fingerprint=task_dict["fingerprint"],
    )
    return verify_kernel_on_gpu(kt, response, timeout_s=30, bench_iters=bench_iters).to_dict()


def phase_synth_r1(args: argparse.Namespace) -> None:
    api_key = load_nebius_api_key()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    v3_tasks = generate_v3_train_tasks(
        n_new_archetypes=args.n_new,
        n_hard_existing=args.n_hard,
        seed=args.seed,
    )
    # Build unified task dicts (fn format + synthetic module format derived from our own procedural tasks)
    all_items: list[dict[str, Any]] = []
    for t in v3_tasks:
        d = t.to_dict()
        d["format"] = "fn"
        all_items.append(d)

    rng = random.Random(args.seed + 77)
    mod_pool = list(v3_tasks)
    rng.shuffle(mod_pool)
    for i, t in enumerate(mod_pool[: args.n_module]):
        all_items.append(_make_module_wrapper_task(t, f"train_v3_mod_{i:04d}"))

    tasks_path = args.out_dir / "v3_tasks.jsonl"
    with tasks_path.open("w", encoding="utf-8") as f:
        for d in all_items:
            f.write(json.dumps(d) + "\n")
    print(f"[V3 R1] Saved {len(all_items)} tasks ({len(v3_tasks)} fn + {args.n_module} module) to {tasks_path}", flush=True)

    t0 = time.perf_counter()

    def _gen(idx_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        i, d = idx_item
        model, extra = ROUND1_SPECS[i % len(ROUND1_SPECS)]
        sys_p = MODULE_SYSTEM_PROMPT if d["format"] == "module" else SYSTEM_PROMPT
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": d["prompt"]},
        ]
        resp = call_nebius_chat(api_key, model, msgs, temperature=0.25, extra_body=extra)
        return {"task_id": d["task_id"], "format": d["format"], "archetype": d["archetype"], "model": model, "response": resp}

    r1_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(_gen, enumerate(all_items)), 1):
            r1_rows.append(row)
            if i % 50 == 0 or i == len(all_items):
                print(f"[V3 R1 Nebius] {i}/{len(all_items)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    r1_path = args.out_dir / "r1_raw.jsonl"
    with r1_path.open("w", encoding="utf-8") as f:
        for row in r1_rows:
            f.write(json.dumps(row) + "\n")
    errs = sum(1 for r in r1_rows if r["response"].startswith("# NEBIUS_ERROR"))
    print(f"[V3 R1] Wrote {len(r1_rows)} raw candidates to {r1_path} (errors={errs})", flush=True)


def phase_verify_local(args: argparse.Namespace) -> None:
    tasks = {}
    with Path(args.tasks_path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                tasks[d["task_id"]] = d
    raw_rows = []
    with Path(args.raw_path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_rows.append(json.loads(line))

    work = [(tasks[r["task_id"]], r["response"], args.bench_iters) for r in raw_rows if r["task_id"] in tasks]
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.gpu_workers) as pool:
        for i, res in enumerate(pool.map(_verify_one_worker, work), 1):
            results.append(res)
            if i % 50 == 0 or i == len(work):
                n_comp = sum(r["compiled"] for r in results)
                n_corr = sum(r["correct"] for r in results)
                print(
                    f"[Verify] {i}/{len(work)} ({time.perf_counter() - t0:.1f}s) | "
                    f"compiled={n_comp} ({100*n_comp/i:.1f}%) correct={n_corr} ({100*n_corr/i:.1f}%)",
                    flush=True,
                )

    out_p = Path(args.results_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    n_comp = sum(r["compiled"] for r in results)
    n_corr = sum(r["correct"] for r in results)
    print(f"[Verify DONE] {len(results)} items -> {out_p} | compiled={n_comp} correct={n_corr}", flush=True)


def phase_synth_r2(args: argparse.Namespace) -> None:
    api_key = load_nebius_api_key()
    tasks = {d["task_id"]: d for d in (json.loads(l) for l in Path(args.tasks_path).open() if l.strip())}
    r1_raw = {d["task_id"]: d for d in (json.loads(l) for l in Path(args.r1_raw_path).open() if l.strip())}
    r1_res = [json.loads(l) for l in Path(args.r1_results_path).open() if l.strip()]

    needs_refine = []
    for res in r1_res:
        if not (res["correct"] and res["speedup"] >= args.min_speedup):
            tid = res["task_id"]
            if tid in tasks and tid in r1_raw:
                needs_refine.append((tasks[tid], r1_raw[tid], res))
    print(f"[V3 R2] Refining {len(needs_refine)} failed/slow kernels with {REFINE_MODEL}...", flush=True)
    t0 = time.perf_counter()

    def _gen_r2(item: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        td, prev_row, prev_res = item
        sys_p = MODULE_SYSTEM_PROMPT if td["format"] == "module" else SYSTEM_PROMPT
        fb = build_feedback_message(prev_res)
        if td["format"] == "module":
            fb = fb.replace("`ref_fn`", "`Model`")
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": td["prompt"]},
            {"role": "assistant", "content": prev_row["response"][:6000]},
            {"role": "user", "content": fb},
        ]
        new_resp = call_nebius_chat(api_key, REFINE_MODEL, msgs, temperature=0.2, extra_body=REFINE_EXTRA)
        return {
            "task_id": td["task_id"],
            "format": td["format"],
            "archetype": td["archetype"],
            "prev_model": prev_row["model"],
            "prev_response": prev_row["response"],
            "prev_res": prev_res,
            "model": REFINE_MODEL,
            "response": new_resp,
        }

    r2_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(_gen_r2, needs_refine), 1):
            r2_rows.append(row)
            if i % 50 == 0 or i == len(needs_refine):
                print(f"[V3 R2 Nebius] {i}/{len(needs_refine)} refined ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_p = Path(args.r2_raw_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in r2_rows:
            f.write(json.dumps(r) + "\n")
    print(f"[V3 R2] Wrote {len(r2_rows)} refined candidates to {out_p}", flush=True)


def _format_assistant(raw_resp: str, td: dict[str, Any]) -> str:
    code = extract_python_code(raw_resp)
    if td["format"] == "module":
        return (
            f"Here is an optimized fused Triton `ModelNew(nn.Module)` implementation for `{td['archetype']}` "
            f"(`torch.{td['dtype']}`) with proper boundary masking and fp32 accumulation:\n\n"
            f"```python\n{code}\n```"
        )
    return (
        f"Here is a fused Triton GPU kernel for `{td['archetype']}` (`torch.{td['dtype']}`) "
        f"that minimizes HBM traffic by fusing the operations in fp32 registers with boundary masking for arbitrary shapes:\n\n"
        f"```python\n{code}\n```"
    )


def phase_export(args: argparse.Namespace) -> None:
    tasks = {d["task_id"]: d for d in (json.loads(l) for l in Path(args.tasks_path).open() if l.strip())}
    r1_raw = {d["task_id"]: d for d in (json.loads(l) for l in Path(args.r1_raw_path).open() if l.strip())}
    r1_res = {d["task_id"]: d for d in (json.loads(l) for l in Path(args.r1_results_path).open() if l.strip())}
    r2_raw = {d["task_id"]: d for d in (json.loads(l) for l in Path(args.r2_raw_path).open() if l.strip())} if args.r2_raw_path and Path(args.r2_raw_path).is_file() else {}
    r2_res = {d["task_id"]: d for d in (json.loads(l) for l in Path(args.r2_results_path).open() if l.strip())} if args.r2_results_path and Path(args.r2_results_path).is_file() else {}

    sft_rows: list[dict[str, Any]] = []
    # Include existing verified v2 SFT dataset if provided
    if args.base_sft and Path(args.base_sft).is_file():
        with Path(args.base_sft).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sft_rows.append(json.loads(line))
        print(f"[Export] Loaded {len(sft_rows)} base rows from {args.base_sft}")

    n_new_r1 = n_new_r2 = n_repair = 0
    for tid, res in r1_res.items():
        td = tasks[tid]
        sys_p = MODULE_SYSTEM_PROMPT if td["format"] == "module" else SYSTEM_PROMPT
        if res["correct"] and res["speedup"] >= args.min_speedup:
            n_new_r1 += 1
            sft_rows.append(
                {
                    "task_id": tid,
                    "archetype": td["archetype"],
                    "teacher_model": r1_raw[tid]["model"],
                    "round": 1,
                    "speedup": res["speedup"],
                    "ref_ms": res["ref_ms"],
                    "triton_ms": res["triton_ms"],
                    "reasoning_effort": "low",
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": td["prompt"]},
                        {"role": "assistant", "content": _format_assistant(r1_raw[tid]["response"], td)},
                    ],
                }
            )
        elif tid in r2_res and r2_res[tid]["correct"]:
            res2 = r2_res[tid]
            row2 = r2_raw[tid]
            if res2["speedup"] >= args.min_speedup or not res["correct"]:
                n_new_r2 += 1
                sft_rows.append(
                    {
                        "task_id": tid,
                        "archetype": td["archetype"],
                        "teacher_model": REFINE_MODEL,
                        "round": 2,
                        "speedup": res2["speedup"],
                        "ref_ms": res2["ref_ms"],
                        "triton_ms": res2["triton_ms"],
                        "reasoning_effort": "low",
                        "messages": [
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": td["prompt"]},
                            {"role": "assistant", "content": _format_assistant(row2["response"], td)},
                        ],
                    }
                )
                prev_resp = row2.get("prev_response", "")
                if prev_resp and not prev_resp.startswith("# NEBIUS_ERROR"):
                    fb = build_feedback_message(res)
                    if td["format"] == "module":
                        fb = fb.replace("`ref_fn`", "`Model`")
                    n_repair += 1
                    sft_rows.append(
                        {
                            "task_id": f"{tid}_repair",
                            "archetype": td["archetype"],
                            "teacher_model": f"{row2['prev_model']}->{REFINE_MODEL}",
                            "round": 2,
                            "speedup": res2["speedup"],
                            "ref_ms": res2["ref_ms"],
                            "triton_ms": res2["triton_ms"],
                            "reasoning_effort": "low",
                            "messages": [
                                {"role": "system", "content": sys_p},
                                {"role": "user", "content": td["prompt"]},
                                {"role": "assistant", "content": f"```python\n{extract_python_code(prev_resp)}\n```"},
                                {"role": "user", "content": fb},
                                {"role": "assistant", "content": _format_assistant(row2["response"], td)},
                            ],
                        }
                    )

    # Programmatic contamination check against canonical 60 eval prompts
    _, canonical_eval = generate_benchmark_splits()
    eval_prompts = {t.prompt for t in canonical_eval}
    eval_ood_archs = {t.archetype for t in canonical_eval if t.split == "eval_ood"}
    for row in sft_rows:
        user_prompt = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
        assert user_prompt not in eval_prompts, f"Contamination detected: {row.get('task_id')}"
        assert row.get("archetype") not in eval_ood_archs, f"OOD archetype leaked: {row.get('archetype')}"

    out_p = Path(args.out_sft)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row) + "\n")
    print(
        f"[Export DONE] Total={len(sft_rows)} rows (added R1={n_new_r1}, R2={n_new_r2}, Repair={n_repair}) -> {out_p} | ZERO-OVERLAP PASS!"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="phase", required=True)

    p1 = sub.add_parser("synth-r1")
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--n-new", type=int, default=440)
    p1.add_argument("--n-hard", type=int, default=160)
    p1.add_argument("--n-module", type=int, default=160)
    p1.add_argument("--workers", type=int, default=24)
    p1.add_argument("--seed", type=int, default=202812)

    pv = sub.add_parser("verify-local")
    pv.add_argument("--tasks-path", required=True)
    pv.add_argument("--raw-path", required=True)
    pv.add_argument("--results-path", required=True)
    pv.add_argument("--gpu-workers", type=int, default=8)
    pv.add_argument("--bench-iters", type=int, default=15)

    p2 = sub.add_parser("synth-r2")
    p2.add_argument("--tasks-path", required=True)
    p2.add_argument("--r1-raw-path", required=True)
    p2.add_argument("--r1-results-path", required=True)
    p2.add_argument("--r2-raw-path", required=True)
    p2.add_argument("--min-speedup", type=float, default=1.02)
    p2.add_argument("--workers", type=int, default=24)

    pe = sub.add_parser("export")
    pe.add_argument("--tasks-path", required=True)
    pe.add_argument("--r1-raw-path", required=True)
    pe.add_argument("--r1-results-path", required=True)
    pe.add_argument("--r2-raw-path", default="")
    pe.add_argument("--r2-results-path", default="")
    pe.add_argument("--base-sft", default="")
    pe.add_argument("--out-sft", required=True)
    pe.add_argument("--min-speedup", type=float, default=1.02)

    args = p.parse_args()
    if args.phase == "synth-r1":
        phase_synth_r1(args)
    elif args.phase == "verify-local":
        phase_verify_local(args)
    elif args.phase == "synth-r2":
        phase_synth_r2(args)
    elif args.phase == "export":
        phase_export(args)


if __name__ == "__main__":
    main()
