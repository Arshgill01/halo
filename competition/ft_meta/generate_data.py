"""Generate execution-verified PyTorch -> Fused Triton SFT trajectories using Nebius Token Factory + Modal GPUs.

Pipeline:
1. Build strictly disjoint train (1,200) and held-out eval (60) splits from GlimmerKernelBench.
2. Round 1: Call Nebius Token Factory serverless inference (DeepSeek-V4.1-Flash / DeepSeek-V4-Pro / GLM-5.4)
   in parallel to synthesize fused Triton kernels for each training task.
3. Verify ALL Round-1 kernels live on parallel Modal L40S GPU containers (compile + 3-shape assert_close + speedup).
4. Round 2 (Compiler & Profiler Feedback Refinement): For kernels that failed compile/correctness or achieved
   < 1.15x speedup, feed exact traceback / numerical diff / latency ratio back to DeepSeek-V4-Pro on Nebius,
   then re-verify live on Modal GPUs.
5. Export clean Halo SFT JSONL (single-turn verified fast kernels + multi-turn debug/optimization trajectories).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from competition.ft_meta.modal_verifier import verify_many_on_modal
from competition.ft_meta.tasks import (
    SYSTEM_PROMPT,
    KernelTask,
    generate_benchmark_splits,
    save_tasks_jsonl,
)
from competition.ft_meta.verifier import extract_python_code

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


def format_clean_assistant_response(raw_response: str, task: KernelTask, res: dict[str, Any]) -> str:
    """Keep concise engineering rationale + clean verified Triton Python code block."""
    code = extract_python_code(raw_response)
    return (
        f"Here is a fused Triton GPU kernel for `{task.archetype}` (`torch.{task.dtype}`) "
        f"that minimizes HBM traffic by fusing the operations in fp32 registers with boundary masking for arbitrary shapes:\n\n"
        f"```python\n{code}\n```"
    )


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/glimmer_triton_data"))
    parser.add_argument("--n-train", type=int, default=800)
    parser.add_argument("--n-eval-id", type=int, default=30)
    parser.add_argument("--n-eval-ood", type=int, default=30)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--min-speedup", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archetypes", default=None, help="Optional comma-separated filter of existing training archetypes.")
    parser.add_argument("--skip-round2", action="store_true")
    parser.add_argument("--resume-r1", action="store_true")
    args = parser.parse_args()

    api_key = load_nebius_api_key()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    wanted_archs = {a.strip() for a in args.archetypes.split(",") if a.strip()} if args.archetypes else None
    gen_n = args.n_train * 3 if wanted_archs else args.n_train
    train_tasks, eval_tasks = generate_benchmark_splits(
        n_train=gen_n, n_eval_id=args.n_eval_id, n_eval_ood=args.n_eval_ood, seed=args.seed
    )
    if wanted_archs:
        train_tasks = [t for t in train_tasks if t.archetype in wanted_archs][: args.n_train]
    save_tasks_jsonl(train_tasks, args.out_dir / "train_tasks.jsonl")
    save_tasks_jsonl(eval_tasks, args.out_dir / "eval_tasks.jsonl")
    print(f"[DATA] Saved {len(train_tasks)} train tasks and {len(eval_tasks)} held-out eval tasks to {args.out_dir}")

    # --- Round 1: Generate on Nebius Token Factory (or resume cached r1_raw.jsonl) ---
    t0 = time.perf_counter()
    r1_cache = args.out_dir / "r1_raw.jsonl"
    r1_raw: list[tuple[KernelTask, str, str]] = []
    if args.resume_r1 and r1_cache.is_file():
        task_map = {t.task_id: t for t in train_tasks}
        with r1_cache.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec["task_id"] in task_map:
                    r1_raw.append((task_map[rec["task_id"]], rec["model"], rec["response"]))
        print(f"[R1 Resume] Loaded {len(r1_raw)} cached Round-1 generations from {r1_cache}", flush=True)
    else:
        def _gen_r1(idx_task: tuple[int, KernelTask]) -> tuple[KernelTask, str, str]:
            i, task = idx_task
            model, extra = ROUND1_SPECS[i % len(ROUND1_SPECS)]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task.prompt},
            ]
            resp = call_nebius_chat(api_key, model, msgs, temperature=0.25, extra_body=extra)
            return task, model, resp

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, item in enumerate(pool.map(_gen_r1, enumerate(train_tasks)), 1):
                r1_raw.append(item)
                if i % 50 == 0 or i == len(train_tasks):
                    print(f"[R1 Nebius] {i}/{len(train_tasks)} generated ({time.perf_counter() - t0:.1f}s)", flush=True)

        # Checkpoint Round-1 raw outputs so GPU verification is always resumable.
        with r1_cache.open("w", encoding="utf-8") as f:
            for t, m, r in r1_raw:
                f.write(json.dumps({"task_id": t.task_id, "model": m, "response": r}) + "\n")

    # Per-model error breakdown
    by_model: dict[str, list[int]] = {}
    for _, m, r in r1_raw:
        st = by_model.setdefault(m, [0, 0])
        st[0] += 1
        if r.startswith("# NEBIUS_ERROR"):
            st[1] += 1
    print(f"[R1 Nebius stats] {by_model}", flush=True)

    # --- Verify Round 1 on Modal L40S GPU fleet ---
    print(f"[R1 Modal] Verifying {len(r1_raw)} Triton kernels across parallel Modal L40S GPUs...", flush=True)
    r1_results = verify_many_on_modal([(t.to_dict(), resp) for t, _, resp in r1_raw], chunk_size=12)

    n_comp = sum(r["compiled"] for r in r1_results)
    n_corr = sum(r["correct"] for r in r1_results)
    n_fast = sum(r["correct"] and r["speedup"] >= args.min_speedup for r in r1_results)
    print(
        f"[R1 Results] compiled={n_comp}/{len(r1_raw)} ({100*n_comp/len(r1_raw):.1f}%), "
        f"correct={n_corr}/{len(r1_raw)} ({100*n_corr/len(r1_raw):.1f}%), "
        f"fast(>={args.min_speedup}x)={n_fast}/{len(r1_raw)}",
        flush=True,
    )

    sft_rows: list[dict[str, Any]] = []
    needs_refine: list[tuple[KernelTask, str, str, dict[str, Any]]] = []

    for (task, model, resp), res in zip(r1_raw, r1_results, strict=True):
        if res["correct"] and res["speedup"] >= args.min_speedup:
            sft_rows.append(
                {
                    "task_id": task.task_id,
                    "archetype": task.archetype,
                    "teacher_model": model,
                    "round": 1,
                    "speedup": res["speedup"],
                    "ref_ms": res["ref_ms"],
                    "triton_ms": res["triton_ms"],
                    "reasoning_effort": "low",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": task.prompt},
                        {"role": "assistant", "content": format_clean_assistant_response(resp, task, res)},
                    ],
                }
            )
        else:
            needs_refine.append((task, model, resp, res))

    # --- Round 2: Compiler & Profiler Feedback Refinement on Nebius DeepSeek-V4-Pro ---
    if needs_refine and not args.skip_round2:
        print(f"[R2 Nebius] Refining {len(needs_refine)} failed/slow kernels with {REFINE_MODEL}...", flush=True)
        t1 = time.perf_counter()

        def _gen_r2(item: tuple[KernelTask, str, str, dict[str, Any]]) -> tuple[KernelTask, str, str, dict[str, Any], str]:
            task, prev_model, prev_resp, prev_res = item
            fb = build_feedback_message(prev_res)
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task.prompt},
                {"role": "assistant", "content": prev_resp[:6000]},
                {"role": "user", "content": fb},
            ]
            new_resp = call_nebius_chat(api_key, REFINE_MODEL, msgs, temperature=0.2, extra_body=REFINE_EXTRA)
            return task, prev_model, prev_resp, prev_res, new_resp

        r2_raw = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, out in enumerate(pool.map(_gen_r2, needs_refine), 1):
                r2_raw.append(out)
                if i % 50 == 0 or i == len(needs_refine):
                    print(f"[R2 Nebius] {i}/{len(needs_refine)} refined ({time.perf_counter() - t1:.1f}s)", flush=True)

        print(f"[R2 Modal] Verifying {len(r2_raw)} refined kernels on Modal L40S GPUs...", flush=True)
        r2_results = verify_many_on_modal([(t.to_dict(), resp2) for t, _, _, _, resp2 in r2_raw], chunk_size=12)

        r2_fixed = 0
        for (task, prev_model, prev_resp, prev_res, resp2), res2 in zip(r2_raw, r2_results, strict=True):
            if res2["correct"] and res2["speedup"] >= args.min_speedup:
                r2_fixed += 1
                # Add clean single-turn solution
                sft_rows.append(
                    {
                        "task_id": task.task_id,
                        "archetype": task.archetype,
                        "teacher_model": REFINE_MODEL,
                        "round": 2,
                        "speedup": res2["speedup"],
                        "ref_ms": res2["ref_ms"],
                        "triton_ms": res2["triton_ms"],
                        "reasoning_effort": "low",
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": task.prompt},
                            {"role": "assistant", "content": format_clean_assistant_response(resp2, task, res2)},
                        ],
                    }
                )
                # Also add a multi-turn compiler/profiler debugging trajectory for rich repair skill
                if prev_resp and not prev_resp.startswith("# NEBIUS_ERROR"):
                    sft_rows.append(
                        {
                            "task_id": f"{task.task_id}_repair",
                            "archetype": task.archetype,
                            "teacher_model": f"{prev_model}->{REFINE_MODEL}",
                            "round": 2,
                            "speedup": res2["speedup"],
                            "ref_ms": res2["ref_ms"],
                            "triton_ms": res2["triton_ms"],
                            "reasoning_effort": "low",
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": task.prompt},
                                {"role": "assistant", "content": f"```python\n{extract_python_code(prev_resp)}\n```"},
                                {"role": "user", "content": build_feedback_message(prev_res)},
                                {"role": "assistant", "content": format_clean_assistant_response(resp2, task, res2)},
                            ],
                        }
                    )
            elif res2["correct"] and not prev_res["correct"]:
                # Still keep correct kernels even if 0.9x-1.05x if they were hard ops that fixed from failure
                sft_rows.append(
                    {
                        "task_id": task.task_id,
                        "archetype": task.archetype,
                        "teacher_model": REFINE_MODEL,
                        "round": 2,
                        "speedup": res2["speedup"],
                        "ref_ms": res2["ref_ms"],
                        "triton_ms": res2["triton_ms"],
                        "reasoning_effort": "low",
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": task.prompt},
                            {"role": "assistant", "content": format_clean_assistant_response(resp2, task, res2)},
                        ],
                    }
                )
        print(f"[R2 Results] rescued {r2_fixed}/{len(r2_raw)} fast verified kernels!", flush=True)

    out_path = args.out_dir / "sft_triton_verified.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row) + "\n")

    med_speedup = sorted(r["speedup"] for r in sft_rows)[len(sft_rows) // 2] if sft_rows else 0.0
    print(f"[DONE] Wrote {len(sft_rows)} GPU-verified SFT conversations (median speedup {med_speedup:.2f}x) to {out_path}")


if __name__ == "__main__":
    main()
