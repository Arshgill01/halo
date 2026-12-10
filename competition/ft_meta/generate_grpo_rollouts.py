"""Stage 2 Offline GRPO rollout generator & GPU verifier for Glimmer-Triton-30B.

Two clean phases:
  1. ``--phase generate`` (on 1x B200/H200 inside Halo image):
     Samples ``--num-generations`` (default 6) diverse Triton kernel candidates per training
     prompt from the Stage-1 SFT checkpoint (never touching held-out eval tasks), writing
     ``grpo_raw_rollouts.jsonl``.
  2. ``--phase score`` (``--backend modal`` for 20-GPU parallel L40S fleet, or ``--backend local``):
     Verifies every candidate with the deterministic GPU verifier (anti-cheat + 3-shape
     torch.testing.assert_close + CUDA-event latency speedup), assigns shaped rewards in
     ``[0.0, 1.0]``, filters degenerate all-equal groups, and writes Halo's exact Offline
     GRPO JSONL schema (``prompt``, ``completions``, ``rewards``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import time
from pathlib import Path
from typing import Any

from competition.ft_meta.generate_data_v3 import MODULE_SYSTEM_PROMPT, _verify_one_worker
from competition.ft_meta.tasks import SYSTEM_PROMPT, KernelTask


def _build_prompt_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    sys_p = MODULE_SYSTEM_PROMPT if task.get("format") == "module" else SYSTEM_PROMPT
    return [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": task["prompt"]},
    ]


def _extract_user_channel(raw: str, clean: str | None = None) -> str:
    marker = "to=user<|message|>"
    if marker in raw:
        tail = raw.rsplit(marker, 1)[-1]
        for tok_str in ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|endoftext|>"):
            tail = tail.split(tok_str, 1)[0]
        return tail.strip()
    if clean is not None:
        return clean.strip()
    out = raw
    for tok_str in ("<|start|>assistant", "<|message|>", "<|eot|>", "<|eom|>", "<|end_of_text|>", "<|endoftext|>"):
        out = out.replace(tok_str, "")
    return out.strip()


def run_generate_phase(
    *,
    model_id: str,
    revision: str | None,
    adapter: str | None,
    chat_template_path: str | None,
    tasks_path: Path,
    out_path: Path,
    n_tasks: int,
    num_generations: int,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    engine: str = "vllm",
    shard_idx: int = 0,
    num_shards: int = 1,
) -> None:
    from transformers import AutoTokenizer

    raw_tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Safety: never include held-out eval splits in GRPO rollouts
    train_tasks = [t for t in raw_tasks if t.get("split", "train") == "train"]
    if not train_tasks:
        raise ValueError(f"No split='train' tasks found in {tasks_path}")

    rng = random.Random(seed)
    # Stratified sample across archetypes so GRPO trains evenly across all kernel families
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for t in train_tasks:
        by_arch.setdefault(t["archetype"], []).append(t)
    selected: list[dict[str, Any]] = []
    archs = sorted(by_arch.keys())
    for a in archs:
        rng.shuffle(by_arch[a])
    idx = 0
    while len(selected) < min(n_tasks, len(train_tasks)):
        a = archs[idx % len(archs)]
        if by_arch[a]:
            selected.append(by_arch[a].pop())
        idx += 1

    if num_shards > 1:
        selected = selected[shard_idx::num_shards]
    print(
        f"[GRPO-GEN] Selected {len(selected)} train tasks (shard {shard_idx}/{num_shards}) across {len(archs)} archetypes (G={num_generations}, engine={engine})"
    )

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if chat_template_path and Path(chat_template_path).is_file():
        tok.chat_template = Path(chat_template_path).read_text(encoding="utf-8")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    rendered_prompts = [
        tok.apply_chat_template(_build_prompt_messages(t), tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        for t in selected
    ]

    t0 = time.perf_counter()
    grouped_texts: list[list[str]] = []

    if engine == "vllm":
        if adapter:
            raise ValueError("engine='vllm' expects a merged model path (--model), not a separate --adapter")
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            max_model_len=6144,
            gpu_memory_utilization=0.90,
            enforce_eager=False,
        )
        stop_ids = [tid for tid in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot|>")) if isinstance(tid, int) and tid >= 0]
        params = SamplingParams(
            n=num_generations,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
            seed=seed,
            stop_token_ids=stop_ids or None,
            skip_special_tokens=False,
        )
        outputs = llm.generate(rendered_prompts, params)
        for out in outputs:
            group = []
            for cand in out.outputs:
                raw = cand.text
                clean = tok.decode(cand.token_ids, skip_special_tokens=True)
                group.append(_extract_user_channel(raw, clean))
            grouped_texts.append(group)
        elapsed = time.perf_counter() - t0
        print(f"[GRPO-GEN] vLLM generated {len(selected) * num_generations} rollouts in {elapsed:.1f}s", flush=True)
    else:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText

        cap_major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
        attn_impl = "flash_attention_4" if cap_major >= 10 else ("flash_attention_3" if cap_major == 9 else "sdpa")
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="cuda",
        )
        if adapter:
            model = PeftModel.from_pretrained(model, adapter)
            model = model.merge_and_unload()
        model.eval()

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        expanded_rendered = [rp for rp in rendered_prompts for _ in range(num_generations)]
        total = len(expanded_rendered)
        all_texts: list[str] = []
        for start in range(0, total, batch_size):
            chunk = expanded_rendered[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    pad_token_id=tok.pad_token_id,
                )
            for row in gen:
                raw = tok.decode(row[in_len:], skip_special_tokens=False)
                clean = tok.decode(row[in_len:], skip_special_tokens=True)
                all_texts.append(_extract_user_channel(raw, clean))
            done = min(start + batch_size, total)
            elapsed = time.perf_counter() - t0
            print(f"[GRPO-GEN] {done}/{total} rollouts generated ({elapsed:.1f}s)", flush=True)
        for i in range(len(selected)):
            grouped_texts.append(all_texts[i * num_generations : (i + 1) * num_generations])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for t, group_texts in zip(selected, grouped_texts, strict=True):
            rec = {
                "task_id": t["task_id"],
                "archetype": t["archetype"],
                "task": t,
                "prompt": _build_prompt_messages(t),
                "completions_text": group_texts,
            }
            f.write(json.dumps(rec) + "\n")
    print(f"[GRPO-GEN] Saved {len(selected)} groups ({len(selected) * num_generations} rollouts) to {out_path}")


def run_score_phase(
    *,
    raw_paths: list[Path],
    out_path: Path,
    backend: str,
    timeout_s: float,
    gpu_workers: int = 8,
    bench_iters: int = 12,
) -> None:
    rows: list[dict[str, Any]] = []
    for rp in raw_paths:
        rows.extend(json.loads(line) for line in rp.read_text(encoding="utf-8").splitlines() if line.strip())

    flat_pairs: list[tuple[dict[str, Any], str]] = []
    for r in rows:
        task_dict = r["task"]
        for text in r["completions_text"]:
            flat_pairs.append((task_dict, text))

    print(f"[GRPO-SCORE] Verifying {len(flat_pairs)} rollouts across {len(rows)} groups via backend={backend} (workers={gpu_workers})...", flush=True)
    t0 = time.perf_counter()
    if backend == "modal":
        from competition.ft_meta.modal_verifier import verify_many_on_modal

        results = verify_many_on_modal(flat_pairs, chunk_size=15, bench_iters=bench_iters, timeout_s=int(timeout_s))
    else:
        work = [(td, txt, bench_iters) for td, txt in flat_pairs]
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=gpu_workers) as pool:
            for i, res in enumerate(pool.map(_verify_one_worker, work), 1):
                results.append(res)
                if i % 100 == 0 or i == len(work):
                    n_ok = sum(r.get("correct", False) for r in results)
                    print(f"[GRPO-SCORE] {i}/{len(work)} ({time.perf_counter()-t0:.1f}s) | correct={n_ok} ({100*n_ok/i:.1f}%)", flush=True)
    elapsed = time.perf_counter() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept_groups = 0
    dropped_degenerate = 0
    total_correct = 0
    total_rollouts = 0
    speedups: list[float] = []

    cursor = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            completions: list[list[dict[str, str]]] = []
            rewards: list[float] = []
            for text in r["completions_text"]:
                res = results[cursor]
                cursor += 1
                rew = float(res["reward"])
                completions.append([{"role": "assistant", "content": text}])
                rewards.append(rew)
                total_rollouts += 1
                if res.get("correct"):
                    total_correct += 1
                    if res.get("speedup", 0.0) > 0:
                        speedups.append(float(res["speedup"]))

            if len(set(round(x, 6) for x in rewards)) < 2:
                dropped_degenerate += 1
                continue

            # Exact Halo OfflineGRPO schema: prompt (messages), completions (list of assistant message lists), rewards (list of floats)
            grpo_row = {
                "prompt": r["prompt"],
                "completions": completions,
                "rewards": rewards,
                "reasoning_effort": "low",
            }
            f.write(json.dumps(grpo_row) + "\n")
            kept_groups += 1

    mean_spd = sum(speedups) / max(len(speedups), 1)
    summary = {
        "total_groups": len(rows),
        "kept_non_degenerate_groups": kept_groups,
        "dropped_degenerate_groups": dropped_degenerate,
        "total_rollouts": total_rollouts,
        "correct_rollouts": total_correct,
        "correct_rate": total_correct / max(total_rollouts, 1),
        "mean_speedup_correct": mean_spd,
        "elapsed_s": elapsed,
    }
    print(f"[GRPO-SCORE] Done in {elapsed:.1f}s: {json.dumps(summary, indent=2)}")
    (out_path.parent / "grpo_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate & GPU-verify Offline GRPO rollouts for Glimmer-Triton-30B")
    parser.add_argument("--phase", choices=["generate", "score"], required=True)
    # Generate args
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    parser.add_argument("--tasks-path", type=Path, default=Path("/mnt/halo/ft_meta/data/train_tasks.jsonl"))
    parser.add_argument("--n-tasks", type=int, default=260)
    parser.add_argument("--num-generations", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    # Shared / score args
    parser.add_argument("--raw-path", type=Path, nargs="+", required=True)
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument("--backend", choices=["modal", "local"], default="local")
    parser.add_argument("--timeout", type=float, default=35.0)
    parser.add_argument("--gpu-workers", type=int, default=8)
    parser.add_argument("--bench-iters", type=int, default=12)
    args = parser.parse_args()

    if args.phase == "generate":
        rev = None if args.revision in ("", "none", "null") else args.revision
        run_generate_phase(
            model_id=args.model,
            revision=rev,
            adapter=args.adapter,
            chat_template_path=args.chat_template,
            tasks_path=args.tasks_path,
            out_path=args.raw_path[0],
            n_tasks=args.n_tasks,
            num_generations=args.num_generations,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            engine=args.engine,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
        )
    else:
        if args.out_path is None:
            raise ValueError("--out-path is required for --phase score")
        run_score_phase(
            raw_paths=args.raw_path,
            out_path=args.out_path,
            backend=args.backend,
            timeout_s=args.timeout,
            gpu_workers=args.gpu_workers,
            bench_iters=args.bench_iters,
        )


if __name__ == "__main__":
    main()
