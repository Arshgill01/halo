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
import json
import random
import time
from pathlib import Path
from typing import Any

from competition.ft_meta.tasks import SYSTEM_PROMPT, KernelTask, load_tasks_jsonl


def _build_prompt_messages(task: KernelTask) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]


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
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tasks = load_tasks_jsonl(tasks_path)
    # Safety: never include held-out eval splits in GRPO rollouts
    train_tasks = [t for t in tasks if t.split == "train"]
    if not train_tasks:
        raise ValueError(f"No split='train' tasks found in {tasks_path}")

    rng = random.Random(seed)
    # Stratified sample across archetypes so GRPO trains evenly across all 13 kernel families
    by_arch: dict[str, list[KernelTask]] = {}
    for t in train_tasks:
        by_arch.setdefault(t.archetype, []).append(t)
    selected: list[KernelTask] = []
    archs = sorted(by_arch.keys())
    for a in archs:
        rng.shuffle(by_arch[a])
    idx = 0
    while len(selected) < min(n_tasks, len(train_tasks)):
        a = archs[idx % len(archs)]
        if by_arch[a]:
            selected.append(by_arch[a].pop())
        idx += 1

    print(f"[GRPO-GEN] Selected {len(selected)} train tasks across {len(archs)} archetypes (G={num_generations})")

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if chat_template_path and Path(chat_template_path).is_file():
        tok.chat_template = Path(chat_template_path).read_text(encoding="utf-8")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_4",
        device_map="cuda",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.eval()

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Expand each prompt G times so batched decoding samples G independent trajectories
    expanded_tasks: list[KernelTask] = []
    expanded_rendered: list[str] = []
    for t in selected:
        msgs = _build_prompt_messages(t)
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        for _ in range(num_generations):
            expanded_tasks.append(t)
            expanded_rendered.append(rendered)

    total = len(expanded_rendered)
    all_texts: list[str] = []
    t0 = time.perf_counter()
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
            marker = "to=user<|message|>"
            if marker in raw:
                tail = raw.rsplit(marker, 1)[-1]
                for tok_str in ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|endoftext|>"):
                    tail = tail.split(tok_str, 1)[0]
                all_texts.append(tail.strip())
            else:
                all_texts.append(clean.strip())
        done = min(start + batch_size, total)
        elapsed = time.perf_counter() - t0
        print(f"[GRPO-GEN] {done}/{total} rollouts generated ({elapsed:.1f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, t in enumerate(selected):
            group_texts = all_texts[i * num_generations : (i + 1) * num_generations]
            rec = {
                "task_id": t.task_id,
                "archetype": t.archetype,
                "reference_code": t.reference_code,
                "prompt": _build_prompt_messages(t),
                "completions_text": group_texts,
            }
            f.write(json.dumps(rec) + "\n")
    print(f"[GRPO-GEN] Saved {len(selected)} groups ({total} rollouts) to {out_path}")


def run_score_phase(
    *,
    raw_path: Path,
    out_path: Path,
    backend: str,
    timeout_s: float,
) -> None:
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    flat_items: list[dict[str, Any]] = []
    for r in rows:
        for g_idx, text in enumerate(r["completions_text"]):
            flat_items.append(
                {
                    "task_id": f"{r['task_id']}__g{g_idx}",
                    "reference_code": r["reference_code"],
                    "candidate_text": text,
                }
            )

    print(f"[GRPO-SCORE] Verifying {len(flat_items)} rollouts across {len(rows)} groups via backend={backend}...")
    t0 = time.perf_counter()
    if backend == "modal":
        from competition.ft_meta.modal_verifier import verify_batch_modal

        results = verify_batch_modal(flat_items, timeout_s=timeout_s)
    else:
        from competition.ft_meta.verifier import verify_kernel_on_gpu

        results = [
            verify_kernel_on_gpu(
                KernelTask(
                    task_id=it["task_id"],
                    archetype="grpo",
                    split="train",
                    prompt="",
                    reference_code=it["reference_code"],
                    params={},
                ),
                it["candidate_text"],
                timeout_s=int(timeout_s),
            ).to_dict()
            for it in flat_items
        ]
    elapsed = time.perf_counter() - t0
    by_id = {res["task_id"]: res for res in results}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept_groups = 0
    dropped_degenerate = 0
    total_correct = 0
    total_rollouts = 0
    speedups: list[float] = []

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            completions: list[list[dict[str, str]]] = []
            rewards: list[float] = []
            for g_idx, text in enumerate(r["completions_text"]):
                res = by_id[f"{r['task_id']}__g{g_idx}"]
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
    # Shared / score args
    parser.add_argument("--raw-path", type=Path, required=True)
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument("--backend", choices=["modal", "local"], default="modal")
    parser.add_argument("--timeout", type=float, default=45.0)
    args = parser.parse_args()

    if args.phase == "generate":
        rev = None if args.revision in ("", "none", "null") else args.revision
        run_generate_phase(
            model_id=args.model,
            revision=rev,
            adapter=args.adapter,
            chat_template_path=args.chat_template,
            tasks_path=args.tasks_path,
            out_path=args.raw_path,
            n_tasks=args.n_tasks,
            num_generations=args.num_generations,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )
    else:
        if args.out_path is None:
            raise ValueError("--out-path is required for --phase score")
        run_score_phase(
            raw_path=args.raw_path,
            out_path=args.out_path,
            backend=args.backend,
            timeout_s=args.timeout,
        )


if __name__ == "__main__":
    main()
