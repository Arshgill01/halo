"""One-command reproducible evaluation for Glimmer-Triton-30B (ft-meta).

Scores any model (base meta-models/Muse-Glimmer-30B or a LoRA fine-tune) on:
1. GlimmerKernelBench held-out eval (60 unseen tasks: 30 eval_id + 30 eval_ood from 6 unseen kernel archetypes),
   verified deterministically on local CUDA GPU via Triton JIT compile + 3-shape assert_close + CUDA-event speedup.
2. General capability regression check (GSM8K 100-item test subset).

Designed to run identically on base and trained checkpoints inside the public Halo image on 1 GPU,
with deterministic `--seed` support for multi-seed judging.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from competition.ft_meta.tasks import (
    SYSTEM_PROMPT,
    KernelTask,
    generate_benchmark_splits,
    load_tasks_jsonl,
)
from competition.ft_meta.verifier import verify_kernel_on_gpu

GSM8K_ANS_RE = re.compile(r"####\s*([-+]?\d[\d,\.]*)")
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _extract_last_number(text: str) -> str | None:
    m = GSM8K_ANS_RE.search(text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = NUM_RE.findall(text)
    if not nums:
        return None
    return nums[-1].replace(",", "").strip()


def _load_model_and_tokenizer(
    model_id: str,
    revision: str | None,
    adapter: str | None,
    chat_template_path: str | None,
) -> tuple[Any, Any]:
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
    return model, tok


def _extract_user_channel(raw_text: str, clean_fallback: str) -> str:
    """Extract the final assistant ``to=user`` message from Muse-Glimmer channel tokens."""
    marker = "to=user<|message|>"
    if marker in raw_text:
        tail = raw_text.rsplit(marker, 1)[-1]
        for tok_str in ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|endoftext|>"):
            tail = tail.split(tok_str, 1)[0]
        return tail.strip()
    return clean_fallback.strip()


def _generate_batch(
    model: Any,
    tok: Any,
    prompts: list[list[dict[str, str]]],
    *,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    batch_size: int,
    reasoning_effort: str = "low",
) -> list[str]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rendered = [
        tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        for msgs in prompts
    ]
    outputs: list[str] = []
    do_sample = temperature > 0.0
    for start in range(0, len(rendered), batch_size):
        chunk = rendered[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.95 if do_sample else None,
                pad_token_id=tok.pad_token_id,
            )
        for row in gen:
            raw = tok.decode(row[in_len:], skip_special_tokens=False)
            clean = tok.decode(row[in_len:], skip_special_tokens=True)
            outputs.append(_extract_user_channel(raw, clean))
    return outputs


def _eval_gsm8k(
    model: Any,
    tok: Any,
    *,
    n_items: int,
    seed: int,
    batch_size: int,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n_items}]")
    prompts = [
        [
            {"role": "system", "content": "Solve the math problem step by step and end your final line with `#### <answer>`."},
            {"role": "user", "content": row["question"]},
        ]
        for row in ds
    ]
    preds = _generate_batch(
        model,
        tok,
        prompts,
        max_new_tokens=1024,
        temperature=0.0,
        seed=seed,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
    )
    correct = 0
    for row, pred in zip(ds, preds, strict=True):
        gold = _extract_last_number(row["answer"])
        got = _extract_last_number(pred)
        if gold is not None and got is not None:
            try:
                if abs(float(gold) - float(got)) < 1e-4:
                    correct += 1
            except ValueError:
                if gold == got:
                    correct += 1
    return {"gsm8k_n": len(ds), "gsm8k_correct": correct, "gsm8k_acc": round(correct / max(1, len(ds)), 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path or HF Hub repo ID.")
    parser.add_argument("--eval-tasks", type=Path, default=None, help="Optional eval_tasks.jsonl; generates canonical split if omitted.")
    parser.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--gsm8k-n", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.eval_tasks and args.eval_tasks.is_file():
        eval_tasks: list[KernelTask] = load_tasks_jsonl(args.eval_tasks)
    else:
        _, eval_tasks = generate_benchmark_splits()

    rev = None if args.revision in ("", "none", "null") else args.revision
    model, tok = _load_model_and_tokenizer(args.model, rev, args.adapter, args.chat_template)

    # 1. Generate Triton kernels for all held-out tasks
    kernel_prompts = [
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t.prompt}]
        for t in eval_tasks
    ]
    responses = _generate_batch(
        model,
        tok,
        kernel_prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
        batch_size=args.batch_size,
        reasoning_effort=args.reasoning_effort,
    )

    # 2. General regression check before freeing model for clean GPU benchmarking
    gsm8k_metrics = (
        _eval_gsm8k(
            model,
            tok,
            n_items=args.gsm8k_n,
            seed=args.seed,
            batch_size=max(16, args.batch_size),
            reasoning_effort=args.reasoning_effort,
        )
        if args.gsm8k_n > 0
        else {}
    )

    # Free model weights from GPU before Triton execution + CUDA-event latency benchmarking
    del model
    torch.cuda.empty_cache()

    # 3. Deterministic GPU execution + accuracy + CUDA-event speedup verification
    per_task: list[dict[str, Any]] = []
    for task, resp in zip(eval_tasks, responses, strict=True):
        res = verify_kernel_on_gpu(task, resp, timeout_s=35, bench_iters=25)
        rec = res.to_dict()
        rec["split"] = task.split
        rec["archetype"] = task.archetype
        rec["response"] = resp
        per_task.append(rec)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        comp = sum(r["compiled"] for r in rows)
        corr = sum(r["correct"] for r in rows)
        fast12 = sum(r["correct"] and r["speedup"] >= 1.2 for r in rows)
        sp = [r["speedup"] for r in rows if r["correct"] and r["speedup"] > 0]
        geo = math.exp(sum(math.log(s) for s in sp) / len(sp)) if sp else 0.0
        mean_rew = sum(r["reward"] for r in rows) / n
        return {
            "n": len(rows),
            "compile_at_1": round(comp / n, 4),
            "correct_at_1": round(corr / n, 4),
            "fast_1_2x_at_1": round(fast12 / n, 4),
            "geo_speedup_correct": round(geo, 3),
            "mean_reward": round(mean_rew, 4),
        }

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "seed": args.seed,
        "temperature": args.temperature,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "overall": _agg(per_task),
        "eval_id": _agg([r for r in per_task if r["split"] == "eval_id"]),
        "eval_ood": _agg([r for r in per_task if r["split"] == "eval_ood"]),
        **gsm8k_metrics,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "tasks": per_task}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
