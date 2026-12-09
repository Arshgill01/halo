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
from competition.ft_meta.verifier import extract_python_code, verify_kernel_on_gpu


def _build_repair_feedback(res: dict[str, Any]) -> str:
    if not res["compiled"]:
        return (
            f"Your Triton kernel failed to compile or run on CUDA with:\n"
            f"```\n{res.get('error', 'unknown')[:1000]}\n```\n"
            f"Fix the bug and return a complete, working ```python ... ``` implementation of `triton_fn`."
        )
    if not res["correct"]:
        return (
            f"Your Triton kernel compiled but failed numerical parity against `ref_fn`:\n"
            f"```\n{res.get('error', 'mismatch')[:1000]}\n```\n"
            f"Check fp32 reduction/accumulation, strides, non-power-of-2 boundary masks, and exact formula parity. "
            f"Return the corrected ```python ... ``` implementation."
        )
    return (
        f"Your kernel is correct ({res['speedup']:.2f}x speedup). Optimize memory coalescing/fusion further "
        f"and return the improved ```python ... ``` implementation."
    )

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
        for spec in [a.strip() for a in adapter.split(",") if a.strip()]:
            ad, scale = spec, 1.0
            if ":" in spec:
                head, tail = spec.rsplit(":", 1)
                try:
                    scale = float(tail)
                    ad = head
                except ValueError:
                    pass
            model = PeftModel.from_pretrained(model, ad)
            if scale != 1.0:
                for mod in model.modules():
                    if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                        for k in mod.scaling:
                            mod.scaling[k] *= scale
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
    parser.add_argument("--repair-turns", type=int, default=0, help="Optional compiler/verifier self-repair turns (e.g. 1 for repair@2).")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.eval_tasks and args.eval_tasks.is_file():
        eval_tasks: list[KernelTask] = load_tasks_jsonl(args.eval_tasks)
    else:
        _, eval_tasks = generate_benchmark_splits()

    rev = None if args.revision in ("", "none", "null") else args.revision
    model, tok = _load_model_and_tokenizer(args.model, rev, args.adapter, args.chat_template)

    # 1. Generate Triton kernels for all held-out tasks (pass@1)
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

    if args.repair_turns == 0:
        # Free model weights from GPU before Triton execution + CUDA-event latency benchmarking
        del model
        torch.cuda.empty_cache()

    # 3. Deterministic GPU execution + accuracy + CUDA-event speedup verification (pass@1)
    per_task: list[dict[str, Any]] = []
    for task, resp in zip(eval_tasks, responses, strict=True):
        res = verify_kernel_on_gpu(task, resp, timeout_s=35, bench_iters=25)
        rec = res.to_dict()
        rec["split"] = task.split
        rec["archetype"] = task.archetype
        rec["response"] = resp
        per_task.append(rec)

    # 4. Optional compiler-in-the-loop self-repair turns (repair@2, ...)
    repair_per_task: list[dict[str, Any]] | None = None
    if args.repair_turns > 0:
        current = [dict(r) for r in per_task]
        histories = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": t.prompt},
                {"role": "assistant", "content": f"```python\n{extract_python_code(resp) or resp[:4000]}\n```"},
            ]
            for t, resp in zip(eval_tasks, responses, strict=True)
        ]
        for turn in range(1, args.repair_turns + 1):
            fail_indices = [i for i, r in enumerate(current) if not r["correct"]]
            if not fail_indices:
                break
            repair_prompts = [
                histories[i] + [{"role": "user", "content": _build_repair_feedback(current[i])}]
                for i in fail_indices
            ]
            rep_responses = _generate_batch(
                model,
                tok,
                repair_prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                seed=args.seed + 1000 * turn,
                batch_size=args.batch_size,
                reasoning_effort=args.reasoning_effort,
            )
            for idx, rep_resp in zip(fail_indices, rep_responses, strict=True):
                res2 = verify_kernel_on_gpu(eval_tasks[idx], rep_resp, timeout_s=35, bench_iters=25)
                rec2 = res2.to_dict()
                rec2["split"] = eval_tasks[idx].split
                rec2["archetype"] = eval_tasks[idx].archetype
                rec2["response"] = rep_resp
                rec2["repaired_at_turn"] = turn
                histories[idx].append({"role": "user", "content": _build_repair_feedback(current[idx])})
                histories[idx].append({"role": "assistant", "content": f"```python\n{extract_python_code(rep_resp) or rep_resp[:4000]}\n```"})
                if rec2["correct"] or (rec2["compiled"] and not current[idx]["compiled"]):
                    current[idx] = rec2
        del model
        torch.cuda.empty_cache()
        repair_per_task = current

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
        "repair_turns": args.repair_turns,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "overall": _agg(per_task),
        "eval_id": _agg([r for r in per_task if r["split"] == "eval_id"]),
        "eval_ood": _agg([r for r in per_task if r["split"] == "eval_ood"]),
        **gsm8k_metrics,
    }
    if repair_per_task is not None:
        summary["repair_overall"] = _agg(repair_per_task)
        summary["repair_eval_id"] = _agg([r for r in repair_per_task if r["split"] == "eval_id"])
        summary["repair_eval_ood"] = _agg([r for r in repair_per_task if r["split"] == "eval_ood"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"summary": summary, "tasks": per_task}
    if repair_per_task is not None:
        payload["repair_tasks"] = repair_per_task
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
