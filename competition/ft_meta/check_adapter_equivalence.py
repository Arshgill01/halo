"""Check that a concatenated adapter (merge_lora_concat.py) equals the weighted adapter sum it was built from.

Two checks: the weight delta of every adapted module in fp32, and the logits of the base model with each
merged in, over every position of 8 fixed prompts (4 dev-split kernel prompts, 2 math, 2 general).
Exits 1 if the argmax agreement is under --min-agreement. Needs one GPU:

    python -m competition.ft_meta.check_adapter_equivalence --soup <dir>:0.5,<dir>:0.4 --merged <dir> --out eq.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from competition.ft_meta.eval import _load_model_and_tokenizer, gpu_name, load_train_fingerprints
from competition.ft_meta.merge_lora_concat import BASE_MODEL, BASE_REVISION
from competition.ft_meta.merge_soup import parse_adapter_specs
from competition.ft_meta.tasks import SYSTEM_PROMPT, generate_dev_tasks

TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def prompts() -> list[list[dict[str, str]]]:
    kernels = [
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t.prompt}]
        for t in generate_dev_tasks(exclude_fps=load_train_fingerprints())[:4]
    ]
    other = [
        "A train travels 180 km in 2.5 hours. At the same speed, how far does it go in 4 hours?",
        "Sara buys 3 notebooks at $4.50 each and pays with a $20 bill. How much change does she get?",
        "Explain in two sentences what a hash map is.",
        "Write a haiku about winter mornings.",
    ]
    return kernels + [[{"role": "user", "content": q}] for q in other]


def weight_check(specs: list[tuple[str, float]], merged: Path) -> dict[str, float]:
    srcs = [(load_file(str(Path(p) / "adapter_model.safetensors")), s * c["lora_alpha"] / c["r"])
            for (p, s), c in zip(specs, [json.loads((Path(p) / "adapter_config.json").read_text()) for p, _ in specs], strict=True)]
    cat = load_file(str(merged / "adapter_model.safetensors"))
    cfg = json.loads((merged / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    worst_abs, worst_rel, n = 0.0, 0.0, 0
    for key in sorted(k for k in cat if ".lora_A." in k):
        bkey = key.replace(".lora_A.", ".lora_B.")
        ref = sum(c * w[bkey].cuda().float() @ w[key].cuda().float() for w, c in srcs)
        got = scale * cat[bkey].cuda().float() @ cat[key].cuda().float()
        diff = (got - ref).abs().max().item()
        worst_abs = max(worst_abs, diff)
        worst_rel = max(worst_rel, diff / max(ref.abs().max().item(), 1e-12))
        n += 1
    return {"modules": n, "max_abs_delta_diff": worst_abs, "max_rel_delta_diff": worst_rel}


@torch.inference_mode()
def logits(adapter: str) -> list[torch.Tensor]:
    model, tok = _load_model_and_tokenizer(BASE_MODEL, BASE_REVISION, adapter, TEMPLATE)
    out = []
    for msgs in prompts():
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        ids = tok(text, return_tensors="pt").to("cuda")
        out.append(model(**ids).logits[0].float().cpu())
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soup", required=True)
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--min-agreement", type=float, default=0.99)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    specs = parse_adapter_specs(args.soup)
    report: dict = {"gpu": gpu_name(), "soup": args.soup, "merged": str(args.merged), "weights": weight_check(specs, args.merged)}
    a, b = logits(args.soup), logits(str(args.merged))
    per_prompt = []
    for la, lb in zip(a, b, strict=True):
        agree = (la.argmax(-1) == lb.argmax(-1)).float()
        per_prompt.append(
            {"tokens": la.shape[0], "max_abs": (la - lb).abs().max().item(), "argmax_agreement": agree.mean().item(),
             "last_token_argmax_equal": bool(agree[-1].item())}
        )
    total = sum(p["tokens"] for p in per_prompt)
    report["logits"] = {
        "prompts": per_prompt,
        "tokens": total,
        "max_abs": max(p["max_abs"] for p in per_prompt),
        "argmax_agreement": sum(p["argmax_agreement"] * p["tokens"] for p in per_prompt) / total,
        "last_token_argmax_equal": sum(p["last_token_argmax_equal"] for p in per_prompt),
    }
    report["pass"] = report["logits"]["argmax_agreement"] >= args.min_agreement
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "logits"} | {"logits": {k: v for k, v in report["logits"].items() if k != "prompts"}}, indent=2))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
