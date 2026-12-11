"""Check that a concatenated adapter (merge_lora_concat.py) equals the weighted adapter sum it was built from.

Two checks. Weights: the delta of every adapted module, in fp32. Logits, over every position of 8 fixed
prompts (4 dev-split kernel prompts, 2 math, 2 general), of the base model with:
- `exact`: every module's summed delta added in fp32 and rounded to bf16 once (the reference);
- `soup`: the source adapters merged one after another, as `eval.py --adapter a:s,b:t` does (one bf16
  rounding per adapter);
- `soup_reversed`: the same adapters merged in reverse order, which differs from `soup` only by bf16
  rounding (the noise floor);
- `concat`: the concatenated adapter, merged once.
Passes when `concat` agrees with `exact` at least as often as `soup` does, and on the last token of every
prompt. Exits 1 otherwise. Needs one GPU:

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


def add_exact_delta(model: torch.nn.Module, specs: list[tuple[str, float]]) -> None:
    """Add the summed delta of every adapted module in fp32 and round to bf16 once."""
    srcs = [(load_file(str(Path(p) / "adapter_model.safetensors")), s * c["lora_alpha"] / c["r"])
            for (p, s), c in zip(specs, [json.loads((Path(p) / "adapter_config.json").read_text()) for p, _ in specs], strict=True)]
    for key in sorted(k for k in srcs[0][0] if ".lora_A." in k):
        bkey = key.replace(".lora_A.", ".lora_B.")
        name = key.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
        weight = model.get_parameter(name)
        delta = sum(c * w[bkey].cuda().float() @ w[key].cuda().float() for w, c in srcs)
        weight.copy_((weight.float() + delta).to(weight.dtype))


@torch.no_grad()
def logits(adapter: str | None, exact_specs: list[tuple[str, float]] | None = None) -> list[torch.Tensor]:
    model, tok = _load_model_and_tokenizer(BASE_MODEL, BASE_REVISION, adapter, TEMPLATE)
    if exact_specs:
        add_exact_delta(model, exact_specs)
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
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    specs = parse_adapter_specs(args.soup)
    report: dict = {"gpu": gpu_name(), "soup": args.soup, "merged": str(args.merged), "weights": weight_check(specs, args.merged)}
    runs = {
        "exact": logits(None, specs),
        "soup": logits(args.soup),
        "soup_reversed": logits(",".join(f"{p}:{s}" for p, s in reversed(specs))),
        "concat": logits(str(args.merged)),
    }
    pairs = {}
    for a, b in (("concat", "exact"), ("soup", "exact"), ("soup_reversed", "exact"), ("soup", "soup_reversed"), ("concat", "soup")):
        per_prompt = []
        for la, lb in zip(runs[a], runs[b], strict=True):
            agree = (la.argmax(-1) == lb.argmax(-1)).float()
            per_prompt.append({"tokens": la.shape[0], "max_abs": (la - lb).abs().max().item(),
                               "argmax_agreement": agree.mean().item(), "last_token_argmax_equal": bool(agree[-1].item())})
        total = sum(p["tokens"] for p in per_prompt)
        pairs[f"{a}_vs_{b}"] = {
            "tokens": total,
            "max_abs": max(p["max_abs"] for p in per_prompt),
            "argmax_agreement": sum(p["argmax_agreement"] * p["tokens"] for p in per_prompt) / total,
            "last_token_argmax_equal": sum(p["last_token_argmax_equal"] for p in per_prompt),
            "prompts": per_prompt,
        }
    report["logits"] = pairs
    ce, se = pairs["concat_vs_exact"], pairs["soup_vs_exact"]
    report["pass"] = ce["argmax_agreement"] >= se["argmax_agreement"] and ce["last_token_argmax_equal"] == len(ce["prompts"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    brief = {k: {m: v[m] for m in ("max_abs", "argmax_agreement", "last_token_argmax_equal")} for k, v in pairs.items()}
    print(json.dumps({"weights": report["weights"], "logits": brief, "pass": report["pass"]}, indent=2))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
