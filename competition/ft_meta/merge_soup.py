"""Merge one or more weighted PEFT LoRA adapters into a standalone BF16 HuggingFace model directory.

Supports the same ``path:scale,path2:scale2`` syntax as ``competition.ft_meta.eval`` so any
winning LoRA soup (e.g. damped RL or multi-checkpoint weight-space interpolation) can be
exported as a clean, standalone ``AutoModelForImageTextToText`` checkpoint with zero PEFT
runtime dependency.

Usage:
    python -m competition.ft_meta.merge_soup \
      --model meta-models/Muse-Glimmer-30B \
      --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
      --adapter /mnt/halo/v1_adapters/sft_ep2/checkpoint-106:1.0,/mnt/halo/v1_adapters/grpo_ep1/checkpoint-86:0.6 \
      --output-dir /tmp/glimmer_triton_30b_final
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer


def parse_adapter_specs(adapter_str: str) -> list[tuple[str, float]]:
    specs: list[tuple[str, float]] = []
    for raw in [a.strip() for a in adapter_str.split(",") if a.strip()]:
        path, scale = raw, 1.0
        if ":" in raw:
            head, tail = raw.rsplit(":", 1)
            try:
                scale = float(tail)
                path = head
            except ValueError:
                pass
        specs.append((path, scale))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge weighted PEFT LoRA soup into a standalone BF16 model")
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    parser.add_argument("--adapter", required=True, help="Comma-separated adapter_dir[:scale] specs")
    parser.add_argument(
        "--chat-template",
        default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    rev = None if args.revision in ("", "none", "None") else args.revision
    specs = parse_adapter_specs(args.adapter)
    if not specs:
        raise ValueError("No valid adapter specs provided")

    print(f"[merge_soup] Loading base model {args.model} (rev={rev}) in bfloat16 on CUDA...")
    tok = AutoTokenizer.from_pretrained(args.model, revision=rev)
    if args.chat_template and Path(args.chat_template).is_file():
        tok.chat_template = Path(args.chat_template).read_text(encoding="utf-8")

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=rev,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    for path, scale in specs:
        print(f"[merge_soup] Merging {path} (scale={scale})")
        model = PeftModel.from_pretrained(model, path)
        if scale != 1.0:
            for mod in model.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in mod.scaling:
                        mod.scaling[k] *= scale
        model = model.merge_and_unload()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge_soup] Saving standalone BF16 checkpoint to {out_dir}...")
    model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(out_dir)
    print(f"[merge_soup] Done! Shards written to {out_dir}")


if __name__ == "__main__":
    main()
