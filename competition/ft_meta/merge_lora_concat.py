"""Store a weighted sum of LoRA adapters as one LoRA adapter, by concatenating their ranks.

    sum_i s_i * (alpha_i / r_i) * B_i @ A_i  ==  B_cat @ A_cat   with   A_cat = [A_1; ...; A_n],
                                                                     B_cat = [c_1 B_1, ..., c_n B_n],
                                                                     c_i = s_i * alpha_i / r_i

saved with r = lora_alpha = sum_i r_i (scaling 1). Merging the sum into the base weights gives the same
delta as merging the adapters one after another, which is how `eval.py --adapter a:s,b:t` applies them; a
GRPO adapter trained on a merged SFT model is part of the same sum. Runs on CPU:

    python -m competition.ft_meta.merge_lora_concat --adapter <dir>:0.5,<dir>:0.4 --output-dir <out>
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from competition.ft_meta.merge_soup import parse_adapter_specs

BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
REFUSED = ("use_dora", "use_rslora", "modules_to_save", "rank_pattern", "alpha_pattern")


def concat_adapters(specs: list[tuple[str, float]]) -> tuple[dict[str, torch.Tensor], dict]:
    configs, weights = [], []
    for path, _ in specs:
        cfg = json.loads((Path(path) / "adapter_config.json").read_text(encoding="utf-8"))
        bad = [k for k in REFUSED if cfg.get(k)]
        if bad or cfg.get("bias", "none") != "none" or cfg.get("peft_type") != "LORA":
            raise ValueError(f"{path}: cannot concatenate an adapter with {bad or cfg.get('bias') or cfg.get('peft_type')}")
        configs.append(cfg)
        weights.append(load_file(str(Path(path) / "adapter_model.safetensors")))
    key_sets = [frozenset(w) for w in weights]
    if any(k != key_sets[0] for k in key_sets):
        raise ValueError("Adapters do not hold the same tensors; refusing to concatenate")
    if any(c["target_modules"] != configs[0]["target_modules"] for c in configs):
        raise ValueError("Adapters target different modules")

    out: dict[str, torch.Tensor] = {}
    for key in sorted(key_sets[0]):
        if ".lora_A." in key:
            out[key] = torch.cat([w[key] for w in weights], dim=0)
        elif ".lora_B." in key:
            coefs = [s * c["lora_alpha"] / c["r"] for (_, s), c in zip(specs, configs, strict=True)]
            parts = [w[key].float() * coef for w, coef in zip(weights, coefs, strict=True)]
            out[key] = torch.cat(parts, dim=1).to(weights[0][key].dtype)
        else:
            raise ValueError(f"Unexpected tensor {key}")
    rank = sum(c["r"] for c in configs)
    cfg = dict(configs[0])
    cfg.update(r=rank, lora_alpha=rank, base_model_name_or_path=BASE_MODEL, revision=BASE_REVISION)
    return out, cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter", required=True, help="Comma-separated adapter_dir[:scale] specs")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    specs = parse_adapter_specs(args.adapter)
    tensors, cfg = concat_adapters(specs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    (args.output_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (args.output_dir / "soup.json").write_text(
        json.dumps({"sources": [{"adapter": p, "scale": s} for p, s in specs], "rank": cfg["r"]}, indent=2), encoding="utf-8"
    )
    template = Path(specs[0][0]) / "chat_template.jinja"
    if template.is_file():
        shutil.copy(template, args.output_dir / "chat_template.jinja")
    print(f"[merge_lora_concat] {len(specs)} adapters -> rank {cfg['r']} at {args.output_dir}")


if __name__ == "__main__":
    main()
