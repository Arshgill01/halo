set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_prereg_v4_scale.tar.gz -C /tmp/ws && cd /tmp/ws
OUT=/mnt/halo/wrapup/v4 && mkdir -p "$OUT"
cand() { python -c "import json,sys; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates_v3.json'))['candidates'] if c['name']==sys.argv[1]][0])" "$1"; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SFT=$(cand sft_v3)
cp /mnt/halo/wrapup/v3x/ifeval_base.json "$OUT/ifeval_base.json"
cp /mnt/halo/wrapup/dev/base_gsm8k_train.json "$OUT/base_gsm8k_train.json"
cp -r /mnt/halo/final_adapter/v3x_sft_v3 /tmp/s100
for S in 0.5 0.25; do
  TAG=s$(python -c "import sys; print(f'{round(float(sys.argv[1])*100):03d}')" "$S")
  echo "=== $(date -u +%T) build sft_v3 at strength $S -> $TAG"
  python -m competition.ft_meta.merge_lora_concat --adapter "$SFT:$S" --output-dir /tmp/$TAG || exit 1
  python - "$SFT" /tmp/$TAG "$S" <<'PY' || exit 1
import json, sys
from safetensors.torch import load_file
src, dst, s = sys.argv[1], sys.argv[2], float(sys.argv[3])
a, b = load_file(f"{src}/adapter_model.safetensors"), load_file(f"{dst}/adapter_model.safetensors")
ca, cb = json.load(open(f"{src}/adapter_config.json")), json.load(open(f"{dst}/adapter_config.json"))
k = s * ca["lora_alpha"] / ca["r"]
assert cb["lora_alpha"] / cb["r"] == 1.0 and set(a) == set(b)
bad = [n for n in a if not ((b[n] == a[n]).all() if ".lora_A." in n else (b[n].float() == a[n].float() * k).all())]
assert not bad, bad[:3]
print(f"scaled adapter check: {len(a)} tensors, effective strength {s} exact (B x {k})")
PY
done
for TAG in s050 s025; do
  echo "=== $(date -u +%T) IFEval $TAG"
  python -m competition.ft_meta.ifeval_guard --adapter /tmp/$TAG --n 100 --out "$OUT/ifeval_sft_v3_$TAG.json" || echo "FAILED"
done
for TAG in s050 s025; do
  echo "=== $(date -u +%T) GSM8K train[:200] $TAG"
  python -m competition.ft_meta.eval --adapter /tmp/$TAG --suite none --gsm8k-n 200 --gsm8k-split train --gsm8k-batch-size 100 --out "$OUT/gsm8k_train_sft_v3_$TAG.json" || echo "FAILED"
done
echo "=== $(date -u +%T) ship-scale"
python -m competition.ft_meta.summarize ship-scale --run-dir "$OUT" --base-ifeval "$OUT/ifeval_base.json" --base-gsm8k-train "$OUT/base_gsm8k_train.json" --out "$OUT/ship_scale.json" | tail -4
for TAG in s050 s025; do mkdir -p /mnt/halo/final_adapter/v4_sft_v3_$TAG && cp /tmp/$TAG/* /mnt/halo/final_adapter/v4_sft_v3_$TAG/; done
echo "=== $(date -u +%T) eval_ood3 s050"
python -m competition.ft_meta.eval --adapter /tmp/s050 --suite test --splits eval_ood3 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood3_sft_v3_s050_s{seed}.json" || echo "FAILED"
for TAG in s100 s050 s025; do
  echo "=== $(date -u +%T) eval_id $TAG"
  python -m competition.ft_meta.eval --adapter /tmp/$TAG --suite test --splits eval_id --seeds 42,100,2026 --batch-size 48 --out "$OUT/id_sft_v3_${TAG}_s{seed}.json" || echo "FAILED"
done
echo "=== $(date -u +%T) eval_ood3 s025"
python -m competition.ft_meta.eval --adapter /tmp/s025 --suite test --splits eval_ood3 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood3_sft_v3_s025_s{seed}.json" || echo "FAILED"
echo "=== $(date -u +%T) done"
