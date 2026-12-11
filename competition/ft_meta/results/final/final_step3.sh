set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_final.tar.gz -C /tmp/ws && cd /tmp/ws
SOUP=$(python -c "import json; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates.json'))['candidates'] if c['name']=='soup_c_v2'][0])")
MERGED=/mnt/halo/final_adapter/Glimmer-Triton-30B-LoRA
OUT=/mnt/halo/wrapup/final && mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cp -r "$MERGED" /tmp/merged
N=${GSM8K_N:--1}
echo "=== $(date -u +%T) GSM8K test n=$N base"
python -m competition.ft_meta.eval --suite none --gsm8k-n "$N" --gsm8k-split test --gsm8k-batch-size 100 --out "$OUT/gsm8k_base.json" || echo "FAILED base"
echo "=== $(date -u +%T) GSM8K test n=$N final"
python -m competition.ft_meta.eval --adapter /tmp/merged --suite none --gsm8k-n "$N" --gsm8k-split test --gsm8k-batch-size 100 --out "$OUT/gsm8k_final.json" || echo "FAILED final"
echo "=== $(date -u +%T) done"
