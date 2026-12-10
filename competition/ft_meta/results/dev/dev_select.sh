set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_prereg_v2.tar.gz -C /tmp/ws && cd /tmp/ws
OUT=/mnt/halo/wrapup/dev && mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== $(date -u +%T) base GSM8K train[:200]"
python -m competition.ft_meta.eval --suite none --gsm8k-n 200 --gsm8k-split train --gsm8k-batch-size 100 --out "$OUT/base_gsm8k_train.json" || echo "FAILED base"
python -c "import json; [print(c['name'] + '\t' + c['adapter']) for c in json.load(open('competition/ft_meta/data/candidates.json'))['candidates']]" > /tmp/cands.tsv
while IFS=$'\t' read -r NAME ADAPTER; do
  echo "=== $(date -u +%T) candidate $NAME"
  python -m competition.ft_meta.eval --adapter "$ADAPTER" --suite dev --seed 42 --batch-size 48 \
    --gsm8k-n 200 --gsm8k-split train --gsm8k-batch-size 100 \
    --verify-workers 6 --bench-iters 0 --verify-timeout 60 --out "$OUT/dev_$NAME.json" || echo "FAILED $NAME"
done < /tmp/cands.tsv
echo "=== $(date -u +%T) selection"
python -m competition.ft_meta.summarize select --dev-dir "$OUT" --base-gsm8k "$OUT/base_gsm8k_train.json" --out "$OUT/selection.json"
echo "=== $(date -u +%T) done"
