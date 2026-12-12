set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_prereg_v3.tar.gz -C /tmp/ws && cd /tmp/ws
OUT=/mnt/halo/wrapup/v3 && mkdir -p "$OUT"
cand() { python -c "import json,sys; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates_v3.json'))['candidates'] if c['name']==sys.argv[1]][0])" "$1"; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for s in 42 100 2026; do
  cp /mnt/halo/wrapup/final/ood2_base_s$s.json "$OUT/ood2_base_s$s.json"
  cp /mnt/halo/wrapup/final/ood2_final_s$s.json "$OUT/ood2_soup_c_v2_s$s.json"
done
for NAME in sft_v3 grpo_v3_ep1 soup_v2v3_mid; do
  echo "=== $(date -u +%T) eval_ood2 $NAME"
  python -m competition.ft_meta.eval --adapter "$(cand $NAME)" --suite test --splits eval_ood2 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood2_${NAME}_s{seed}.json" || echo "FAILED $NAME"
done
echo "=== $(date -u +%T) select-v3"
python -m competition.ft_meta.summarize select-v3 --ood2-dir "$OUT" --dev-dir /mnt/halo/wrapup/dev --out "$OUT/selection_v3.json"
echo "=== $(date -u +%T) done"
