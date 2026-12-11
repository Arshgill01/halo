set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_final.tar.gz -C /tmp/ws && cd /tmp/ws
SOUP=$(python -c "import json; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates.json'))['candidates'] if c['name']=='soup_c_v2'][0])")
MERGED=/mnt/halo/final_adapter/Glimmer-Triton-30B-LoRA
OUT=/mnt/halo/wrapup/final && mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== $(date -u +%T) merge"
python -m competition.ft_meta.merge_lora_concat --adapter "$SOUP" --output-dir /tmp/merged || exit 1
echo "=== $(date -u +%T) equivalence"
python -m competition.ft_meta.check_adapter_equivalence --soup "$SOUP" --merged /tmp/merged --out "$OUT/equivalence.json" || { echo "EQUIVALENCE FAILED"; exit 1; }
echo "=== $(date -u +%T) eval_ood2 base"
python -m competition.ft_meta.eval --suite test --splits eval_ood2 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood2_base_s{seed}.json" || echo "FAILED base"
echo "=== $(date -u +%T) eval_ood2 final"
python -m competition.ft_meta.eval --adapter /tmp/merged --suite test --splits eval_ood2 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood2_final_s{seed}.json" || echo "FAILED final"
python -m competition.ft_meta.summarize compare --kind gkb --a "$OUT"/ood2_base_s*.json --b "$OUT"/ood2_final_s*.json --out "$OUT/ood2_compare.json" | head -80
echo "=== $(date -u +%T) copy adapter to bucket"
mkdir -p "$MERGED" && cp /tmp/merged/* "$MERGED"/ && ls -la "$MERGED"
echo "=== $(date -u +%T) done"
