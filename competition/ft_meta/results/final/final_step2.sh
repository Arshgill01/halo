set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_final.tar.gz -C /tmp/ws && cd /tmp/ws
SOUP=$(python -c "import json; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates.json'))['candidates'] if c['name']=='soup_c_v2'][0])")
MERGED=/mnt/halo/final_adapter/Glimmer-Triton-30B-LoRA
OUT=/mnt/halo/wrapup/final && mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cp -r "$MERGED" /tmp/merged
echo "=== $(date -u +%T) KernelBench L1 base"
python -m competition.ft_meta.eval_kernelbench --seeds 42,100,2026 --repair-turns 0 --batch-size 48 --out "$OUT/kb_base_s{seed}.json" || echo "FAILED base"
echo "=== $(date -u +%T) KernelBench L1 final"
python -m competition.ft_meta.eval_kernelbench --adapter /tmp/merged --seeds 42,100,2026 --repair-turns 0 --batch-size 48 --out "$OUT/kb_final_s{seed}.json" || echo "FAILED final"
python -m competition.ft_meta.summarize compare --kind kb --a "$OUT"/kb_base_s*.json --b "$OUT"/kb_final_s*.json --out "$OUT/kb_compare.json" | head -60
echo "=== $(date -u +%T) done"
