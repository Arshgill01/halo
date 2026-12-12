set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_prereg_v3.tar.gz -C /tmp/ws && cd /tmp/ws
OUT=/mnt/halo/wrapup/v3 && mkdir -p "$OUT"
cand() { python -c "import json,sys; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates_v3.json'))['candidates'] if c['name']==sys.argv[1]][0])" "$1"; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PICK=$(python -c "import json; print(json.load(open('$OUT/selection_v3.json'))['choice'] or '')")
[ -n "$PICK" ] || { echo "No pick: rule says stop"; exit 1; }
ADAPTER=$(cand "$PICK")
echo "=== $(date -u +%T) merge $PICK"
python -m competition.ft_meta.merge_lora_concat --adapter "$ADAPTER" --output-dir /tmp/merged || exit 1
echo "=== $(date -u +%T) equivalence"
python -m competition.ft_meta.check_adapter_equivalence --soup "$ADAPTER" --merged /tmp/merged --out "$OUT/equivalence_$PICK.json" || { echo "EQUIVALENCE FAILED"; exit 1; }
echo "=== $(date -u +%T) eval_ood3 base"
python -m competition.ft_meta.eval --suite test --splits eval_ood3 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood3_base_s{seed}.json" || echo "FAILED base"
echo "=== $(date -u +%T) eval_ood3 $PICK"
python -m competition.ft_meta.eval --adapter /tmp/merged --suite test --splits eval_ood3 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood3_pick_s{seed}.json" || echo "FAILED pick"
python -m competition.ft_meta.summarize compare --kind gkb --a "$OUT"/ood3_base_s*.json --b "$OUT"/ood3_pick_s*.json --out "$OUT/ood3_compare.json" | head -40
echo "=== $(date -u +%T) GSM8K $PICK"
python -m competition.ft_meta.eval --adapter /tmp/merged --suite none --gsm8k-n -1 --gsm8k-split test --gsm8k-batch-size 100 --out "$OUT/gsm8k_pick.json" || echo "FAILED gsm8k"
echo "=== $(date -u +%T) IFEval guard"
python -m competition.ft_meta.ifeval_guard --n 100 --out "$OUT/ifeval_base.json" || echo "FAILED ifeval base"
python -m competition.ft_meta.ifeval_guard --adapter /tmp/merged --n 100 --out "$OUT/ifeval_pick.json" || echo "FAILED ifeval pick"
echo "=== $(date -u +%T) copy adapter"
mkdir -p "/mnt/halo/final_adapter/v3_$PICK" && cp /tmp/merged/* "/mnt/halo/final_adapter/v3_$PICK/"
echo "=== $(date -u +%T) done"
