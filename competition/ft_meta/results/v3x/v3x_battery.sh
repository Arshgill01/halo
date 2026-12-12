set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_prereg_v3_explore.tar.gz -C /tmp/ws && cd /tmp/ws
OUT=/mnt/halo/wrapup/v3x && mkdir -p "$OUT"
cand() { python -c "import json,sys; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates_v3.json'))['candidates'] if c['name']==sys.argv[1]][0])" "$1"; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SFT=$(cand sft_v3)
cp -r /mnt/halo/final_adapter/Glimmer-Triton-30B-LoRA /tmp/soupc
cp /mnt/halo/wrapup/final/gsm8k_base.json "$OUT/gsm8k_base.json"
echo "=== $(date -u +%T) merge sft_v3"
python -m competition.ft_meta.merge_lora_concat --adapter "$SFT" --output-dir /tmp/sft || exit 1
echo "=== $(date -u +%T) equivalence sft_v3"
python -m competition.ft_meta.check_adapter_equivalence --soup "$SFT" --merged /tmp/sft --out "$OUT/equivalence_sft_v3.json" || { echo "EQUIVALENCE FAILED"; exit 1; }
echo "=== $(date -u +%T) eval_ood3 base"
python -m competition.ft_meta.eval --suite test --splits eval_ood3 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood3_base_s{seed}.json" || echo "FAILED"
echo "=== $(date -u +%T) eval_ood3 sft_v3"
python -m competition.ft_meta.eval --adapter /tmp/sft --suite test --splits eval_ood3 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood3_sft_v3_s{seed}.json" || echo "FAILED"
echo "=== $(date -u +%T) GSM8K sft_v3"
python -m competition.ft_meta.eval --adapter /tmp/sft --suite none --gsm8k-n -1 --gsm8k-split test --gsm8k-batch-size 100 --out "$OUT/gsm8k_sft_v3.json" || echo "FAILED"
echo "=== $(date -u +%T) IFEval base / sft_v3 / soup_c_v2"
python -m competition.ft_meta.ifeval_guard --n 100 --out "$OUT/ifeval_base.json" || echo "FAILED"
python -m competition.ft_meta.ifeval_guard --adapter /tmp/sft --n 100 --out "$OUT/ifeval_sft_v3.json" || echo "FAILED"
python -m competition.ft_meta.ifeval_guard --adapter /tmp/soupc --n 100 --out "$OUT/ifeval_soup_c_v2.json" || echo "FAILED"
echo "=== $(date -u +%T) copy sft_v3 adapter"
mkdir -p /mnt/halo/final_adapter/v3x_sft_v3 && cp /tmp/sft/* /mnt/halo/final_adapter/v3x_sft_v3/
echo "=== $(date -u +%T) eval_ood3 soup_c_v2"
python -m competition.ft_meta.eval --adapter /tmp/soupc --suite test --splits eval_ood3 --seeds 42,100,2026 --batch-size 48 --out "$OUT/ood3_soup_c_v2_s{seed}.json" || echo "FAILED"
echo "=== $(date -u +%T) ship-explore"
python -m competition.ft_meta.summarize ship-explore --run-dir "$OUT" --base-gsm8k "$OUT/gsm8k_base.json" --out "$OUT/ship_explore.json" | tail -20
echo "=== $(date -u +%T) done"
