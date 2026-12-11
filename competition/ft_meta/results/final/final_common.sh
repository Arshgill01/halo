set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_final.tar.gz -C /tmp/ws && cd /tmp/ws
SOUP=$(python -c "import json; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates.json'))['candidates'] if c['name']=='soup_c_v2'][0])")
MERGED=/mnt/halo/final_adapter/Glimmer-Triton-30B-LoRA
OUT=/mnt/halo/wrapup/final && mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
