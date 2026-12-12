set -uo pipefail
export HF_HOME=/tmp/hf PYTHONPATH=/tmp/ws PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ws /tmp/hf && tar -xzf /mnt/halo/code/ft_meta_prereg_v4_scale.tar.gz -C /tmp/ws && cd /tmp/ws
OUT=/mnt/halo/wrapup/v4 && mkdir -p "$OUT"
cand() { python -c "import json,sys; print([c['adapter'] for c in json.load(open('competition/ft_meta/data/candidates_v3.json'))['candidates'] if c['name']==sys.argv[1]][0])" "$1"; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
