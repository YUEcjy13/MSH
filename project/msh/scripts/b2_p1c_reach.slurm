#!/bin/bash
#SBATCH -J msh-p1creach
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p1creach_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p1creach_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh" MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1 MSH_VLLM_MAX_TOKENS=512
MODEL=$MSH/model/Qwen3-4B-theta0-merged
MAPPING=$MSH/project/msh/runs/b2/s3/p1b/mapping.json
VLLM=$MSH/envs/vllm/bin/vllm; PY=$BASE/env/bin/python; TPY=$MSH/envs/vllm/bin/python
LORA=(--lora-modules)
for T in $(python -c "import json;print(' '.join(json.load(open('$MAPPING'))))"); do
  P=$(python -c "import json;print(json.load(open('$MAPPING'))['$T']['main'])")
  LORA+=("main_${T}=$P")
done
LOG=$MSH/project/msh/runs/p1creach_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 40960 --gpu-memory-utilization 0.85 --enable-chunked-prefill --enable-lora \
  --max-loras 20 --max-lora-rank 16 "${LORA[@]}" --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 240); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
"$PY" -m scripts.p1c_reach
echo "=== p1c reach done ==="
