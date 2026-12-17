#!/bin/bash
#SBATCH -J msh-ext9-calib
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/extension/appworld-dev/logs/ext9_calib_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/extension/appworld-dev/logs/ext9_calib_%j.err

set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE="$MSH/extension/appworld-dev"
export HOME="$MSH/envs/home"
export PIP_CACHE_DIR="$MSH/envs/cache/pip"
export TMPDIR="$MSH/tmp"
export XDG_CACHE_HOME="$MSH/envs/cache/xdg"
export HF_HOME="$MSH/envs/cache/hf"
export TORCH_HOME="$MSH/envs/cache/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export APPWORLD_ROOT="$BASE/root"
export APPWORLD_CACHE="$MSH/envs/cache/appworld"
export PYTHONPATH="$BASE/repo/src:$BASE/repo"
export MSH_PROXY=""
export B_LINE_BASE="$BASE"

OUT="${CALIB_OUT:-$BASE/runs/ext9_calib_student_qwen4b}"
LOG="$BASE/logs/ext9_calib_vllm_${SLURM_JOB_ID}.log"
mkdir -p "$OUT"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) out=$OUT"

"$MSH/envs/vllm/bin/vllm" serve "$MSH/model/Qwen3-4B-Instruct-2507" \
  --served-model-name qwen3-4b-msh \
  --host 127.0.0.1 --port 8000 \
  --dtype "${MSH_VLLM_DTYPE:-bfloat16}" \
  --max-model-len 40960 \
  --gpu-memory-utilization 0.72 \
  --enable-chunked-prefill \
  --enforce-eager \
  --disable-log-requests \
  > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then
    echo "server healthy after $((i*5))s"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "server died before health check"
    tail -80 "$LOG"
    exit 1
  fi
  sleep 5
done
curl -sf http://127.0.0.1:8000/health >/dev/null

TASK_ARGS=""
if [ -n "${CALIB_TASK_IDS:-}" ]; then TASK_ARGS="--task-ids $CALIB_TASK_IDS"; fi
MAX_STEPS=${CALIB_MAX_STEPS:-25}
SEED=${CALIB_SEED:-100}
CALIB_VLLM_BASE_URL=http://127.0.0.1:8000/v1 \
CALIB_VLLM_MODEL=qwen3-4b-msh \
  "$BASE/env/bin/python" "$BASE/scripts/calibrate_families.py" \
  --policy vllm --out "$OUT" --max-steps "$MAX_STEPS" --max-tokens 1500 --temperature 0.2 --seed "$SEED" $TASK_ARGS
