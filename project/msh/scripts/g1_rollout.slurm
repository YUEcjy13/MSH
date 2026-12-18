#!/bin/bash
#SBATCH -J msh-g1-rollout
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/g1_rollout_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/g1_rollout_%j.err

set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home"
export PIP_CACHE_DIR="$MSH/envs/cache/pip"
export TMPDIR="$MSH/tmp"
export XDG_CACHE_HOME="$MSH/envs/cache/xdg"
export HF_HOME="$MSH/envs/cache/hf"
export TORCH_HOME="$MSH/envs/cache/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export APPWORLD_ROOT="$MSH/dataset/appworld"
export APPWORLD_CACHE="$MSH/envs/cache/appworld"
export MSH_PROXY=""
export MSH_STUDENT=vllm
export MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL="$MSH/model/Qwen3-4B-Instruct-2507"
export MSH_VLLM_MODEL_NAME=qwen3-4b-msh
export MSH_VLLM_MAX_MODEL_LEN=40960
export MSH_VLLM_DTYPE=${MSH_VLLM_DTYPE:-bfloat16}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}

LOG="$MSH/project/msh/runs/vllm_server_${SLURM_JOB_ID}.log"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
"$MSH/envs/vllm/bin/vllm" serve "$MSH/model/Qwen3-4B-Instruct-2507" \
  --served-model-name "$MSH_VLLM_MODEL_NAME" \
  --host 127.0.0.1 --port 8000 \
  --dtype "$MSH_VLLM_DTYPE" \
  --max-model-len "$MSH_VLLM_MAX_MODEL_LEN" \
  --gpu-memory-utilization "${MSH_VLLM_GPU_UTIL:-0.90}" \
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

cd "$MSH/project/msh"
"$MSH/envs/msh/bin/python" -m scripts.rollout --split train --n 1 --workers 1 \
  --max-steps 40 --student vllm --out runs/g1_vllm_rollout
"$MSH/envs/msh/bin/python" -m scripts.evaluate --split train --src runs/g1_vllm_rollout
MSH_VLLM_TEST=1 "$MSH/envs/msh/bin/python" -m pytest -q -p no:warnings tests/test_vllm_scorer.py
