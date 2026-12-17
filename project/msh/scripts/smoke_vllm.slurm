#!/bin/bash
#SBATCH -J msh-vllm-smoke
#SBATCH -p gpu_v100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 3
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/vllm_smoke_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/vllm_smoke_%j.err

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
export MSH_PROXY=""
export MSH_STUDENT=vllm
export MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL="$MSH/model/Qwen3-4B-Instruct-2507"
export MSH_VLLM_MODEL_NAME=qwen3-4b-msh
export MSH_VLLM_MAX_MODEL_LEN=${MSH_VLLM_MAX_MODEL_LEN:-40960}
export MSH_VLLM_DTYPE=${MSH_VLLM_DTYPE:-float16}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}

LOG="$MSH/project/msh/runs/vllm_server_${SLURM_JOB_ID}.log"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "server log: $LOG"

if [ "${MSH_VLLM_CHUNKED_PREFILL:-1}" = "0" ] || [ "${MSH_VLLM_CHUNKED_PREFILL:-1}" = "False" ]; then
  CHUNK_ARG="--no-enable-chunked-prefill"
else
  CHUNK_ARG="--enable-chunked-prefill"
fi

"$MSH/envs/vllm/bin/vllm" serve "$MSH/model/Qwen3-4B-Instruct-2507" \
  --served-model-name "$MSH_VLLM_MODEL_NAME" \
  --host 127.0.0.1 --port 8000 \
  --dtype "$MSH_VLLM_DTYPE" \
  --max-model-len "$MSH_VLLM_MAX_MODEL_LEN" \
  --gpu-memory-utilization "${MSH_VLLM_GPU_UTIL:-0.90}" \
  $CHUNK_ARG \
  --enforce-eager \
  --disable-log-requests \
  > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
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
"$MSH/envs/msh/bin/python" -m scripts.smoke_vllm
