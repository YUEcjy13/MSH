#!/bin/bash
#SBATCH -J msh-eval-matrix
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/eval_matrix_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/eval_matrix_%j.err
set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home"
export TMPDIR="$MSH/tmp"
export HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export APPWORLD_ROOT="$MSH/dataset/appworld"
export APPWORLD_CACHE="$MSH/envs/cache/appworld"
export MSH_PROXY=""
export MSH_STUDENT=vllm
export MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
BASE=${EVAL_BASE_MODEL:-$MSH/model/Qwen3-4B-Instruct-2507}
ALIASES=${EVAL_ALIASES:?set EVAL_ALIASES=alias1,alias2}
ADAPTERS=${EVAL_ADAPTERS:-}  # alias=path,...
HARNESSES=${EVAL_HARNESSES:-H0}
SPLIT=${EVAL_SPLIT:-dev_sel}
OUT=${EVAL_OUT:-runs/full/eval_matrix_${SLURM_JOB_ID}}
EVAL_TASK_IDS=${EVAL_TASK_IDS:-}
LORA_ARGS=""
N=0
if [ -n "$ADAPTERS" ]; then
  IFS=',' read -ra PAIRS <<< "$ADAPTERS"
  for p in "${PAIRS[@]}"; do
    [ -z "$p" ] && continue
    LORA_ARGS="$LORA_ARGS $p"; N=$((N+1))
  done
fi
LORA_FLAGS=""
if [ "$N" -gt 0 ]; then
  LORA_FLAGS="--enable-lora --max-loras $N --max-lora-rank 16 --lora-modules $LORA_ARGS"
fi
LOG="$MSH/project/msh/runs/vllm_matrix_${SLURM_JOB_ID}.log"
"$MSH/envs/vllm/bin/vllm" serve "$BASE" \
  --served-model-name base \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len "${MSH_VLLM_MAX_MODEL_LEN:-40960}" \
  --gpu-memory-utilization "${MSH_VLLM_GPU_UTIL:-0.80}" \
  --enable-chunked-prefill --enforce-eager \
  $LORA_FLAGS > "$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:8000/health >/dev/null
cd "$MSH/project/msh"
TASK_ARGS=""
[ -n "$EVAL_TASK_IDS" ] && TASK_ARGS="--task-ids $EVAL_TASK_IDS"
"$MSH/envs/msh/bin/python" -m scripts.eval_matrix --split "$SPLIT" --aliases "$ALIASES" \
  --harnesses "$HARNESSES" $TASK_ARGS --out "$OUT" --workers "${EVAL_WORKERS:-4}"
