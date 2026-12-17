#!/bin/bash
#SBATCH -J msh-f0-rollout
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/f0_rollout_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/f0_rollout_%j.err
set -euo pipefail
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
export MSH_VLLM_MODEL_NAME=theta0
export MSH_PROMPT_BUDGET=32768
export MSH_VLLM_MAX_TOKENS=3000
BASE=$MSH/model/Qwen3-4B-Instruct-2507
ADAPTER=${THETA0:-$MSH/project/msh/runs/sft/warmstart_4b_clean_3ep_12k}
OUT=${F0_OUT:-$MSH/project/msh/runs/full/rollouts}
mkdir -p "$OUT"
LOG="$OUT/vllm_f0_${SLURM_JOB_ID}.log"
PID=""
cleanup(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT
"$MSH/envs/vllm/bin/vllm" serve "$BASE" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.80 \
  --enable-chunked-prefill --enforce-eager \
  --enable-lora --max-loras 1 --max-lora-rank 16 --lora-modules "theta0=$ADAPTER" \
  > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
curl -sf http://127.0.0.1:8000/health >/dev/null
cd "$MSH/project/msh"
$MSH/envs/msh/bin/python -m scripts.rollout --split train --n 90 --workers 4 \
  --max-steps 40 --seed 100 --out "$OUT/train_h0"
$MSH/envs/msh/bin/python -m scripts.evaluate --split train --src "$OUT/train_h0" > "$OUT/train_h0.metrics.json"
$MSH/envs/msh/bin/python -m scripts.rollout --split dev_val --n 27 --workers 4 \
  --max-steps 40 --seed 100 --out "$OUT/devval_h0"
$MSH/envs/msh/bin/python -m scripts.evaluate --split dev_val --src "$OUT/devval_h0" > "$OUT/devval_h0.metrics.json"
echo "F0 done: $OUT"
