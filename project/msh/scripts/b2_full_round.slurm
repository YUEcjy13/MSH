#!/bin/bash
#SBATCH -J msh-b2-round-full
#SBATCH -p gpuB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_full_round_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_full_round_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
export HOME="$MSH/envs/home"
export TMPDIR="$MSH/tmp"
export HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_PROXY=""
export MSH_MAX_REPAIR_FAILURES=${MSH_MAX_REPAIR_FAILURES:-24}
export MSH_STUDENT=vllm
export MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=theta0
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
THETA0=${THETA0:-$MSH/project/msh/runs/b2/warmstart_adapter}
WARMSTART=${WARMSTART:-$MSH/project/msh/data/sft/b2_warmstart.jsonl}
RUN_ID=${RUN_ID:-b2_full_$(date +%Y%m%d_%H%M%S)}
OUT_ROOT=${OUT_ROOT:-$MSH/project/msh/runs/full}
TRAIN_IDS=$(cat "$MSH/project/msh/manifests/b2_full_train.txt")
DEVVAL_IDS=$(cat "$MSH/project/msh/manifests/b2_full_dev_val.txt")
DEV_SEL_IDS=$(cat "$MSH/project/msh/manifests/b2_full_dev_sel_ext.txt")
VLLM=$MSH/envs/vllm/bin/vllm
PY=$BASE/env/bin/python
TRAIN_PY=$MSH/envs/vllm/bin/python
printf -v RD 'round_%03d' 0
THETA1="$OUT_ROOT/$RUN_ID/$RD/model/adapter"
LOG=$MSH/project/msh/runs/b2_full_vllm_${SLURM_JOB_ID}.log
PID=""
cleanup(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT
wait_health(){
  for i in $(seq 1 240); do
    curl -sf http://127.0.0.1:8000/health >/dev/null && return 0
    kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; return 1; }
    sleep 5
  done
  return 1
}
start_single(){
  "$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
    --enable-chunked-prefill --enforce-eager \
    --enable-lora --max-loras 1 --max-lora-rank 16 --lora-modules "theta0=$THETA0" \
    > "$LOG" 2>&1 &
  PID=$!; wait_health; export MSH_VLLM_MODEL_NAME=theta0
}
start_pair(){
  "$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
    --enable-chunked-prefill --enforce-eager \
    --enable-lora --max-loras 2 --max-lora-rank 16 --lora-modules "theta0=$THETA0" "theta1=$THETA1" \
    > "$LOG" 2>&1 &
  PID=$!; wait_health
}
stop_single(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; PID=""; }
cd "$MSH/project/msh"
$PY -m scripts.create_b2_run "$OUT_ROOT" "$RUN_ID"
echo "=== B2 full stage A: diagnose theta0 on 174 train tasks ==="
start_single
$PY -m scripts.round_diagnose --run-id "$RUN_ID" --round 0 --alias theta0 \
  --split train --task-ids "$TRAIN_IDS" --m 2 --n-cont 2 --workers 4 \
  --max-steps 40 --beta 0.5 --out-root "$OUT_ROOT"
stop_single
echo "=== B2 full stage B: train theta1 from theta0 + repairs ==="
$PY -m scripts.round_train --run-id "$RUN_ID" --round 0 \
  --warmstart "$WARMSTART" --base-model "$MODEL" --init-adapter "$THETA0" \
  --python "$TRAIN_PY" --epochs 1 --max-length 12288 --out-root "$OUT_ROOT"
echo "=== B2 full stage C: dev_val + 2x2 dev_sel ==="
start_pair
$PY -m scripts.round_devval --run-id "$RUN_ID" --round 0 --alias theta1 \
  --split dev_val --task-ids "$DEVVAL_IDS" --workers 4 --max-steps 40 --out-root "$OUT_ROOT"
$PY -m scripts.eval_matrix --split dev_sel --task-ids "$DEV_SEL_IDS" \
  --aliases theta0,theta1 --harnesses H0 --out "$OUT_ROOT/$RUN_ID/$RD/eval_matrix" --workers 4 --max-steps 40
stop_single
echo "=== B2 full round done: $RUN_ID ==="
