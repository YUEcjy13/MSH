#!/bin/bash
#SBATCH -J msh-round
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/round_cycle_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/round_cycle_%j.err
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
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
BASE_MODEL=${BASE_MODEL:-$MSH/model/Qwen3-4B-Instruct-2507}
THETA0=${THETA0:?set THETA0 to the current adapter path}
RUN_ID=${RUN_ID:?set RUN_ID}
ROUND=${ROUND:-0}
OUT_ROOT=${OUT_ROOT:-$MSH/project/msh/runs/full}
WARMSTART=${WARMSTART:-$MSH/project/msh/data/sft/warmstart_train_combined3_plan.jsonl}
HARNESS_JSON=${HARNESS_JSON:-}
TEACHING_JSON=${TEACHING_JSON:-}
TASK_IDS=${TASK_IDS:-}
DEVVAL_TASK_IDS=${DEVVAL_TASK_IDS:-}
EVAL_TASK_IDS=${EVAL_TASK_IDS:-}
DIAG_M=${DIAG_M:-2}
DIAG_N=${DIAG_N:-2}
DIAG_WORKERS=${DIAG_WORKERS:-2}
DEVVAL_WORKERS=${DEVVAL_WORKERS:-2}
TEACH_WORKERS=${TEACH_WORKERS:-2}
EVAL_WORKERS=${EVAL_WORKERS:-2}
VLLM=$MSH/envs/vllm/bin/vllm
PY=$MSH/envs/msh/bin/python
TRAIN_PY=$MSH/envs/vllm/bin/python
printf -v RD 'round_%03d' "$ROUND"
THETA1="$OUT_ROOT/$RUN_ID/$RD/model/adapter"
LOG=$MSH/project/msh/runs/vllm_round_${SLURM_JOB_ID}.log
PID=""
cleanup(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT

wait_health(){
  for i in $(seq 1 180); do
    curl -sf http://127.0.0.1:8000/health >/dev/null && return 0
    kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; return 1; }
    sleep 5
  done
  return 1
}
start_single(){
  "$VLLM" serve "$BASE_MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.80 \
    --enable-chunked-prefill --enforce-eager \
    --enable-lora --max-loras 1 --max-lora-rank 16 --lora-modules "theta0=$THETA0" \
    > "$LOG" 2>&1 &
  PID=$!; wait_health; export MSH_VLLM_MODEL_NAME=theta0
}
start_pair(){
  "$VLLM" serve "$BASE_MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.80 \
    --enable-chunked-prefill --enforce-eager \
    --enable-lora --max-loras 2 --max-lora-rank 16 --lora-modules "theta0=$THETA0" "theta1=$THETA1" \
    > "$LOG" 2>&1 &
  PID=$!; wait_health
}
stop_single(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; PID=""; }

HARNESS_ARG=""
[ -n "$HARNESS_JSON" ] && HARNESS_ARG="--harness-json $HARNESS_JSON"
TEACH_ARG=""
[ -n "$TEACHING_JSON" ] && TEACH_ARG="--teaching-json $TEACHING_JSON"
TASK_ARG=""
[ -n "$TASK_IDS" ] && TASK_ARG="--task-ids $TASK_IDS"
DEVVAL_ARG=""
[ -n "$DEVVAL_TASK_IDS" ] && DEVVAL_ARG="--task-ids $DEVVAL_TASK_IDS"
EVAL_ARG=""
[ -n "$EVAL_TASK_IDS" ] && EVAL_ARG="--task-ids $EVAL_TASK_IDS"

echo "=== stage A: diagnose with theta0 ==="
start_single
cd "$MSH/project/msh"
$PY -m scripts.round_diagnose --run-id "$RUN_ID" --round "$ROUND" --alias theta0 \
  --split train $TASK_ARG $HARNESS_ARG --workers "$DIAG_WORKERS" --m "$DIAG_M" --n "$DIAG_N" --out-root "$OUT_ROOT"
$PY -m scripts.round_harness_probe --run-id "$RUN_ID" --round "$ROUND" --out-root "$OUT_ROOT"
stop_single

echo "=== stage B: train theta1 from theta0 ==="
$PY -m scripts.round_train --run-id "$RUN_ID" --round "$ROUND" \
  --warmstart "$WARMSTART" --base-model "$BASE_MODEL" --init-adapter "$THETA0" \
  --python "$TRAIN_PY" --out-root "$OUT_ROOT"

echo "=== stage C: dev_val + teaching + 2x2 with theta0/theta1 ==="
start_pair
$PY -m scripts.round_devval --run-id "$RUN_ID" --round "$ROUND" --alias theta1 \
  --split dev_val $DEVVAL_ARG --workers "$DEVVAL_WORKERS" --out-root "$OUT_ROOT"
$PY -m scripts.round_teach --run-id "$RUN_ID" --round "$ROUND" --alias theta1 \
  $TEACH_ARG --workers "$TEACH_WORKERS" --out-root "$OUT_ROOT"
HARNESSES="H0"
[ -n "$HARNESS_JSON" ] && HARNESSES="H0,$HARNESS_JSON"
$PY -m scripts.eval_matrix --split dev_sel --aliases theta0,theta1 \
  --harnesses "$HARNESSES" $EVAL_ARG --out "$OUT_ROOT/$RUN_ID/$RD/eval_matrix" --workers "$EVAL_WORKERS"
stop_single
echo "=== round done: $RUN_ID $RD ==="
