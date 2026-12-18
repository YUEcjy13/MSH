#!/bin/bash
#SBATCH -J msh-lr5e5-round
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/round_resume_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/round_resume_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export APPWORLD_ROOT="$MSH/dataset/appworld" APPWORLD_CACHE="$MSH/envs/cache/appworld"
export MSH_PROXY=""
export MSH_STUDENT=vllm
export MSH_VLLM_BASE_URL=${MSH_VLLM_BASE_URL:-http://127.0.0.1:8000/v1}
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
BASE_MODEL=${BASE_MODEL:-$MSH/model/Qwen3-4B-Instruct-2507}
RUN_ID=${RUN_ID:?set RUN_ID}
ROUND=${ROUND:-0}
THETA0=${THETA0:?set THETA0}
THETA1=${THETA1:?set THETA1}
DEVVAL_TASK_IDS=${DEVVAL_TASK_IDS:?set DEVVAL_TASK_IDS}
EVAL_TASK_IDS=${EVAL_TASK_IDS:-}
TEACH_WORKERS=${TEACH_WORKERS:-2}
TEACH_M=${TEACH_M:-2}
TEACH_N=${TEACH_N:-2}
EVAL_WORKERS=${EVAL_WORKERS:-2}
VLLM=$MSH/envs/vllm/bin/vllm
PY=$MSH/envs/msh/bin/python
LOG=$MSH/project/msh/runs/vllm_resume_${SLURM_JOB_ID}.log
PID=""
cleanup(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT
printf -v RD 'round_%03d' "$ROUND"
"$VLLM" serve "$BASE_MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.80 \
  --enable-chunked-prefill --enforce-eager --enable-lora --max-loras 2 --max-lora-rank 16 \
  --lora-modules "theta0=$THETA0" "theta1=$THETA1" > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:8000/health >/dev/null
cd "$MSH/project/msh"
$PY -m scripts.round_devval --run-id "$RUN_ID" --round "$ROUND" --alias theta1 \
  --split dev_val --task-ids "$DEVVAL_TASK_IDS" --workers "$TEACH_WORKERS" \
  --out-root "$MSH/project/msh/runs/full"
$PY -m scripts.round_teach --run-id "$RUN_ID" --round "$ROUND" --alias theta1 \
  --workers "$TEACH_WORKERS" --m "$TEACH_M" --n "$TEACH_N" --out-root "$MSH/project/msh/runs/full"
TASK_ARGS=""
[ -n "$EVAL_TASK_IDS" ] && TASK_ARGS="--task-ids $EVAL_TASK_IDS"
$PY -m scripts.eval_matrix --split dev_sel --aliases theta0,theta1 --harnesses H0 \
  $TASK_ARGS --out "$MSH/project/msh/runs/full/$RUN_ID/$RD/eval_matrix" \
  --workers "$EVAL_WORKERS" --seed 100
echo "resume stage C done"
