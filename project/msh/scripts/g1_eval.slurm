#!/bin/bash
#SBATCH -J msh-g1-eval
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/g1_eval_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/g1_eval_%j.err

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
export MSH_VLLM_MODEL=${EVAL_BASE_MODEL:-$MSH/model/Qwen3-4B-Instruct-2507}
export MSH_VLLM_MODEL_NAME=qwen3-4b-msh-sft
export MSH_VLLM_MAX_MODEL_LEN=${MSH_VLLM_MAX_MODEL_LEN:-40960}
export MSH_VLLM_DTYPE=${MSH_VLLM_DTYPE:-bfloat16}
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}

ADAPTER=${SFT_ADAPTER:-runs/sft/warmstart_r0}
N=${EVAL_N:-30}
PER_SCENARIO=${EVAL_PER_SCENARIO:-0}
ROTATE_TASKS=${EVAL_ROTATE_TASKS:-0}
TASK_IDS=${EVAL_TASK_IDS:-}
HARNESS_JSON=${EVAL_HARNESS_JSON:-}
WORKERS=${EVAL_WORKERS:-4}
SPLIT=${EVAL_SPLIT:-dev_sel}
SEED=${EVAL_SEED:-100}
OUT=${EVAL_OUT:-runs/g1_eval_${SPLIT}}
BASE=${EVAL_BASE_MODEL:-$MSH/model/Qwen3-4B-Instruct-2507}
LOG="$MSH/project/msh/runs/vllm_server_${SLURM_JOB_ID}.log"

if [ "${MSH_VLLM_CHUNKED_PREFILL:-1}" = "0" ] || [ "${MSH_VLLM_CHUNKED_PREFILL:-1}" = "False" ]; then
  CHUNK_ARG="--no-enable-chunked-prefill"
else
  CHUNK_ARG="--enable-chunked-prefill"
fi

ROTATE_ARG=""
if [ "$ROTATE_TASKS" = "1" ] || [ "$ROTATE_TASKS" = "True" ]; then ROTATE_ARG="--rotate-tasks"; fi
TASK_ARG=""
if [ -n "$TASK_IDS" ]; then TASK_ARG="--task-ids $TASK_IDS"; fi
HARNESS_ARG=""
if [ -n "$HARNESS_JSON" ]; then HARNESS_ARG="--harness-json $HARNESS_JSON"; fi

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) adapter=$ADAPTER n=$N split=$SPLIT rotate=$ROTATE_TASKS"
"$MSH/envs/vllm/bin/vllm" serve "$BASE" \
  --served-model-name qwen3-4b-base \
  --host 127.0.0.1 --port 8000 \
  --dtype "$MSH_VLLM_DTYPE" \
  --max-model-len "$MSH_VLLM_MAX_MODEL_LEN" \
  --gpu-memory-utilization "${MSH_VLLM_GPU_UTIL:-0.80}" \
  $CHUNK_ARG \
  --enforce-eager \
  --enable-lora \
  --lora-modules "qwen3-4b-msh-sft=$ADAPTER" \
  --max-lora-rank 16 \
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
"$MSH/envs/msh/bin/python" -m scripts.rollout --split "$SPLIT" --n "$N" --workers "$WORKERS" \
  --per-scenario "$PER_SCENARIO" $ROTATE_ARG $TASK_ARG $HARNESS_ARG \
  --max-steps 40 --seed "$SEED" --student vllm --vllm-model-name qwen3-4b-msh-sft --out "$OUT"
"$MSH/envs/msh/bin/python" -m scripts.evaluate --split "$SPLIT" --src "$OUT"

# Optional second split, reusing the same server. Used to collect the student's
# own train failures for G2/P1: dev_sel reference solutions are closed, so those
# failures cannot be repaired by the teaching harness.
EXTRA_SPLIT=${EVAL_EXTRA_SPLIT:-}
if [ -n "$EXTRA_SPLIT" ]; then
  EXTRA_N=${EVAL_EXTRA_N:-10}
  EXTRA_PER=${EVAL_EXTRA_PER_SCENARIO:-1}
  EXTRA_ROTATE=${EVAL_EXTRA_ROTATE_TASKS:-0}
  EXTRA_HARNESS=${EVAL_EXTRA_HARNESS_JSON:-}
  EXTRA_OUT=${EVAL_EXTRA_OUT:-runs/g1_rollout_${EXTRA_SPLIT}_sft}
  EXTRA_ROTATE_ARG=""
  if [ "$EXTRA_ROTATE" = "1" ] || [ "$EXTRA_ROTATE" = "True" ]; then EXTRA_ROTATE_ARG="--rotate-tasks"; fi
  EXTRA_HARNESS_ARG=""
  if [ -n "$EXTRA_HARNESS" ]; then EXTRA_HARNESS_ARG="--harness-json $EXTRA_HARNESS"; fi
  echo "extra split=$EXTRA_SPLIT n=$EXTRA_N per_scenario=$EXTRA_PER rotate=$EXTRA_ROTATE out=$EXTRA_OUT"
  "$MSH/envs/msh/bin/python" -m scripts.rollout --split "$EXTRA_SPLIT" --n "$EXTRA_N" --workers "$WORKERS" \
    --per-scenario "$EXTRA_PER" $EXTRA_ROTATE_ARG $EXTRA_HARNESS_ARG \
    --max-steps 40 --seed "$SEED" --student vllm --vllm-model-name qwen3-4b-msh-sft --out "$EXTRA_OUT"
  "$MSH/envs/msh/bin/python" -m scripts.evaluate --split "$EXTRA_SPLIT" --src "$EXTRA_OUT"
fi
