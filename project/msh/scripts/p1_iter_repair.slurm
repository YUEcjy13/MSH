#!/bin/bash
#SBATCH -J msh-p1-iter
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --dependency=afterok:1967872
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p1_iter_repair_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p1_iter_repair_%j.err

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
export MSH_PROMPT_BUDGET=32768
export MSH_LOCATOR_MAX_TOKENS=48000
export MSH_HELP_MAX_TOKENS=12000
export MSH_STUDENT=vllm
export MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL="$MSH/model/Qwen3-4B-Instruct-2507"
export MSH_VLLM_MAX_MODEL_LEN=40960
export MSH_VLLM_DTYPE=${MSH_VLLM_DTYPE:-bfloat16}
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}

TASK=${REPAIR_TASK-e3d6c94_2,cf6abd2_1,6ea6792_1,383cbac_1,afc0fce_1,29caf6f_2}
SRC=${REPAIR_SRC:-runs/full/p1/src}
N=${REPAIR_N:-24}
M=${REPAIR_M:-1}
NQ=${REPAIR_NQ:-1}
OUT=${REPAIR_OUT:-runs/full/p1_iter/repairs}
ADAPTER=${SFT_ADAPTER:-$MSH/project/msh/runs/sft/warmstart_4b_clean_3ep_12k}
EXTRA="--iterative --max-fix ${REPAIR_MAX_FIX:-3}"
if [ "${REPAIR_ITERATIVE:-0}" = "1" ]; then EXTRA="--iterative --max-fix ${REPAIR_MAX_FIX:-2}"; fi
KAPPA_MAX=${REPAIR_KAPPA_MAX:-10.0}
if [ -n "${REPAIR_FIXED_LEVEL:-}" ]; then EXTRA="$EXTRA --fixed-level ${REPAIR_FIXED_LEVEL}"; fi
if [ "${REPAIR_RANDOM_LEVEL:-0}" = "1" ]; then EXTRA="$EXTRA --random-level --random-seed ${REPAIR_SEED:-20261214}"; fi
MAX_STEPS=${REPAIR_MAX_STEPS:-40}
ONLY=""
if [ -n "$TASK" ] && [ "$TASK" != "all" ]; then ONLY="--only $TASK"; fi
BASE=${G2_BASE_MODEL:-$MSH/model/Qwen3-4B-Instruct-2507}
export MSH_VLLM_MODEL="$BASE"
LOG="$MSH/project/msh/runs/vllm_server_${SLURM_JOB_ID}.log"
LORA_ARGS=""
if [ -n "$ADAPTER" ]; then
  export MSH_VLLM_MODEL_NAME=qwen3-4b-msh-sft
  LORA_ARGS="--enable-lora --lora-modules qwen3-4b-msh-sft=$ADAPTER --max-lora-rank 16"
else
  export MSH_VLLM_MODEL_NAME=qwen3-4b-base
fi

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) task=$TASK m=$M nq=$NQ adapter=$ADAPTER"
"$MSH/envs/vllm/bin/vllm" serve "$BASE" \
  --served-model-name qwen3-4b-base \
  --host 127.0.0.1 --port 8000 \
  --dtype "$MSH_VLLM_DTYPE" \
  --max-model-len "$MSH_VLLM_MAX_MODEL_LEN" \
  --gpu-memory-utilization "${MSH_VLLM_GPU_UTIL:-0.80}" \
  $LORA_ARGS \
  --enforce-eager \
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
echo "scorer preflight:"
"$MSH/envs/msh/bin/python" - <<'PY'
from msh.kappa import VLLMScorer
s = VLLMScorer()
lp, n = s.logprob([{"role": "user", "content": "Reply with OK."}], "OK")
print({"logprob": lp, "n_tokens": n})
assert n > 0 and lp == lp and abs(lp) < 1e6
s.close()
PY
echo "scorer preflight ok"
"$MSH/envs/msh/bin/python" -m scripts.repair_demo \
  --src "$SRC" --n "$N" $ONLY --out "$OUT" \
  --student vllm --scorer-backend vllm --m "$M" --nq "$NQ" --max-steps "$MAX_STEPS" \
  --kappa-max "$KAPPA_MAX" $EXTRA

EXPORT_OUT=${REPAIR_EXPORT_OUT:-runs/full/p1_iter/export_repairs.jsonl}
if [ -n "$EXPORT_OUT" ]; then
  echo "export repairs -> $EXPORT_OUT"
  "$MSH/envs/msh/bin/python" -m scripts.export_repairs --src "$OUT" --out "$EXPORT_OUT" \
    --tw "${REPAIR_TW:-1.0}"
fi
MIX_OUT=${REPAIR_MIX_OUT:-}
if [ -n "$MIX_OUT" ] && [ -n "$EXPORT_OUT" ]; then
  echo "mix warm-start + repairs -> $MIX_OUT"
  "$MSH/envs/msh/bin/python" -m scripts.mix_sft \
    --base "${REPAIR_MIX_BASE:-data/sft/warmstart_train_combined3_plan.jsonl}" \
    --extra "$EXPORT_OUT" --out "$MIX_OUT" --extra-repeat "${REPAIR_MIX_REPEAT:-3}"
fi
