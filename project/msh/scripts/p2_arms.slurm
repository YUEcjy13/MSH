#!/bin/bash
#SBATCH -J msh-p2-arms
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_arms_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_arms_%j.err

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
export MSH_VLLM_MODEL_NAME=qwen3-4b-msh-sft
export MSH_VLLM_MAX_MODEL_LEN=${MSH_VLLM_MAX_MODEL_LEN:-40960}
export MSH_VLLM_DTYPE=${MSH_VLLM_DTYPE:-bfloat16}
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}

SRC=${REPAIR_SRC:-runs/g1_rollout_train_sft_10scen}
N=${REPAIR_N:-5}
M=${REPAIR_M:-1}
NQ=${REPAIR_NQ:-1}
TAG=${REPAIR_TAG:-p2}
ARMS=${REPAIR_ARMS:-msh,L0,L1,L2,L3,L4,random}
ONLY=${REPAIR_ONLY:-}
BASE=${G2_BASE_MODEL:-$MSH/model/Qwen3-4B-Instruct-2507}
ADAPTER=${SFT_ADAPTER:-runs/sft/warmstart_4b_clean_3ep_12k}
export MSH_VLLM_MODEL="$BASE"
LOG="$MSH/project/msh/runs/vllm_server_${SLURM_JOB_ID}.log"

LORA_ARGS=""
if [ -n "$ADAPTER" ]; then
  LORA_ARGS="--enable-lora --lora-modules qwen3-4b-msh-sft=$ADAPTER --max-lora-rank 16"
else
  export MSH_VLLM_MODEL_NAME=qwen3-4b-base
fi

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) arms=$ARMS src=$SRC n=$N tag=$TAG"
"$MSH/envs/vllm/bin/vllm" serve "$BASE" \
  --served-model-name qwen3-4b-base \
  --host 127.0.0.1 --port 8000 \
  --dtype "$MSH_VLLM_DTYPE" \
  --max-model-len "$MSH_VLLM_MAX_MODEL_LEN" \
  --gpu-memory-utilization "${MSH_VLLM_GPU_UTIL:-0.80}" \
  --enable-chunked-prefill \
  --enforce-eager \
  $LORA_ARGS \
  > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "server healthy after $((i*5))s"; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "server died"; tail -80 "$LOG"; exit 1; fi
  sleep 5
done
curl -sf http://127.0.0.1:8000/health >/dev/null

cd "$MSH/project/msh"
echo "scorer preflight:"
"$MSH/envs/msh/bin/python" - <<'PY'
from msh.kappa import VLLMScorer
s=VLLMScorer(); lp,n=s.logprob([{"role":"user","content":"Reply with OK."}],"OK")
print({"logprob":lp,"n_tokens":n}); assert n>0 and abs(lp)<1e6; s.close()
PY
echo "scorer preflight ok"

for arm in $(echo "$ARMS" | tr ',' ' '); do
  case "$arm" in
    msh) ARM_ARGS="";;
    dep) ARM_ARGS="--selection dependence";;
    rar) ARM_ARGS="--selection rarity";;
    lvl) ARM_ARGS="--selection level";;
    L0|L1|L2|L3|L4) ARM_ARGS="--fixed-level ${arm#L}";;
    random) ARM_ARGS="--random-level --random-seed ${REPAIR_SEED:-20261214}";;
    *) echo "skip unknown arm $arm"; continue;;
  esac
  OUT="runs/${TAG}_${arm}"
  ONLY_ARGS=""
  if [ -n "$ONLY" ]; then ONLY_ARGS="--only $ONLY"; fi
  echo "=== arm=$arm out=$OUT $(date +%H:%M:%S) ==="
  "$MSH/envs/msh/bin/python" -m scripts.repair_demo \
    --src "$SRC" --n "$N" $ONLY_ARGS --out "$OUT" \
    --student vllm --scorer-backend vllm --m "$M" --nq "$NQ" --max-steps 40 \
    --kappa-max 999 $ARM_ARGS
done

echo "=== summary $(date +%H:%M:%S) ==="
ARG_LIST=""
for arm in $(echo "$ARMS" | tr ',' ' '); do
  ARG_LIST="$ARG_LIST --arm ${arm}=runs/${TAG}_${arm}"
done
"$MSH/envs/msh/bin/python" -m scripts.compare_repairs $ARG_LIST --out "runs/${TAG}_summary.json"
