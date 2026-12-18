#!/bin/bash
#SBATCH -J msh-smoke-chain
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/smoke_chain_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/smoke_chain_%j.err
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
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
BASE=$MSH/model/Qwen3-4B-Instruct-2507
THETA0=$MSH/project/msh/runs/sft/warmstart_4b_clean_3ep_12k
OUT=$MSH/project/msh/runs/full/smoke_${SLURM_JOB_ID}
mkdir -p "$OUT"
LOG=$OUT/vllm.log
PID=""
cleanup(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT
wait_health(){ for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null && return 0; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; return 1; }; sleep 5; done; return 1; }
start(){ "$MSH/envs/vllm/bin/vllm" serve "$BASE" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.80 --enable-chunked-prefill --enforce-eager "$@" > "$LOG" 2>&1 &
  PID=$!; wait_health; }
stop(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; PID=""; }

echo "=== 1. serve theta0 and check alias ==="
start --enable-lora --max-loras 1 --max-lora-rank 16 --lora-modules "theta0=$THETA0"
cd "$MSH/project/msh"
$MSH/envs/msh/bin/python - <<'PY'
import os
from msh.students import VLLMStudent
s=VLLMStudent(model_name="theta0", max_tokens=8)
o=s([{"role":"user","content":"Reply OK."}])
print("theta0_alias_ok", len(o.content), o.content[:40])
PY
stop

echo "=== 2. continue LoRA from theta0, 1 step ==="
$MSH/envs/vllm/bin/python -m scripts.train_sft --data "$MSH/project/msh/data/sft/warmstart_train_combined3_plan.jsonl" \
  --out "$OUT/theta1" --model "$BASE" --init-adapter "$THETA0" --limit 1 --max-steps 1 \
  --max-length 2048 --batch-size 1 --grad-accum 1 --epochs 1

echo "=== 3. serve theta0 + theta1 and check both ==="
start --enable-lora --max-loras 2 --max-lora-rank 16 --lora-modules "theta0=$THETA0" "theta1=$OUT/theta1"
$MSH/envs/msh/bin/python - <<'PY'
from msh.students import VLLMStudent
for a in ("theta0","theta1"):
    o=VLLMStudent(model_name=a,max_tokens=8)([{"role":"user","content":"Reply OK."}])
    print(a, len(o.content), o.content[:40])
PY
echo "=== 4. one-task matrix check ==="
$MSH/envs/msh/bin/python -m scripts.eval_matrix --split dev_sel --task-ids 530b157_1 \
  --aliases theta0,theta1 --harnesses H0 --out "$OUT/matrix" --workers 1 --max-steps 5
stop
echo "=== smoke done: $OUT ==="
