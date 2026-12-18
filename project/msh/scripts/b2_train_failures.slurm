#!/bin/bash
#SBATCH -J msh-b2-train3
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_theta0_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_theta0_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=theta0 MSH_VLLM_MAX_TOKENS=512
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
THETA0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed
IDS=$(cat "$MSH/project/msh/manifests/b2_full_train.txt")
VLLM=$MSH/envs/vllm/bin/vllm
PY=$BASE/env/bin/python
LOG=$MSH/project/msh/runs/b2_theta0_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enable-lora --max-loras 1 --max-lora-rank 16 \
  --lora-modules "theta0=$THETA0" --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
curl -sf http://127.0.0.1:8000/health >/dev/null
cd "$MSH/project/msh"
$PY -m scripts.eval_matrix --split train --task-ids "$IDS" --aliases theta0 \
  --harnesses H0 --repeats 3 --group-by scenario --out "$MSH/project/msh/runs/b2/stage2_train_theta0_k3" \
  --workers 3 --max-steps 40 --rollout-dir "$MSH/project/msh/runs/b2/stage2_train_theta0_k3_rollouts"
echo "=== theta0 baseline done ==="
