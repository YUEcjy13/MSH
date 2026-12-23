#!/bin/bash
#SBATCH -J msh-b2-v2gen
#SBATCH -p gpu_v100_low
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_v2gen_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_v2gen_%j.err
# V2 data: generate an action in the feedback context, verify one unaided
# continuation, keep only the verified action for CE distillation.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=theta0 MSH_VLLM_MAX_TOKENS=512 MSH_PROMPT_BUDGET=32768
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
THETA0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed
VLLM=$MSH/envs/vllm/bin/vllm; PY=$BASE/env/bin/python
LOG=$MSH/project/msh/runs/b2_v2gen_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype float16 --max-model-len 13312 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enable-lora --max-loras 1 --max-lora-rank 16 \
  --lora-modules "theta0=$THETA0" --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
DBG_ARGS=()
if [ -n "${DEBUG_OUT:-}" ]; then DBG_ARGS=(--debug-out "$DEBUG_OUT"); fi
"$PY" -m scripts.gen_v2_records \
  --records "${RECORDS:-runs/b2/s3/feedback_kl_sweep_records.jsonl}" \
  --rollouts "${ROLLOUTS:-runs/b2/warmstart_rollout_s100}" \
  --out "${OUT:-runs/b2/s3/v2_records.jsonl}" \
  --alias theta0 --max-steps 40 ${LIMIT:+--limit $LIMIT} \
  ${DBG_ARGS[@]+"${DBG_ARGS[@]}"}
echo "=== v2 generation done ==="
