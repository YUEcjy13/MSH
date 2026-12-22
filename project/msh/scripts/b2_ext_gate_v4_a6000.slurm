#!/bin/bash
#SBATCH -J msh-b2-ext-gate-v4a
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_ext_gate_v4_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_ext_gate_v4_%j.err
# Re-run the externalisation four gates with the noise-calibrated retention
# net gate (763b9dc).  EXTRA_SEEDS=101,102 additionally re-evaluates the
# base/candidate pair under those rollout seeds and reports dev_sel +
# retention seed spread (component_accept.py, patched to cover retention).
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
: "${TASK_IDS_FILE:?}" "${OUT:?}"
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=theta0 MSH_VLLM_MAX_TOKENS=512 MSH_PROMPT_BUDGET=32768
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
THETA0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed
# Require the candidate explicitly: a silent fallback to the round directory's
# harness_candidates.json ran an extra candidate (and 2h) on 2026-12-22.
: "${CAND:?CAND must point at the candidate json to test}"
VLLM=$MSH/envs/vllm/bin/vllm; PY=$BASE/env/bin/python
LOG=$MSH/project/msh/runs/b2_ext_gate_v4_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enable-lora --max-loras 1 --max-lora-rank 16 \
  --lora-modules "theta0=$THETA0" --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
IDS=$(cat "$TASK_IDS_FILE")
RETENTION_ARGS=""
if [ -n "${RETENTION_FILE:-}" ]; then
  RETENTION_ARGS="--retention-task-ids $(cat "$RETENTION_FILE") --retention-max-hurt ${RET_MAX_HURT:-0}"
  # Omit --retention-min-net unless explicitly set: passing 0 restores the old
  # "net >= 0" rule and disables the noise calibration.
  if [ -n "${RET_MIN_NET:-}" ]; then RETENTION_ARGS="$RETENTION_ARGS --retention-min-net $RET_MIN_NET"; fi
fi
EXTRA_ARGS=""
if [ -n "${EXTRA_SEEDS:-}" ]; then EXTRA_ARGS="--extra-seeds $EXTRA_SEEDS"; fi
mkdir -p "$(dirname "$OUT")"
"$PY" -m scripts.component_accept --alias theta0 --candidate-json "$CAND" \
  --task-ids "$IDS" --repeats 4 --workers 4 --max-steps 40 --seed 100 \
  --min-regression-delta "${MIN_DELTA:-0.5}" --harm-tolerance "${HARM:-0.02}" --gate-mode "${GATE_MODE:-benefit}" \
  --out "$OUT" --harness-out "${OUT%.json}_H1.json" --rollout-dir "${OUT%.json}_rollouts" \
  ${RETENTION_ARGS:-} ${EXTRA_ARGS:-}
echo "=== ext gate v4 done: $OUT ==="
