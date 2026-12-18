#!/bin/bash
#SBATCH -J msh-b2-s3-eval
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_s3_eval_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_s3_eval_%j.err
# Paired S3 evaluation: one (MSH adapter, warm_only adapter) seed pair on dev_sel_ext k=8.
# Env: ALIAS_A PATH_A ALIAS_B PATH_B OUT [REPEATS] [PRIMARY]
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
: "${ALIAS_A:?}" "${PATH_A:?}" "${ALIAS_B:?}" "${PATH_B:?}" "${OUT:?}"
REPEATS=${REPEATS:-8}
PRIMARY=${PRIMARY:-${ALIAS_A}|H0 vs ${ALIAS_B}|H0}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MAX_TOKENS=512 MSH_PROMPT_BUDGET=32768
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
VLLM=$MSH/envs/vllm/bin/vllm; PY=$BASE/env/bin/python
LOG=$MSH/project/msh/runs/b2_s3_eval_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enable-lora --max-loras 2 --max-lora-rank 16 \
  --lora-modules "$ALIAS_A=$PATH_A" "$ALIAS_B=$PATH_B" \
  --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
IDS=$(cat manifests/b2_full_dev_sel_ext.txt)
mkdir -p "$OUT"
$PY -m scripts.eval_matrix --split dev_sel_ext --task-ids "$IDS" \
  --aliases "$ALIAS_A,$ALIAS_B" --harnesses H0 --out "$OUT" \
  --repeats "$REPEATS" --workers 4 --max-steps 40 --group-by scenario \
  --n-boot 2000 --primary "$PRIMARY" --rollout-dir "$OUT/rollouts"
echo "=== S3 pair done: $ALIAS_A vs $ALIAS_B -> $OUT ==="
