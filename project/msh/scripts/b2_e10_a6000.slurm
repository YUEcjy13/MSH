#!/bin/bash
#SBATCH -J msh-b2-e10a
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e10_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e10_%j.err
# E10: positive control.  8B warm-start vs the 8-pass action-only arm on the
# 22-state panel; report the emittable (3) and non-emittable (14) subgroups.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=warm8b MSH_VLLM_MAX_TOKENS=512 MSH_PROMPT_BUDGET=32768
MODEL=$MSH/model/Qwen3-8B
WARM=$MSH/project/msh/runs/b2/warmstart_adapter_8b
ARM=$MSH/project/msh/runs/b2/arms_action_only/msh_8b
VLLM=$MSH/envs/vllm/bin/vllm; PY=$BASE/env/bin/python
LOG=$MSH/project/msh/runs/b2_e10_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enable-lora --max-loras 2 --max-lora-rank 16 \
  --lora-modules "warm8b=$WARM" "arm8b=$ARM" --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
IDS=$(python -c "import json;print(','.join(json.load(open('manifests/b2_panel22_fail.json'))['task_ids']))")
"$PY" -m scripts.eval_matrix --split train --aliases warm8b,arm8b --harnesses H0 \
  --task-ids "$IDS" --repeats 4 --workers 4 --max-steps 40 --seed 100 \
  --subgroups-file runs/b2/s3/e10_subgroups.json \
  --primary "arm8b|H0 vs warm8b|H0" \
  --rollout-dir runs/b2/s3/e10_rollouts \
  --out "${OUT:-runs/b2/s3/e10.json}"
echo "=== e10 done ==="
