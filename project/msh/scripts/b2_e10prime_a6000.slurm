#!/bin/bash
#SBATCH -J msh-b2-e10pa
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e10prime_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e10prime_%j.err
# E10': replay-only control.  Same 193 rows as arm8b but the 17 repair rows
# replaced by 17 re-sampled success rows; same 8 passes from the same 8B
# warm-start.  Evaluate alone on the 22-state panel (k=4).
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=replay8b MSH_VLLM_MAX_TOKENS=512 MSH_PROMPT_BUDGET=32768
MODEL=$MSH/model/Qwen3-8B
WARM=$MSH/project/msh/runs/b2/warmstart_adapter_8b
ARM=$MSH/project/msh/runs/b2/arms_replay_only/msh_8b
PY="$MSH/envs/vllm/bin/python"; VLLM=$MSH/envs/vllm/bin/vllm
"$PY" -m scripts.train_sft --model "$MODEL" --data runs/b2/arms_replay_only_mix.jsonl \
  --init-adapter "$WARM" --out "$ARM" --epochs 8 --lr 1e-4 --batch-size 1 \
  --grad-accum 8 --max-length 12288
LOG=$MSH/project/msh/runs/b2_e10prime_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enable-lora --max-loras 1 --max-lora-rank 16 \
  --lora-modules "replay8b=$ARM" --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
IDS=$(python -c "import json;print(','.join(json.load(open('manifests/b2_panel22_fail.json'))['task_ids']))")
"$BASE/env/bin/python" -m scripts.eval_matrix --split train --aliases replay8b --harnesses H0 \
  --task-ids "$IDS" --repeats 4 --workers 4 --max-steps 40 --seed 100 \
  --rollout-dir runs/b2/s3/e10prime.json/rollouts \
  --out runs/b2/s3/e10prime.json
echo "=== e10prime done ==="
