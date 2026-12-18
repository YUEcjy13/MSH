#!/bin/bash
#SBATCH -J msh-b2-ladder32
#SBATCH -p gpu-L20
#SBATCH -N 1 -n 1 -c 6
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_ladder32_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_ladder32_%j.err
# Formal S2 full-ladder repair, sharded 16+16 over the balanced 32-state panel.
# Submit twice: SHARD=a (gpu-L20) and SHARD=b (gpu-A6000).
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
SHARD=${SHARD:?set SHARD=a or b}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=theta0 MSH_VLLM_MAX_TOKENS=512 MSH_PROMPT_BUDGET=32768
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
THETA0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed
PANEL=$MSH/project/msh/runs/b2/stage2_ladder32_${SHARD}.json
VLLM=$MSH/envs/vllm/bin/vllm; PY=$BASE/env/bin/python
LOG=$MSH/project/msh/runs/b2_ladder32_vllm_${SHARD}_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enable-lora --max-loras 1 --max-lora-rank 16 \
  --lora-modules "theta0=$THETA0" --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
OUT_ROOT=$MSH/project/msh/runs/full
RUN_ID=b2_ladder32_${SHARD}_${SLURM_JOB_ID}
RD=$OUT_ROOT/$RUN_ID/round_000
# create_b2_run creates the run directory and refuses to reuse an existing one;
# do not mkdir $RD before it.
$PY -m scripts.create_b2_run "$OUT_ROOT" "$RUN_ID"
mkdir -p "$RD"
# checkpoint after every repaired state; survives walltime timeout
export MSH_REPAIRS_PARTIAL=$RD/repairs.partial.json
echo "=== S2 ladder32 shard $SHARD: $(python3 -c "import json;print(len(json.load(open('$PANEL'))['task_ids']))") states ==="
date
$PY -m scripts.round_diagnose --run-id "$RUN_ID" --round 0 --alias theta0 \
  --split train --panel "$PANEL" --m 4 --n-cont 3 --workers 2 --max-steps 40 --beta 0.5 \
  --kappa-max 0.5 --full-ladder --export-all-levels --verify-all-levels \
  --continuation-extra 0 --iterative --max-fix 3 --out-root "$OUT_ROOT"
date
echo "=== ladder32 shard $SHARD done: $RUN_ID ==="
