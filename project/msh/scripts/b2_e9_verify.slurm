#!/bin/bash
#SBATCH -J msh-b2-e9v
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e9v_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e9v_%j.err
# E9 verification: no teacher calls; splice each proposed call, run three
# unaided continuations, keep Q_hat>=0.5, then probe theta0 for ell/L.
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
LOG=$MSH/project/msh/runs/b2_e9v_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enable-lora --max-loras 1 --max-lora-rank 16 \
  --lora-modules "theta0=$THETA0" --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
"$PY" -m scripts.e9_propose \
  --repairs runs/full/b2_ladder32_merged/round_000/repairs.json \
  --records runs/b2/s3/p0fix_star_only.jsonl \
  --rollouts runs/b2/warmstart_rollout_s100 --alias theta0 \
  --candidates runs/b2/s3/e9_proposals_all.json \
  --out runs/b2/s3/e9_short.jsonl --summary runs/b2/s3/e9_summary.json --n 3
kill -9 "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; PID=""
sleep 5
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll \
  --data runs/b2/s3/e9_short.jsonl --base "$MODEL" \
  --adapters "theta0=$THETA0" --out runs/b2/s3/e9_probe.json \
  --greedy-match --max-length 12288
echo "=== e9 verify done ==="
