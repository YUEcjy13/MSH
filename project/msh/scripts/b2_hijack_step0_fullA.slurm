#!/bin/bash
#SBATCH -J hijack-step0-full
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_step0_fullA_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_step0_fullA_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1 MSH_VLLM_MODEL_NAME=base MSH_VLLM_MAX_TOKENS=512 MSH_VLLM_TEMPERATURE=1.0
MODEL=$MSH/model/Qwen3-4B-Instruct-2507; VLLM=$MSH/envs/vllm/bin/vllm; TPY=$MSH/envs/vllm/bin/python
LOG=$MSH/project/msh/runs/hijack_step0_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 16384 --gpu-memory-utilization 0.85 --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -60 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
"$TPY" -m scripts.hijack_precheck_bird --n 80 --g 4 --out runs/hijack_rl/precheck_bird_n80g4.json
"$TPY" -m scripts.hijack_precheck_code --n 80 --g 4 --out runs/hijack_rl/precheck_code_n80g4.json
echo "=== step0 full done ==="
