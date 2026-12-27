#!/bin/bash
#SBATCH -J hijack-pre-syn
#SBATCH -p normal_test
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_pre_syncf_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_pre_syncf_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1 MSH_VLLM_MODEL_NAME=base MSH_VLLM_MAX_TOKENS=512
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
VLLM=$MSH/envs/vllm/bin/vllm; TPY=$MSH/envs/vllm/bin/python
LOG=$MSH/project/msh/runs/hijack_pre_syn_vllm_${SLURM_JOB_ID}.log
PID=""; cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }; trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port 8000 --dtype float16 \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -60 "$LOG"; exit 1; }; sleep 5; done
cd "$MSH/project/msh"
"$TPY" -m scripts.hijack_precheck_synth --n 10 --g 2 --variant compute --out runs/hijack_rl/precheck_synth_compute_fp16.json
echo "=== precheck synth job done ==="
