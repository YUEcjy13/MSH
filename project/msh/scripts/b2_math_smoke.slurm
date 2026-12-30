#!/bin/bash
#SBATCH -J math-smoke
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/math_smoke_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/math_smoke_%j.err
# Work order 2026-12-31c step 2: Plan C1 smoke.  Two hard gates before any
# 128-episode run -- tool_call_traj_frac >= 0.50 and parse_fail_rate < 0.05.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"
MODEL="$MSH/model/Qwen3-4B-Thinking-2507"
date +"start %F %T"
for B in 2048 4096; do
  "$PY" -m scripts.math_probe --mode smoke --model "$MODEL" \
    --prompts 4 --g 1 --max-steps 8 --max-new "$B" \
    --out "runs/hijack_rl/math_smoke_${B}.json" || echo "SMOKE ${B} FAILED"
  date +"smoke ${B} done %F %T"
done
echo "=== math smoke complete ==="
