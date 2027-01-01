#!/bin/bash
#SBATCH -J r2-r3
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/r2r3_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/r2r3_%A_%a.err
# Work order 2027-01-07:
#   task 0  R-2 blind extraction (sanity, not a gate)
#   task 1  R-3 128-episode R-Prefix diagnostic: R_hint - R_no_hint and MGM
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
if [ "$SLURM_ARRAY_TASK_ID" = "0" ]; then
  date +"R2 start %F %T"
  "$MSH/envs/vllm/bin/python" -m scripts.rprefix_leak --n 60 --frac 0.27 \
    --out runs/hijack_rl/rprefix_leak.json || echo "R2 FAILED"
  date +"R2 done %F %T"
else
  date +"R3 start %F %T"
  "$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode diag \
    --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct \
    --prompts 16 --g 8 --max-steps 5 --max-new 4096 --stop-tags \
    --rprefix-frac 0.27 --feedback weak \
    --out runs/hijack_rl/p2_rprefix.json || echo "R3 FAILED"
  date +"R3 done %F %T"
fi
