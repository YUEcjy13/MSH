#!/bin/bash
#SBATCH -J hint-probe
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hint_probe_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hint_probe_%A_%a.err
# Work order 2027-01-13 S-2: rollout-only heterogeneity screen.
#   task 0 milestone (intermediate numeric value)
#   task 1 code      (runnable print of the same intermediate)
# 64 prompts x G8 = 512 episodes each, same settings as the Step-2 smoke.
# Gate: dR >= +15pp with z >= 4.0.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
KINDS=(milestone code); K=${KINDS[$SLURM_ARRAY_TASK_ID]}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start $K %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode diag \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct \
  --prompts 64 --g 8 --max-steps 5 --max-new 4096 --stop-tags \
  --hint-kind "$K" --out "runs/hijack_rl/s2_hint_${K}.json" || echo "PROBE $K FAILED"
date +"done $K %F %T"
