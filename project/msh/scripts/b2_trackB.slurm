#!/bin/bash
#SBATCH -J trackB
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --array=0-1
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/trackB_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/trackB_%A_%a.err
# Work order 2027-01-13 Track B (S-2 failed the gate): does EB stop module 1 from
# fitting noise at dR ~ 0?
#   task 0 biStrat   (fixed eta = 2)
#   task 1 biStratEB (weight tau2/(tau2+v), unbiased v, 5-batch window)
# Same regime as the Step-2 smoke: prompt 50%, 60 steps, lr 1e-6, seed 0, MBPP-free.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(biStrat biStratEB); ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start $ARM %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_trainer \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct --arm "$ARM" \
  --steps 60 --prompts 16 --g 8 --max-steps 5 --max-new 4096 --lr 1e-6 --seed 0 \
  --feedback weak --rprefix-frac 0.5 --snapshot-every 20 --eb-window-batches 5 \
  --ckpt "runs/hijack_rl/trackB_ckpt" --out "runs/hijack_rl/trackB_${ARM}.json" \
  || echo "ARM $ARM FAILED"
date +"done $ARM %F %T"
