#!/bin/bash
#SBATCH -J p2-arm
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_arm_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_arm_%A_%a.err
# Work order 2027-01-03 step 4: five arms, weak regime, seed 0, 60 steps.
# One job per arm (array) so the arms run concurrently -- the total GPU-hours are
# unchanged, only the wall clock shrinks.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(vanilla tacaAP biGroup biTraj scaleMatched)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start $ARM %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_trainer \
  --arm "$ARM" --steps 60 --prompts 16 --g 8 --max-steps 5 --max-new 4096 \
  --lr 1e-6 --seed 0 \
  --ckpt "runs/hijack_rl/p2_ckpt_${ARM}" \
  --out "runs/hijack_rl/p2_train_${ARM}.json" || echo "ARM $ARM FAILED"
date +"done $ARM %F %T"
