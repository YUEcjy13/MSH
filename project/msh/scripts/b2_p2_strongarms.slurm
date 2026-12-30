#!/bin/bash
#SBATCH -J p2-strongarm
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_sa_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_sa_%A_%a.err
# Strong-feedback counterpart to the weak five-arm run: same two arms that matter
# for the loop (vanilla = no projection, biTraj = the method), strong regime.
# Runs concurrently with the weak array so the contrast is same-seed, same-batch.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(vanilla biTraj)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start strong-$ARM %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_trainer \
  --arm "$ARM" --feedback strong --steps 60 --prompts 16 --g 8 --max-steps 5 \
  --max-new 4096 --lr 1e-6 --seed 0 \
  --ckpt "runs/hijack_rl/p2_ckpt_strong_${ARM}" \
  --out "runs/hijack_rl/p2_train_strong_${ARM}.json" || echo "ARM strong-$ARM FAILED"
date +"done strong-$ARM %F %T"
