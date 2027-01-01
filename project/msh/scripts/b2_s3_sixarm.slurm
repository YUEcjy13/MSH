#!/bin/bash
#SBATCH -J s3-sixarm
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --array=0-5
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s3_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s3_%A_%a.err
# Work order 2027-01-11 Step 3: prompt-50% six-arm, 60 steps, seed 0.
#   task 0 vanilla      1 tacaAP      2 biStrat
#   task 3 biTraj       4 biFull      5 scaleMatched (pre-registered gamma from
#                                        runs/hijack_rl/s2_gamma_ref.txt)
# Snapshots every 20 steps for the Bare MATH-500 curve; final ckpt keeps optimizer.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(vanilla tacaAP biStrat biTraj biFull scaleMatched)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
GAMMA_ARGS=()
if [ "$ARM" = scaleMatched ]; then
  [ -f runs/hijack_rl/s2_gamma_ref.txt ] || { echo "no pre-registered gamma"; exit 2; }
  GAMMA_ARGS=(--scale-gamma "$(cat runs/hijack_rl/s2_gamma_ref.txt)")
fi
date +"start $ARM %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_trainer \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct --arm "$ARM" \
  --steps 60 --prompts 16 --g 8 --max-steps 5 --max-new 4096 --lr 1e-6 --seed 0 \
  --feedback weak --rprefix-frac 0.5 --snapshot-every 20 \
  --ckpt "runs/hijack_rl/s3_ckpt" --out "runs/hijack_rl/s3_${ARM}.json" \
  "${GAMMA_ARGS[@]}" || echo "ARM $ARM FAILED"
date +"done $ARM %F %T"
