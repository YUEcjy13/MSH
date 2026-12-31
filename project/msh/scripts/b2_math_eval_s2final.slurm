#!/bin/bash
#SBATCH -J eval-s2f
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/eval_s2f_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/eval_s2f_%A_%a.err
# Re-score seed-2 biTraj/scaleMatched on their FINAL 60-step checkpoints: the
# array earlier caught them mid-training, the same trap as scaleMatched@50.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(biTraj scaleMatched)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start $ARM %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval \
  --adapter "runs/hijack_rl/p2_ckpt_s2_${ARM}/${ARM}" \
  --out "runs/hijack_rl/eval_s2_${ARM}_final.json" || echo "EVAL $ARM FAILED"
date +"done $ARM %F %T"
