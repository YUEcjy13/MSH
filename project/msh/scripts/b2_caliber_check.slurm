#!/bin/bash
#SBATCH -J caliber
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/caliber_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/caliber_%A_%a.err
# Caliber check for S-4: the historical base (0.410) and seed-0 vanilla (0.3573) were
# measured at 500x1.  Today's avg@4 gives base 0.3550, a 5.5pp gap, so re-measure both
# arms at 500x1 on the same day and hardware before drawing any conclusion.
#   task 0 base       task 1 seed-0 vanilla (60 steps)
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
i=$SLURM_ARRAY_TASK_ID
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
if [ "$i" = "0" ]; then
  "$MSH/envs/vllm/bin/python" -m scripts.math_eval --max-model-len 24576 \
    --out runs/hijack_rl/rebase_base_500x1.json
else
  "$MSH/envs/vllm/bin/python" -m scripts.math_eval --max-model-len 24576 \
    --adapter runs/hijack_rl/p2_ckpt_vanilla/vanilla \
    --out runs/hijack_rl/rebase_s0vanilla_500x1.json
fi || echo "CALIBER FAILED"
date +"done %F %T"
