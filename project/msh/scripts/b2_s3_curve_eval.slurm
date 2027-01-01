#!/bin/bash
#SBATCH -J s3-curve
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-17
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s3_curve_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s3_curve_%A_%a.err
# Step 3 evaluation: Bare MATH-500 avg@4 (no blueprint) at steps 20/40/60 of each arm.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(vanilla tacaAP biStrat biTraj biFull scaleMatched)
STEPS=(20 40 60)
i=$SLURM_ARRAY_TASK_ID
ARM=${ARMS[$((i % 6))]}; S=${STEPS[$((i / 6))]}
CK="runs/hijack_rl/s3_ckpt/${ARM}/step${S}"
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
[ -f "$CK/adapter_config.json" ] || { echo "skip $ARM step$S (no adapter)"; exit 0; }
date +"start $ARM step$S %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval --adapter "$CK" \
  --out "runs/hijack_rl/s3_${ARM}_step${S}.json" || echo "EVAL $ARM $S FAILED"
date +"done %A_%a %F %T"
