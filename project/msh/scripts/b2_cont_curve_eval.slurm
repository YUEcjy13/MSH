#!/bin/bash
#SBATCH -J cont-curve
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-11
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/cont_curve_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/cont_curve_%A_%a.err
# P2 fork curve: Bare MATH-500 at every 20-step snapshot of the seed-0 continuation.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(vanilla biTraj)
STEPS=(80 100 120 140 160 180)
i=$SLURM_ARRAY_TASK_ID
ARM=${ARMS[$((i % 2))]}; S=${STEPS[$((i / 2))]}
CK="runs/hijack_rl/p2_cont_s0_${ARM}/${ARM}/step${S}"
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
[ -f "$CK/adapter_config.json" ] || { echo "skip $ARM step$S (no adapter)"; exit 0; }
date +"start $ARM step$S %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval --adapter "$CK" \
  --out "runs/hijack_rl/cont_${ARM}_step${S}.json" || echo "CURVE $ARM $S FAILED"
date +"done %A_%a %F %T"
