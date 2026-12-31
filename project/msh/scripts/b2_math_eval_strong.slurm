#!/bin/bash
#SBATCH -J eval-strong
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/eval_strong_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/eval_strong_%j.err
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
for ARM in strong_vanilla strong_biTraj; do
  CK="runs/hijack_rl/p2_ckpt_${ARM}/${ARM#strong_}"
  CK="runs/hijack_rl/p2_ckpt_${ARM}/${ARM}"
  [ -f "$CK/adapter_config.json" ] || CK="runs/hijack_rl/p2_ckpt_${ARM}"
  [ -f "$CK/adapter_config.json" ] || { echo "skip $ARM"; continue; }
  date +"eval $ARM %F %T"
  "$MSH/envs/vllm/bin/python" -m scripts.math_eval --adapter "$CK" \
    --out "runs/hijack_rl/eval_${ARM}.json" || echo "EVAL $ARM FAILED"
done
date +"done %F %T"
