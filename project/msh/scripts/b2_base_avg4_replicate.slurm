#!/bin/bash
#SBATCH -J base-avg4-rep
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/base_avg4_rep_%A.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/base_avg4_rep_%A.err
# The avg@4 base cell (0.3550) disagrees with two same-code 500x1 base runs (0.4180,
# 0.4100) while the vanilla arm agrees across calibers (0.3710 vs 0.3740).  One
# replicate decides whether the base cell is anomalous or the caliber is.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval --samples 4 --max-model-len 24576 \
  --out runs/hijack_rl/avg4_base_rep.json || echo "REPLICATE FAILED"
date +"done %F %T"
