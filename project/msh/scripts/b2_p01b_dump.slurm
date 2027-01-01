#!/bin/bash
#SBATCH -J p01b
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p01b_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p01b_%j.err
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode diag \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct --prompts 1 --g 8 \
  --max-steps 5 --max-new 4096 --stop-tags --rprefix-frac 0.5 --dump-traj 8 \
  --out runs/hijack_rl/p01b_dump.json || echo FAILED
date +"done %F %T"
