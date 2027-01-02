#!/bin/bash
#SBATCH -J code-dump
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/code_dump_%A.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/code_dump_%A.err
# Work order 2027-01-15 S-1b: verbatim trajectories under the `code` hint, to decide
# whether the -7.0pp comes from a hint-induced early answer or from an injection bug.
# 8 groups x G8 = 64 episodes; the first 16 trajectories are dumped in full.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode diag \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct \
  --prompts 8 --g 8 --max-steps 5 --max-new 4096 --stop-tags \
  --hint-kind code --dump-traj 16 --out runs/hijack_rl/s2_code_dump.json \
  || echo "DUMP FAILED"
date +"done %F %T"
