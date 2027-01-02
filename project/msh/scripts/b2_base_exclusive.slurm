#!/bin/bash
#SBATCH -J base-excl
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/base_excl_%A.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/base_excl_%A.err
# Work order 2027-01-19 D: the avg@4 base cell (0.355/0.361) disagrees with two 500x1
# runs (0.410/0.418).  A/B/C ruled out code-path and variance explanations, leaving
# concurrency (both avg@4 runs shared the node with 4 evals -> RECOMPUTE preemption).
# This is a single job on the node, with a capped sequence count, so the comparison is
# free of that confound.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval --samples 4 --max-model-len 24576 \
  --out runs/hijack_rl/base_exclusive_avg4.json || echo "EXCLUSIVE FAILED"
date +"done %F %T"
