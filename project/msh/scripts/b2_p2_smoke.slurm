#!/bin/bash
#SBATCH -J p2-smoke
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_smoke_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_smoke_%j.err
# Work order 2027-01-03 step 3: 1-step trainer smoke for every arm.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_trainer \
  --arm vanilla --steps 1 --prompts 4 --g 8 --max-steps 5 --max-new 4096 \
  --ckpt runs/hijack_rl/p2_ckpt_smoke --out runs/hijack_rl/p2_smoke_vanilla.json || echo "SMOKE FAILED"
date +"smoke done %F %T"
