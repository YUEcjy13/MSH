#!/bin/bash
#SBATCH -J hijack-m1-smoke
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_m1_smokeB_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_m1_smokeB_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_mbpp --arm vanilla --seed 0 \
  --steps 1 --prompts-per-step 4 --g 2 --eval-every 1 --eval-n 2 --pilot \
  --out runs/hijack_rl/m1_smoke_gpuB.json
echo "=== m1 smokeB done ==="
