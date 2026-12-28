#!/bin/bash
#SBATCH -J hijack-grpo-smoke
#SBATCH -p miggpuB
#SBATCH -N 1 -n 1 -c 6
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_grpo_smoke_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_grpo_smoke_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_router --arm vanilla --seed 0 --steps 2 \
  --prompts-per-step 4 --g 2 --eval-every 1 --eval-n 8 \
  --out runs/hijack_rl/grpo_smoke.json
echo "=== grpo smoke done ==="
