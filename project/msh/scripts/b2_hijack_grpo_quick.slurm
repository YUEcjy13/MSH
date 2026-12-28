#!/bin/bash
#SBATCH -J hijack-grpo-q
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_grpoq_%x_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_grpoq_%x_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_router --arm "$ARM" --seed "$SEED" \
  --steps 10 --prompts-per-step 16 --g 8 --eval-every 5 --eval-n 40 \
  --out "runs/hijack_rl/grpoq_${ARM}_s${SEED}.json"
echo "=== grpo quick done $ARM seed $SEED ==="
