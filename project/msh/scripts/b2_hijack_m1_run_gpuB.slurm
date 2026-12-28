#!/bin/bash
#SBATCH -J hijack-m1
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 6
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_m1_smoke_%x_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_m1_smoke_%x_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_mbpp --arm "$ARM" --seed "$SEED" \
  --steps 60 --prompts-per-step 8 --g 8 --eta 2.0 --eval-every 15 --eval-n 100 \
  --out "runs/hijack_rl/grpo_m1_${ARM}_s${SEED}.json"
echo "=== m1 run done $ARM seed $SEED ==="
