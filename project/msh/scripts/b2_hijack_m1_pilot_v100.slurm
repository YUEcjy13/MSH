#!/bin/bash
#SBATCH -J hijack-m1-pilot
#SBATCH -p gpu_v100
#SBATCH -N 1 -n 1 -c 6
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_m1_pilotV_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_m1_pilotV_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSH_DTYPE=float16
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_mbpp --arm vanilla --seed 0 \
  --steps 5 --prompts-per-step 20 --g 8 --eval-every 5 --eval-n 10 --pilot \
  --out runs/hijack_rl/m1_pilot_vanilla_s0.json
echo "=== m1 pilot done ==="
