#!/bin/bash
#SBATCH -J hijack-m1-dbg
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_m1_dbg100b_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_m1_dbg100b_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MSH_DEBUG_TEXT=1 MSH_GEN_CHUNK=8 MSH_TRAIN_MB=1
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_mbpp --arm vanilla --seed 1 \
  --steps 2 --prompts-per-step 2 --g 2 --eval-every 1 --eval-n 100 --pilot \
  --out runs/hijack_rl/m1_dbg100b_seed1.json
echo "=== m1 dbg100b done ==="
