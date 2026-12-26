#!/bin/bash
#SBATCH -J msh-p22bq8
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p22bq8a6_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p22bq8a6_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.rescore_own_leadin --data runs/b2/s3/per_level_repair_only.jsonl \
  --base "$MSH/model/Qwen3-8B" --out runs/b2/s3/p22b_qwen8b_lead1500.json --max-lead-tokens 1500
echo "=== p22bq8 done ==="
