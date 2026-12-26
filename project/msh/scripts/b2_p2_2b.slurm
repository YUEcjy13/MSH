#!/bin/bash
#SBATCH -J msh-p22b
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p22b_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p22b_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"
echo "=== (1) base Qwen3-4B own-lead ==="
"$PY" -m scripts.rescore_own_leadin --data runs/b2/s3/per_level_repair_only.jsonl \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" --out runs/b2/s3/p22b_qwen4b.json --max-lead-tokens 400
echo "=== (2) base Qwen3-8B own-lead ==="
"$PY" -m scripts.rescore_own_leadin --data runs/b2/s3/per_level_repair_only.jsonl \
  --base "$MSH/model/Qwen3-8B" --out runs/b2/s3/p22b_qwen8b.json --max-lead-tokens 400
echo "=== (3) base Mistral-7B own-lead (converted data) ==="
"$PY" -m scripts.rescore_own_leadin --data runs/b2/s3/per_level_repair_only_mistral.jsonl \
  --base "$MSH/model/Mistral-7B-Instruct-v0.3" --out runs/b2/s3/p22b_mistral.json --max-lead-tokens 400
echo "=== p22b done ==="
