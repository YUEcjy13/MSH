#!/bin/bash
#SBATCH -J msh-b2-p1b-tr
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p1b_tr_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p1b_tr_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.p1b_train_adapters \
  --data runs/b2/s3/per_level_repair_only.jsonl --levels runs/b2/s3/per_level_ell_table.json \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" --theta0 "$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --out runs/b2/s3/p1b --steps 16 --max-length 8192
echo "=== p1b train done ==="
