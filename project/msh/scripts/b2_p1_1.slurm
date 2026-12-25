#!/bin/bash
#SBATCH -J msh-b2-p11
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p11_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p11_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.p1_1_prefix_gen \
  --data runs/b2/s3/per_level_repair_only.jsonl --mapping runs/b2/s3/p1b/mapping.json --levels runs/b2/s3/per_level_ell_table.json \
  --base "$MSH/model/Qwen3-4B-theta0-merged" --out runs/b2/s3/p11_prefix_gen_v2.json --max-length 8192
echo "=== p11 done ==="
