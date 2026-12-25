#!/bin/bash
#SBATCH -J msh-b2-p12
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p12_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p12_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.internalize_probe \
  --data runs/b2/s3/a1_candidates.jsonl --meta runs/b2/s3/a1_logprobs.json \
  --ids-file runs/b2/s3/p1a40_ids.txt \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" --theta0 "$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --out runs/b2/s3/p1_2_internalize40.json \
  --max-steps 64 --eval-every 0,1,2,4,8,16,32,64 --max-length 8192
echo "=== p1_2 done ==="
