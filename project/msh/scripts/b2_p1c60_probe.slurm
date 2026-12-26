#!/bin/bash
#SBATCH -J msh-p1c60pr
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p1c60pr_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p1c60pr_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll --data runs/b2/s3/p1c60_candidates.jsonl \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" --adapters "theta0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --out runs/b2/s3/p1c60_probe.json --greedy-match --max-length 8192
echo "=== p1c60 probe done ==="
