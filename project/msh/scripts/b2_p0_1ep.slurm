#!/bin/bash
#SBATCH -J msh-b2-p0-1ep
#SBATCH -p normal_test
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0_1ep_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0_1ep_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll \
  --data "${DATA:-runs/b2/s3/p0fix_star_only.jsonl}" \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --adapters "theta1_1ep=$MSH/project/msh/runs/full/round1_v5_lr5e5_sft/adapter" \
  --out "${OUT:-runs/b2/s3/p0fix_1ep.json}" --greedy-match --max-length 8192
echo "=== p0 1ep done ==="
