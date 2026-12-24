#!/bin/bash
#SBATCH -J msh-b2-intl
#SBATCH -p gpu-L20
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_int_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_int_%j.err
# P0-2: per-action internalization probe (fresh LoRA per action; steps-to-emit).
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.internalize_probe \
  --data runs/b2/s3/a1_candidates.jsonl \
  --meta runs/b2/s3/a1_logprobs.json \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --theta0 "$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --extra-data runs/b2/s3/per_level_repair_only.jsonl \
  --out "${OUT:-runs/b2/s3/internalize_a1.json}" \
  --stratify-by nll --n-strata 5 --per-stratum 20 --max-steps 64
echo "=== internalize done ==="
