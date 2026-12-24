#!/bin/bash
#SBATCH -J msh-b2-int-smoke
#SBATCH -p normal_test
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_int_smoke_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_int_smoke_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.internalize_probe \
  --data runs/b2/s3/a1_candidates.jsonl --meta runs/b2/s3/a1_logprobs.json \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" --theta0 "$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --extra-data runs/b2/s3/per_level_repair_only.jsonl --out runs/b2/s3/internalize_smoke.json \
  --stratify-by nll --n-strata 5 --per-stratum 20 --max-steps 8 --limit 1 --max-length 8192
echo "=== int smoke done ==="
