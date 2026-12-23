#!/bin/bash
#SBATCH -J msh-b2-e1b
#SBATCH -p normal_test
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e1b_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e1b_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.e1b_gate_scores \
  --data "${DATA:-runs/b2/s3/p0fix_star_only.jsonl}" \
  --metrics "${METRICS:-runs/b2/s3/lr_scan/action_metrics.json}" \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --adapter "$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --out "${OUT:-runs/b2/s3/e1b_gate_scores.json}"
echo "=== e1b done ==="
