#!/bin/bash
#SBATCH -J msh-b2-a1sl
#SBATCH -p gpu-L20
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_a1s_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_a1s_%j.err
# A1: forward-only ell / per-token logprobs for the 315 teacher candidates.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll \
  --data runs/b2/s3/a1_candidates.jsonl --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --adapters "theta0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --out "${OUT:-runs/b2/s3/a1_logprobs.json}" --greedy-match --max-length 12288
echo "=== a1 score done ==="
