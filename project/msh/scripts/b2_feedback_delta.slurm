#!/bin/bash
#SBATCH -J msh-b2-feedback-delta
#SBATCH -p normal_test
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_feedback_delta_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_feedback_delta_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
IDS=$(cat manifests/b2_p0feedback_ids.txt)
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll \
  --data runs/b2/s3/p0feedback_forward.jsonl --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --adapters "theta0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --task-ids "$IDS" --greedy-match --max-length 4096 \
  --out runs/b2/s3/feedback_delta_theta0.json
echo "=== feedback delta done ==="
