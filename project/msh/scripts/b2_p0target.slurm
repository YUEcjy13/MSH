#!/bin/bash
#SBATCH -J msh-b2-p0target
#SBATCH -p gpu_v100_low
#SBATCH -N 1 -n 1 -c 3
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0target_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0target_%j.err
# G3': the training objective itself (KL no-feedback || feedback) on the failed
# action's tokens, theta0 vs the feedback adapter; 17 states x 2 contexts x 2
# adapters.  8k because 12k OOMs on the 32GB V100.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.probe_feedback_target \
  --data "${DATA:-runs/b2/s3/p0fix_forward.jsonl}" \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --adapters "theta0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed,feedback=$MSH/project/msh/runs/b2/s3/feedback_kl_s100" \
  --out "${OUT:-runs/b2/s3/p0target.json}" --max-length "${MAX_LEN:-8192}"
echo "=== p0target done ==="
