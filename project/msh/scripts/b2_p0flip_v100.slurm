#!/bin/bash
#SBATCH -J msh-b2-p0flip
#SBATCH -p gpu_v100_low
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0flip_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0flip_%j.err
# G1: exact emission of a* on the 17 repaired states, theta0 vs the feedback
# adapter, plus whether the first-token argmax flips.  17 rows x 2 adapters.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll \
  --data "${DATA:-runs/b2/s3/p0fix_star_only.jsonl}" \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --adapters "theta0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed,feedback=$MSH/project/msh/runs/b2/s3/feedback_kl_s100" \
  --out "${OUT:-runs/b2/s3/p0flip.json}" --greedy-match --max-length ${MAX_LEN:-12288}
echo "=== p0flip done ==="
