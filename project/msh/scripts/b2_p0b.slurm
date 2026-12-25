#!/bin/bash
#SBATCH -J msh-b2-p0b
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0b_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0b_%j.err
# P0-b: rescore A1 and ladder candidates behind theta0's own lead-in.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"; MODEL="$MSH/model/Qwen3-4B-Instruct-2507"; THETA0="$MSH/project/msh/runs/b2/warmstart_adapter_3seed"
"$PY" -m scripts.rescore_own_leadin --data runs/b2/s3/a1_candidates.jsonl \
  --base "$MODEL" --theta0 "$THETA0" --out runs/b2/s3/a1_own_leadin_v2.json --max-length 8192
"$PY" -m scripts.rescore_own_leadin --data runs/b2/s3/per_level_repair_only.jsonl \
  --base "$MODEL" --theta0 "$THETA0" --out runs/b2/s3/per_level_own_leadin_v2.json --max-length 8192
echo "=== p0b done ==="
