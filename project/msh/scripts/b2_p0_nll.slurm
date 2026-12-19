#!/bin/bash
#SBATCH -J msh-b2-p0-nll
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0_nll_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_p0_nll_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
TASKS=$(cat manifests/b2_panel22_ids.txt)
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll \
  --data runs/b2/arms/msh/mix.jsonl \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --adapters "theta0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed,warm=$MSH/project/msh/runs/b2/s3/adapters/warm_only_s100,msh=$MSH/project/msh/runs/b2/s3/adapters/msh_s100,L4=$MSH/project/msh/runs/b2/s3/adapters/L4_s100" \
  --task-ids "$TASKS" \
  --out runs/b2/s3/a_star_nll_s100.json
echo "=== P0 NLL done ==="
