#!/bin/bash
#SBATCH -J msh-b2-a1p
#SBATCH -p 7495-128C-384G
#SBATCH -N 1 -n 1 -c 2
#SBATCH --time=05:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_a1p_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_a1p_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY="" PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/extension/appworld-dev/env/bin/python" -m scripts.a1_dense \
  --records runs/b2/s3/feedback_kl_sweep_records.jsonl \
  --repairs runs/full/b2_ladder32_merged/round_000/repairs.json \
  --out runs/b2/s3/a1_candidates.jsonl --summary runs/b2/s3/a1_summary.json \
  --n "${N:-3}" --max-tokens 4000
echo "=== a1 propose done ==="
