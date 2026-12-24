#!/bin/bash
#SBATCH -J msh-b2-e9-retry
#SBATCH -p 7495-128C-384G
#SBATCH -N 1 -n 1 -c 2
#SBATCH --time=02:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e9_retry_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e9_retry_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY="" PYTHONPATH="$MSH/project/msh"
export APPWORLD_ROOT="$MSH/extension/appworld-dev/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
cd "$MSH/project/msh"
"$MSH/extension/appworld-dev/env/bin/python" -m scripts.e9_propose \
  --repairs runs/full/b2_ladder32_merged/round_000/repairs.json \
  --records runs/b2/s3/p0fix_star_only.jsonl \
  --rollouts runs/b2/warmstart_rollout_s100 --alias theta0 \
  --out runs/b2/s3/e9_retry_empty.jsonl --summary runs/b2/s3/e9_proposals_retry.json \
  --propose-only --max-tokens 8000 \
  --task-ids 22cc237_3,302c169_2,5e3a9d2_6,60d0b5b_2,82e2fac_1,f4a7c2d_1,f8c2e5b_6
echo "=== e9 retry done ==="
