#!/bin/bash
#SBATCH -J msh-b2-auth-sub
#SBATCH -p 7495-128C-384G
#SBATCH -N 1 -n 1 -c 2
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_auth_sub_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_auth_sub_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY="" PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/extension/appworld-dev/env/bin/python" -m scripts.auth_subclasses \
  --taxonomy "${TAXONOMY:-runs/b2/s3/failure_taxonomy_final.json}" \
  --out "${OUT:-runs/b2/s3/auth_subclasses.json}"
echo "=== auth subclasses done ==="
