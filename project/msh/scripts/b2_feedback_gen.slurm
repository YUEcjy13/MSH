#!/bin/bash
#SBATCH -J msh-b2-feedback
#SBATCH -p normal_test
#SBATCH -N 1 -n 1 -c 2
#SBATCH --time=00:25:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_feedback_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_feedback_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY="" PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/envs/msh/bin/python" scripts/b2_feedback_gen.py
echo "=== feedback generation done ==="
