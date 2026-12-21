#!/bin/bash
#SBATCH -J msh-b2-ext-rec
#SBATCH -p normal_test
#SBATCH -N 1 -n 1 -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_ext_rec_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_ext_rec_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY="" PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.round_harness_probe --run-id b2_ext_rec_20261221 --round 0 --n-min 3 --use-synthesizer --trigger-after 2 --out-root "$MSH/project/msh/runs/full"
echo "=== recurrence ext probe done ==="
