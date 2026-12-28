#!/bin/bash
#SBATCH -J hijack-cap
#SBATCH -p miggpuB
#SBATCH -N 1 -n 1 -c 6
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_cap_%x_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_cap_%x_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
cd "$MSH/project/msh"
ARGS="--arm $ARM --seed $SEED --steps $STEPS --prompts-per-step 16 --g 8 --eval-every 10 --eval-n 40 --correct-cap $CAP --good-scale ${GS:-1.0} --out runs/hijack_rl/grpo2_${TAG}_C${CAP}_s${SEED}.json"
[ "${NOHOOK:-0}" = "1" ] && ARGS="$ARGS --no-hook"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_router $ARGS
echo "=== cap run done $TAG C=$CAP seed=$SEED ==="
