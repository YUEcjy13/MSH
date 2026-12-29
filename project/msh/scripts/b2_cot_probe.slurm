#!/bin/bash
#SBATCH -J cot-probe
#SBATCH -p miggpuB
#SBATCH -N 1 -n 1 -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/cot_probe_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/cot_probe_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.probe_cot_len \
  --prompt-file runs/hijack_rl/c1diag2_debug.txt \
  --model "$MSH/model/Qwen3-4B-Thinking-2507" \
  --budgets 4096 --n 1 --out runs/hijack_rl/cot_probe_4096.json
echo "=== cot probe done ==="
