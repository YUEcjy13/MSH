#!/bin/bash
#SBATCH -J bfcl-a2
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/bfcl_a2_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/bfcl_a2_%j.err
# Subtask A part 2 only: 4096 budget. The 2048 half already ran (bfcl_probe_2048.json).
# max-model-len raised to 40960: one long-context prompt is 32869 tokens.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BFCL=$MSH/third_party/EnvAsScaffold/agent_system/environments/env_package/bfcl/berkeley_function_call_leaderboard
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/project/msh/scripts/_gymshim:$MSH/third_party/EnvAsScaffold:$MSH/project/msh:$BFCL"
export RAY_DEDUP_LOGS=0 RAY_DISABLE_IMPORT_WARNING=1
export RAY_TMPDIR=/tmp/ray_$UID
cd "$MSH/project/msh"
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.bfcl_probe --mode probe \
  --model "$MSH/model/Qwen3-4B-Thinking-2507" \
  --prompts 1 --g 8 --max-new 4096 --max-model-len 40960 --max-steps 20 --dump-n 4 \
  --out runs/hijack_rl/bfcl_probe_4096.json || echo "A2 FAILED"
date +"A2 done %F %T"
