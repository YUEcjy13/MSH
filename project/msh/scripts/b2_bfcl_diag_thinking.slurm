#!/bin/bash
#SBATCH -J bfcl-think
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/bfcl_think_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/bfcl_think_%j.err
# Work order 2026-12-31 P1: identical to the 2026-12-30c run except the model.
# FEEs (L211) train Qwen3-4B-Thinking-2507, not Instruct-2507, and multi-turn
# function calling is exactly where the two variants diverge.  Same base split,
# balanced hints, 128 episodes, 4096 budget -- only --model changes.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BFCL=$MSH/third_party/EnvAsScaffold/agent_system/environments/env_package/bfcl/berkeley_function_call_leaderboard
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/project/msh/scripts/_gymshim:$MSH/third_party/EnvAsScaffold:$MSH/project/msh:$BFCL"
export RAY_DEDUP_LOGS=0 RAY_DISABLE_IMPORT_WARNING=1 RAY_TMPDIR=/tmp/ray_$UID
cd "$MSH/project/msh"
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.bfcl_probe --mode diag \
  --model "$MSH/model/Qwen3-4B-Thinking-2507" \
  --prompts 16 --g 8 --max-new 4096 --max-model-len 40960 --max-steps 20 \
  --diverse-mode balanced --categories multi_turn_base \
  --out runs/hijack_rl/bfcl_diag_base_128_thinking.json || echo "DIAG FAILED"
date +"diag done %F %T"
