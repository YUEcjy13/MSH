#!/bin/bash
#SBATCH -J bfcl-timing
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/bfcl_timing_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/bfcl_timing_%j.err
# Work order 2026-12-30c subtask B': one prompt x G8 on the base split, 4096
# budget, balanced hint assignment.  Purpose is the per-episode wall clock that
# decides 256 vs 128 episodes for the full diagnostic.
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
"$MSH/envs/vllm/bin/python" -m scripts.bfcl_probe --mode probe \
  --model "$MSH/model/Qwen3-4B-Thinking-2507" \
  --prompts 1 --g 8 --max-new 4096 --max-model-len 40960 --max-steps 20 \
  --diverse-mode balanced --categories multi_turn_base --dump-n 2 \
  --out runs/hijack_rl/bfcl_timing_base.json || echo "TIMING FAILED"
date +"timing done %F %T"
