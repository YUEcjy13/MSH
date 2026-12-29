#!/bin/bash
#SBATCH -J bfcl-probe
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/bfcl_probe_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/bfcl_probe_%j.err
# Work order 2026-12-30 subtask A: BFCL alignment check.
# One prompt x G8 (8 episodes -- the order asks for 4; the extra 4 are what show
# whether the hint draw is constant inside a group, which decides whether
# Bi-RGA's stratified baseline has any object on BFCL at all).
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BFCL=$MSH/third_party/EnvAsScaffold/agent_system/environments/env_package/bfcl/berkeley_function_call_leaderboard
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/project/msh/scripts/_gymshim:$MSH/third_party/EnvAsScaffold:$MSH/project/msh:$BFCL"
export RAY_DEDUP_LOGS=0 RAY_DISABLE_IMPORT_WARNING=1
export RAY_TMPDIR=/tmp/ray_$UID   # $MSH/tmp is too deep for AF_UNIX (max 107 bytes)
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"
MODEL="$MSH/model/Qwen3-4B-Thinking-2507"
date +"start %F %T"

echo "=== A1: 1 prompt x G8 @2048, dump 4 trajectories ==="
"$PY" -m scripts.bfcl_probe --mode probe --model "$MODEL" \
  --prompts 1 --g 8 --max-new 2048 --max-model-len 40960 --max-steps 20 --dump-n 4 \
  --out runs/hijack_rl/bfcl_probe_2048.json || echo "A1 FAILED"
date +"A1 done %F %T"

echo "=== A2: 1 prompt x G8 @4096 ==="
"$PY" -m scripts.bfcl_probe --mode probe --model "$MODEL" \
  --prompts 1 --g 8 --max-new 4096 --max-model-len 40960 --max-steps 20 --dump-n 4 \
  --out runs/hijack_rl/bfcl_probe_4096.json || echo "A2 FAILED"
date +"A2 done %F %T"
echo "=== probe complete ==="
