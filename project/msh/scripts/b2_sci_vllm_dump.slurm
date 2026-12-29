#!/bin/bash
#SBATCH -J sci-vllm-dump
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sci_vllm_dump_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sci_vllm_dump_%j.err
# Work order 2026-12-29f: on FAIL, attach 3 full prompts + 3 full raw outputs.
# Three tasks, one 4096-token sample each -- a few minutes of H100.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export JAVA_TOOL_OPTIONS="-Xmx512m -Xms128m"
export JAVA_HOME="$MSH/tools/java"
export PATH="$MSH/tools/java/jre/bin:/usr/bin:/bin:$PATH"
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/EnvAsScaffold:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.sci_vllm_diag --mode cot \
  --model "$MSH/model/Qwen3-4B-Thinking-2507" \
  --n-tasks 3 --max-new 4096 --dump-n 3 \
  --out runs/hijack_rl/vllm_dump3.json
date +"dump done %F %T"
echo "=== dump complete ==="
