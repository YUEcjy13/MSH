#!/bin/bash
#SBATCH -J hijack-sci-diag2
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_sci_c1diag2_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_sci_c1diag2_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MSH_DEBUG_TEXT=1
export MSH_DEBUG_FILE="$MSH/project/msh/runs/hijack_rl/c1diag2_debug.txt"
export JAVA_TOOL_OPTIONS="-Xmx512m -Xms128m"
export JAVA_HOME="$MSH/tools/java"
export PATH="$MSH/tools/java/jre/bin:/usr/bin:/bin:$PATH"
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export PYTHONPATH="$MSH/third_party/EnvAsScaffold:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_sciworld \
  --model "$MSH/model/Qwen3-4B-Thinking-2507" --env_name sciworld_diversev8 \
  --steps 1 --prompts-per-step 4 --g 8 \
  --max-steps 15 --eval-every 1 --eval-n 20 --max-new 2048 \
  --out runs/hijack_rl/sci_c1diag2.json --smoke
date +"end %F %T"
echo "=== c1diag2 done ==="
