#!/bin/bash
#SBATCH -J sci-vllm-diag
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sci_vllm_diag_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sci_vllm_diag_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export JAVA_TOOL_OPTIONS="-Xmx512m -Xms128m"
export JAVA_HOME="$MSH/tools/java"
export PATH="$MSH/tools/java/jre/bin:/usr/bin:/bin:$PATH"
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export PYTHONPATH="$MSH/third_party/EnvAsScaffold:$MSH/project/msh"
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"
MODEL="$MSH/model/Qwen3-4B-Thinking-2507"
date +"start %F %T"

# 2a + 2b: CoT length distribution over 40 distinct tasks, one 4096-token sample each
"$PY" -m scripts.sci_vllm_diag --mode cot --model "$MODEL" \
  --n-tasks 40 --max-new 4096 --max-steps 15 \
  --out runs/hijack_rl/vllm_cot40.json
date +"cot done %F %T"

# 2c: the eight diagnostics at the three candidate budgets
for B in 1024 2048 4096; do
  "$PY" -m scripts.sci_vllm_diag --mode diag --model "$MODEL" \
    --prompts 4 --g 8 --eval-n 20 --max-new "$B" --max-steps 15 \
    --out "runs/hijack_rl/vllm_diag_${B}.json"
  date +"diag ${B} done %F %T"
done
echo "=== sci vllm diag complete ==="
