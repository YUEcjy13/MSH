#!/bin/bash
#SBATCH -J sci-vllm-smoke
#SBATCH -p normal_test
#SBATCH -N 1 -n 1 -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sci_vllm_smoke_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sci_vllm_smoke_%j.err
# Functional smoke only: tiny task counts, fp16 (V100 has no bf16), 1024 budget.
# Purpose is to catch code-path bugs before spending an H100 slot, NOT to
# produce numbers.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=XFORMERS
export JAVA_TOOL_OPTIONS="-Xmx512m -Xms128m"
export JAVA_HOME="$MSH/tools/java"
export PATH="$MSH/tools/java/jre/bin:/usr/bin:/bin:$PATH"
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/EnvAsScaffold:$MSH/project/msh"
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"
MODEL="$MSH/model/Qwen3-4B-Thinking-2507"
date +"start %F %T"
"$PY" -m scripts.sci_vllm_diag --mode cot --model "$MODEL" --dtype float16 \
  --n-tasks 6 --max-new 1024 --out runs/hijack_rl/vllm_cot_smoke.json
date +"cot smoke done %F %T"
"$PY" -m scripts.sci_vllm_diag --mode diag --model "$MODEL" --dtype float16 \
  --prompts 1 --g 2 --eval-n 2 --max-new 1024 \
  --out runs/hijack_rl/vllm_diag_smoke.json
date +"diag smoke done %F %T"
echo "=== smoke complete ==="
