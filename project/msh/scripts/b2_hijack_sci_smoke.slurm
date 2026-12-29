#!/bin/bash
#SBATCH -J hijack-sci-smoke
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_sci_smoke_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/hijack_sci_smoke_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSH_DEBUG_TEXT=1
export JAVA_TOOL_OPTIONS="-Xmx256m -Xms64m"
export JAVA_HOME="$MSH/tools/java"
export PATH="$MSH/tools/java/jre/bin:/usr/bin:/bin:$PATH"
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export PYTHONPATH="$MSH/third_party/EnvAsScaffold:$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.hijack_grpo_sciworld \
  --env_name sciworld_diversev8 --seed 0 --steps 2 --prompts-per-step 2 --g 2 \
  --max-steps 3 --eval-every 2 --eval-n 2 --smoke \
  --out runs/hijack_rl/sci_smoke.json
echo "=== sci smoke done ==="
