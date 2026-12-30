#!/bin/bash
#SBATCH -J p2-feedback
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_feedback_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_feedback_%j.err
# Work order 2027-01-01 P2 (only after the leak-ceiling test passes): controlled
# feedback loop, weak vs strong regime, 16 prompts x G8 = 128 episodes each.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
MODEL=/seu_nvme/ogai/models/Qwen2.5-7B-Instruct
for ARM in weak strong; do
  date +"start $ARM %F %T"
  "$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode diag \
    --model "$MODEL" --prompts 16 --g 8 --max-steps 5 --max-new 4096 \
    --stop-tags --feedback "$ARM" \
    --out "runs/hijack_rl/p2_${ARM}.json" || echo "P2 $ARM FAILED"
  date +"done $ARM %F %T"
done
echo "=== p2 complete ==="
