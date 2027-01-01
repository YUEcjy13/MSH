#!/bin/bash
#SBATCH -J p3-e1
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p3_e1_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p3_e1_%A_%a.err
# Work order 2027-01-05 P3: E1 (principle-name injection).
#   task 0  leak-ceiling test, n=60, sandbox off, length-matched control
#   task 1  128-episode diagnostic in the E1 regime
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
if [ "$SLURM_ARRAY_TASK_ID" = "0" ]; then
  date +"leak-e1 start %F %T"
  "$MSH/envs/vllm/bin/python" -m scripts.leak_ceiling \
    --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct --feedback e1 \
    --n 60 --max-new 2048 --max-collect 150 \
    --out runs/hijack_rl/leak_ceiling_e1.json || echo "LEAK E1 FAILED"
  date +"leak-e1 done %F %T"
else
  date +"diag-e1 start %F %T"
  "$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode diag \
    --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct --feedback e1 \
    --prompts 16 --g 8 --max-steps 5 --max-new 4096 --stop-tags \
    --out runs/hijack_rl/p2_e1.json || echo "DIAG E1 FAILED"
  date +"diag-e1 done %F %T"
fi
