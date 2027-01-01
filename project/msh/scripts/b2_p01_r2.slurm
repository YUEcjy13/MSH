#!/bin/bash
#SBATCH -J p01-r2
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p01_r2_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p01_r2_%A_%a.err
# Work order 2027-01-09.
#   task 0  P0-1: one group (1 prompt x G8) with R-Prefix, dump 5 trajectories verbatim
#   task 1-2 R-2: 50% blueprint, prompt-injection vs first-tool injection (128 ep each)
#   task 3-4 R-2: 30% and 70% at the better-studied prompt position (128 ep each)
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"; M=/seu_nvme/ogai/models/Qwen2.5-7B-Instruct
case $SLURM_ARRAY_TASK_ID in
 0) "$PY" -m scripts.math_probe --mode diag --model "$M" --prompts 1 --g 8 \
      --max-steps 5 --max-new 4096 --stop-tags --rprefix-frac 0.5 --dump-traj 6 \
      --out runs/hijack_rl/p01_rprefix_dump.json ;;
 1) "$PY" -m scripts.math_probe --mode diag --model "$M" --prompts 16 --g 8 \
      --max-steps 5 --max-new 4096 --stop-tags --rprefix-frac 0.5 \
      --rprefix-position prompt --out runs/hijack_rl/r2_prompt_50.json ;;
 2) "$PY" -m scripts.math_probe --mode diag --model "$M" --prompts 16 --g 8 \
      --max-steps 5 --max-new 4096 --stop-tags --rprefix-frac 0.5 \
      --rprefix-position first_tool --out runs/hijack_rl/r2_tool_50.json ;;
 3) "$PY" -m scripts.math_probe --mode diag --model "$M" --prompts 16 --g 8 \
      --max-steps 5 --max-new 4096 --stop-tags --rprefix-frac 0.3 \
      --rprefix-position prompt --out runs/hijack_rl/r2_prompt_30.json ;;
 4) "$PY" -m scripts.math_probe --mode diag --model "$M" --prompts 16 --g 8 \
      --max-steps 5 --max-new 4096 --stop-tags --rprefix-frac 0.7 \
      --rprefix-position prompt --out runs/hijack_rl/r2_prompt_70.json ;;
esac || echo "TASK $SLURM_ARRAY_TASK_ID FAILED"
date +"task $SLURM_ARRAY_TASK_ID done %F %T"
