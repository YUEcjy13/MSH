#!/bin/bash
#SBATCH -J s2-smoke
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s2_smoke_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s2_smoke_%A_%a.err
# Work order 2027-01-11 Step 2: prompt-50% 5-step smoke on biFull.
#   Reports TIM / dA_clean_assist / MGM_sign / grad_norm / measured s-per-step,
#   and the point estimate of TIM_ref for the pre-registered scaleMatched gamma.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"; M=/seu_nvai/models/Qwen2.5-7B-Instruct
[ -d "$M" ] || M=/seu_nvme/ogai/models/Qwen2.5-7B-Instruct
"$PY" -m scripts.math_trainer --model "$M" --arm biFull --steps 5 --prompts 16 --g 8 \
  --max-steps 5 --max-new 4096 --lr 1e-6 --seed 0 --feedback weak \
  --rprefix-frac 0.5 --ckpt runs/hijack_rl/s2_smoke_ckpt \
  --out runs/hijack_rl/s2_smoke_bifull.json
date +"smoke done %F %T"
