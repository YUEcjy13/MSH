#!/bin/bash
#SBATCH -J leak-ceiling
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/leak_ceiling_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/leak_ceiling_%j.err
# Work order 2027-01-01 P0-3: leak-ceiling test with n=60 (not 20) and a
# length-matched neutral control.  Sandbox is off, so any gain can only come
# from the diagnostic text.  Thresholds: <5pp pass, 5-20pp leaking, >20pp severe.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.leak_ceiling \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct \
  --n 60 --max-new 2048 --max-collect 150 \
  --out runs/hijack_rl/leak_ceiling.json || echo "LEAK TEST FAILED"
date +"leak done %F %T"
