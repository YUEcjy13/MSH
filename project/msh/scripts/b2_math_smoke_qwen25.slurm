#!/bin/bash
#SBATCH -J math-smoke-q25
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/math_smoke_q25_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/math_smoke_q25_%j.err
# Work order 2026-12-31c: Qwen3-4B-Thinking refused the tag protocol (0.25 tool
# calls, 0.67-0.83 parse failures), so try TACA's model family.  The exact
# 1.5B-Instruct checkpoint is Xet-hosted and unreachable here; the shared disk
# has Qwen2.5-7B-Instruct, same family and same chat format.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode smoke \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct \
  --prompts 4 --g 1 --max-steps 8 --max-new 4096 --max-model-len 16384 --dump-n 4 \
  --out runs/hijack_rl/math_smoke_qwen25_7b.json || echo "SMOKE FAILED"
date +"smoke done %F %T"
