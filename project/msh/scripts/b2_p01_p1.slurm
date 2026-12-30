#!/bin/bash
#SBATCH -J p01-p1
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p01_p1_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p01_p1_%j.err
# Work order 2026-12-31f: P0-1 (MBPP+ per-turn roles, 0 training) followed by the
# P1 stop-sequence smoke.  P1 runs one episode first to confirm whether vLLM keeps
# the stop token, then 8 episodes only if that check looks sane.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"

echo "=== P0-1: MBPP+ rollout roles ==="
"$MSH/envs/vllm/bin/python" -m scripts.mbpp_probe --prompts 8 --g 8 \
  --out runs/hijack_rl/mbpp_probe.json || echo "P01 FAILED"
date +"p01 done %F %T"

echo "=== P1a: one episode, stop tokens ==="
"$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode smoke \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct \
  --prompts 1 --g 1 --max-steps 5 --max-new 4096 --stop-tags --dump-n 1 \
  --out runs/hijack_rl/math_stop_1.json || echo "P1a FAILED"
date +"p1a done %F %T"

echo "=== P1b: eight episodes ==="
"$MSH/envs/vllm/bin/python" -m scripts.math_probe --mode smoke \
  --model /seu_nvme/ogai/models/Qwen2.5-7B-Instruct \
  --prompts 8 --g 1 --max-steps 5 --max-new 4096 --stop-tags --dump-n 4 \
  --out runs/hijack_rl/math_stop_8.json || echo "P1b FAILED"
date +"p1b done %F %T"
echo "=== p01+p1 complete ==="
