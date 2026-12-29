#!/bin/bash
#SBATCH -J c1-subtasks
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/c1_subtasks_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/c1_subtasks_%j.err
# Work order 2026-12-29h:
#   A  KL smoke on the HF trainer (reduced scale -- the trainer is HF-bound at
#      ~210 tok/s, so the order's 4xG8x15x4096 would take hours for a check that
#      only needs two optimizer steps).
#   B  16 prompts x G8 at 4096 via vLLM (the trainer would need ~10 GPU-h here;
#      vLLM does it in ~1.5), then the optional 2048 comparison.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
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

echo "=== A: KL smoke (2 steps, 1 prompt x G2, 3 turns, 1024) ==="
"$PY" -m scripts.hijack_grpo_sciworld \
  --model "$MODEL" --env_name sciworld_diversev8 \
  --steps 2 --prompts-per-step 1 --g 2 --max-steps 3 \
  --eval-every 99 --eval-n 2 --max-new 1024 --kl-coef 0.01 \
  --out runs/hijack_rl/sci_kl_smoke.json 2>&1 | tail -40
date +"A done %F %T"

echo "=== B: 16 prompts x G8 @4096 (vLLM) ==="
"$PY" -m scripts.sci_vllm_diag --mode diag --model "$MODEL" \
  --prompts 16 --g 8 --eval-n 20 --max-new 4096 --max-steps 15 \
  --out runs/hijack_rl/vllm_diag16_4096.json || { echo "B4096 FAILED"; exit 1; }
test -s runs/hijack_rl/vllm_diag16_4096.json || { echo "B4096 missing output"; exit 1; }
date +"B4096 done %F %T"

echo "=== B-opt: 16 prompts x G8 @2048 (vLLM) ==="
"$PY" -m scripts.sci_vllm_diag --mode diag --model "$MODEL" \
  --prompts 16 --g 8 --eval-n 20 --max-new 2048 --max-steps 15 \
  --out runs/hijack_rl/vllm_diag16_2048.json || { echo "B2048 FAILED"; exit 1; }
date +"B2048 done %F %T"
echo "=== c1 subtasks complete ==="
