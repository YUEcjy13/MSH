#!/bin/bash
#SBATCH -J p4b-base
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p4b_base_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p4b_base_%A_%a.err
# Work order 2027-01-07 P4-b: step-0 (base model, no adapter) baselines, so we can
# tell whether 60 steps of training moved either benchmark at all.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
if [ "$SLURM_ARRAY_TASK_ID" = "0" ]; then
  DATA="$MSH/dataset/math500/test.jsonl"; N=500; OUT=runs/hijack_rl/base_math500.json
else
  DATA="$MSH/dataset/olympiadbench/OE_TO_maths_en_COMP.parquet"; N=674; OUT=runs/hijack_rl/base_olympiad.json
fi
date +"start %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval --data "$DATA" --n "$N" \
  --max-model-len 24576 --out "$OUT" || echo "P4B FAILED"
date +"done %F %T"
