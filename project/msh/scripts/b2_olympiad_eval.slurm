#!/bin/bash
#SBATCH -J ob-eval
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-8
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/ob_eval_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/ob_eval_%A_%a.err
# Work order 2027-01-05 P1: score the nine step-60 checkpoints on OlympiadBench
# (674 text-only open-ended maths questions), no retraining.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(vanilla biTraj scaleMatched vanilla biTraj scaleMatched vanilla biTraj scaleMatched)
SEEDS=(0 0 0 1 1 1 2 2 2)
i=$SLURM_ARRAY_TASK_ID; ARM=${ARMS[$i]}; SEED=${SEEDS[$i]}
case $SEED in 0) CK="runs/hijack_rl/p2_ckpt_${ARM}" ;; *) CK="runs/hijack_rl/p2_ckpt_s${SEED}_${ARM}" ;; esac
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
[ -f "$CK/$ARM/adapter_config.json" ] || { echo "skip $ARM s$SEED"; exit 0; }
date +"start $ARM s$SEED %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval \
  --adapter "$CK/$ARM" --data "$MSH/dataset/olympiadbench/OE_TO_maths_en_COMP.parquet" --n 674 --max-model-len 24576 \
  --out "runs/hijack_rl/ob_s${SEED}_${ARM}.json" || echo "OB $ARM s$SEED FAILED"
date +"done $ARM s$SEED %F %T"
