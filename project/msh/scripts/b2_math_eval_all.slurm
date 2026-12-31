#!/bin/bash
#SBATCH -J eval-all
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/eval_all_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/eval_all_%A_%a.err
# MATH-500 for every trained adapter.  The trainer saves to <ckpt>/<arm>, so the
# sub-directory is the plain arm name ("vanilla"), not "strong_vanilla".
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
NAMES=(strong_vanilla strong_biTraj s1_vanilla s1_biTraj s1_scaleMatched \
       s2_vanilla s2_biTraj s2_scaleMatched smoke_vanilla)
CKPTS=(p2_ckpt_strong_vanilla p2_ckpt_strong_biTraj p2_ckpt_s1_vanilla p2_ckpt_s1_biTraj \
       p2_ckpt_s1_scaleMatched p2_ckpt_s2_vanilla p2_ckpt_s2_biTraj p2_ckpt_s2_scaleMatched \
       p2_ckpt_smoke)
SUBS=(vanilla biTraj vanilla biTraj scaleMatched vanilla biTraj scaleMatched vanilla)
i=$SLURM_ARRAY_TASK_ID
NAME=${NAMES[$i]}; CK="runs/hijack_rl/${CKPTS[$i]}/${SUBS[$i]}"
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
[ -f "$CK/adapter_config.json" ] || { echo "skip $NAME (no adapter at $CK)"; exit 0; }
date +"eval $NAME %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval --adapter "$CK" \
  --out "runs/hijack_rl/eval_${NAME}.json" || echo "EVAL $NAME FAILED"
date +"done $NAME %F %T"
