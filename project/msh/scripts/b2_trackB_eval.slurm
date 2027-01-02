#!/bin/bash
#SBATCH -J trackB-eval
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/trackB_eval_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/trackB_eval_%A_%a.err
# Track B evaluation.
#   tasks 0-5: Bare MATH-500 500x1 at steps 20/40/60 for each arm (curve)
#   tasks 6-7: final step-60 checkpoint, avg@4 (decision caliber)
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(biStrat biStratEB); STEPS=(20 40 60)
i=$SLURM_ARRAY_TASK_ID
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
if [ "$i" -lt 6 ]; then
  ARM=${ARMS[$((i % 2))]}; S=${STEPS[$((i / 2))]}
  if [ "$S" = "60" ]; then CK="runs/hijack_rl/trackB_ckpt/${ARM}"
  else CK="runs/hijack_rl/trackB_ckpt/${ARM}/step${S}"; fi
  OUT="runs/hijack_rl/trackB_${ARM}_step${S}.json"; EXTRA=()
else
  ARM=${ARMS[$((i - 6))]}
  CK="runs/hijack_rl/trackB_ckpt/${ARM}"
  OUT="runs/hijack_rl/trackB_${ARM}_avg4.json"; EXTRA=(--samples 4)
fi
[ -f "$CK/adapter_config.json" ] || { echo "skip $CK"; exit 0; }
date +"start $ARM $OUT %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval --adapter "$CK" --out "$OUT" "${EXTRA[@]}" \
  || echo "EVAL $ARM FAILED"
date +"done %F %T"
