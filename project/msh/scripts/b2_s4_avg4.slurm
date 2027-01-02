#!/bin/bash
#SBATCH -J s4-avg4
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-4
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s4avg4_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s4avg4_%A_%a.err
# Work order 2027-01-15 S-4 (seed correction: best *and* worst seed, not seed 0 only).
#   task 0 base (no adapter)
#   task 1 seed0 vanilla (60 steps)    task 2 seed0 biTraj
#   task 3 seed1 vanilla (60 steps)    task 4 seed1 biTraj
# avg@4, per-problem scores stored so every comparison is paired.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
NAMES=(base s0_vanilla s0_biTraj s1_vanilla s1_biTraj)
CKPTS=("" runs/hijack_rl/p2_ckpt_vanilla/vanilla runs/hijack_rl/p2_ckpt_biTraj/biTraj \
       runs/hijack_rl/p2_ckpt_s1_vanilla/vanilla runs/hijack_rl/p2_ckpt_s1_biTraj/biTraj)
i=$SLURM_ARRAY_TASK_ID; N=${NAMES[$i]}; CK=${CKPTS[$i]}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
ADAPTER_ARGS=()
if [ -n "$CK" ]; then
  [ -f "$CK/adapter_config.json" ] || { echo "missing $CK"; exit 2; }
  ADAPTER_ARGS=(--adapter "$CK")
fi
date +"start $N %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval "${ADAPTER_ARGS[@]}" --samples 4 \
  --out "runs/hijack_rl/avg4_${N}.json" || echo "EVAL $N FAILED"
date +"done $N %F %T"
