#!/bin/bash
#SBATCH -J s4-final200
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s4_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/s4_%A_%a.err
# Step 4 close-out: Bare MATH-500 at step 200 for both seeds and both arms.
#   task 0 s0/vanilla  1 s0/biTraj  2 s1/vanilla  3 s1/biTraj
# Scores are stored per task, so the four arms can be compared paired.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
SEEDS=(s0 s0 s1 s1); ARMS=(vanilla biTraj vanilla biTraj)
i=$SLURM_ARRAY_TASK_ID; S=${SEEDS[$i]}; A=${ARMS[$i]}
if [ "$S" = s0 ]; then CK="runs/hijack_rl/p2_cont_s0_${A}/${A}"
else CK="runs/hijack_rl/p2_ckpt_s1_${A}/${A}"; fi
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
[ -f "$CK/adapter_config.json" ] || { echo "missing $CK"; exit 2; }
date +"start $S/$A %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_eval --adapter "$CK" \
  --out "runs/hijack_rl/cont200_${S}_${A}.json" || echo "EVAL $S $A FAILED"
date +"done $S/$A %F %T"
