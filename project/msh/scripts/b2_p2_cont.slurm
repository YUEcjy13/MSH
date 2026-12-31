#!/bin/bash
#SBATCH -J p2-cont
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00
#SBATCH --array=0-3
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_cont_%A_%a.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p2_cont_%A_%a.err
# Work order 2027-01-05 P2: continue step 60 -> 200 for two seeds and two arms.
# Seed 0 is the arm's best seed (+4.4pp), seed 1 its worst (-1.4pp); a fork that
# only appears in seed 0 is the seed, not the method.
set -uo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
ARMS=(vanilla biTraj vanilla biTraj)
SEEDS=(0 0 1 1)
i=$SLURM_ARRAY_TASK_ID; ARM=${ARMS[$i]}; SEED=${SEEDS[$i]}
case $SEED in
  0) SRC="runs/hijack_rl/p2_ckpt_${ARM}/${ARM}" ;;
  *) SRC="runs/hijack_rl/p2_ckpt_s${SEED}_${ARM}/${ARM}" ;;
esac
DST="runs/hijack_rl/p2_cont_s${SEED}_${ARM}"
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$MSH/third_party/TACA:$MSH/third_party/TACA/agent_system:$MSH/project/msh"
cd "$MSH/project/msh"
[ -f "$SRC/adapter_config.json" ] || { echo "skip $ARM s$SEED (no step-60 adapter at $SRC)"; exit 0; }
date +"start $ARM s$SEED %F %T"
"$MSH/envs/vllm/bin/python" -m scripts.math_trainer \
  --arm "$ARM" --steps 200 --start-step 61 --snapshot-every 20 \
  --resume-from "$SRC" --prompts 16 --g 8 --max-steps 5 --max-new 4096 \
  --lr 1e-6 --seed "$SEED" --ckpt "$DST" \
  --out "runs/hijack_rl/p2_cont_s${SEED}_${ARM}.json" || echo "CONT $ARM s$SEED FAILED"
date +"done $ARM s$SEED %F %T"
