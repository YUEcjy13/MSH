#!/bin/bash
#SBATCH -J msh-g1-sft
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/g1_sft_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/g1_sft_%j.err

set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home"
export PIP_CACHE_DIR="$MSH/envs/cache/pip"
export TMPDIR="$MSH/tmp"
export XDG_CACHE_HOME="$MSH/envs/cache/xdg"
export HF_HOME="$MSH/envs/cache/hf"
export TORCH_HOME="$MSH/envs/cache/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export MSH_PROXY=""

LIMIT=${SFT_LIMIT:-0}
MAXSTEPS=${SFT_MAX_STEPS:--1}
MAXLEN=${SFT_MAX_LENGTH:-8192}
GRADACC=${SFT_GRAD_ACCUM:-8}
EPOCHS=${SFT_EPOCHS:-1}
DATA=${SFT_DATA:-data/sft/warmstart_train.jsonl}
BASE_MODEL=${SFT_MODEL:-$MSH/model/Qwen3-4B-Instruct-2507}
OUT=${SFT_OUT:-runs/sft/warmstart_r0}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "host=$(hostname) gpu=$GPU limit=$LIMIT max_steps=$MAXSTEPS maxlen=$MAXLEN grad_accum=$GRADACC out=$OUT"

cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.train_sft \
  --model "$BASE_MODEL" \
  --data "$DATA" \
  --out "$OUT" \
  --epochs "$EPOCHS" \
  --lr 1e-4 \
  --batch-size 1 \
  --grad-accum "$GRADACC" \
  --max-length "$MAXLEN" \
  --limit "$LIMIT" \
  --max-steps "$MAXSTEPS"
