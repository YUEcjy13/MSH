#!/bin/bash
#SBATCH -J msh-round1v4-sft
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/round1_v4_sft_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/round1_v4_sft_%j.err
set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home"; export TMPDIR="$MSH/tmp"; export HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.train_sft \
  --data data/full/round1_repair_suffix_mix.jsonl \
  --out runs/full/round1_v4_sft/adapter \
  --model "$MSH/model/Qwen3-4B-Instruct-2507" \
  --init-adapter runs/sft/warmstart_4b_clean_3ep_12k \
  --epochs 1 --max-length 12288 --batch-size 1 --grad-accum 8 --seed 20261218
