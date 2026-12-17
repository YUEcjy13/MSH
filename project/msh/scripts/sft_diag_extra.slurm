#!/bin/bash
#SBATCH -J msh-sft-diag-extra
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sft_diag_train_extra_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sft_diag_train_extra_%j.err
set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home"; export TMPDIR="$MSH/tmp"; export HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.train_sft \
  --data data/full/round1_train_extra.jsonl --out runs/full/diag_sft_train_extra \
  --model "$MSH/model/Qwen3-4B-Instruct-2507" \
  --init-adapter runs/sft/warmstart_4b_clean_3ep_12k \
  --limit 4 --max-steps 1 --max-length 12288 --batch-size 1 --grad-accum 1 --epochs 1
