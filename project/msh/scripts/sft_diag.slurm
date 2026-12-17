#!/bin/bash
#SBATCH -J msh-sft-diag
#SBATCH -p gpu-A6000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sft_diag_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/sft_diag_%j.err
set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home"; export TMPDIR="$MSH/tmp"; export HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
BASE="$MSH/model/Qwen3-4B-Instruct-2507"
AD="$MSH/project/msh/runs/sft/warmstart_4b_clean_3ep_12k"
echo "=== control: warm-start data, init canonical, 1 step ==="
"$MSH/envs/vllm/bin/python" -m scripts.train_sft --data data/sft/warmstart_train_combined3_plan.jsonl \
  --out runs/full/diag_sft_warm --model "$BASE" --init-adapter "$AD" --limit 4 --max-steps 1 \
  --max-length 12288 --batch-size 1 --grad-accum 1 --epochs 1
echo "=== treatment: round1 mix, init canonical, 1 step ==="
"$MSH/envs/vllm/bin/python" -m scripts.train_sft --data data/full/round1_mix.jsonl \
  --out runs/full/diag_sft_round1 --model "$BASE" --init-adapter "$AD" --limit 4 --max-steps 1 \
  --max-length 12288 --batch-size 1 --grad-accum 1 --epochs 1
echo "=== control: fresh LoRA, warm-start data, 1 step ==="
"$MSH/envs/vllm/bin/python" -m scripts.train_sft --data data/sft/warmstart_train_combined3_plan.jsonl \
  --out runs/full/diag_sft_fresh --model "$BASE" --limit 4 --max-steps 1 \
  --max-length 12288 --batch-size 1 --grad-accum 1 --epochs 1
