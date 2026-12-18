#!/bin/bash
#SBATCH -J msh-b2-warm-sft
#SBATCH -p gpu-L20
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_warm_sft_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_warm_sft_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
DATA=$MSH/project/msh/data/sft/b2_warmstart_3seed.jsonl
OUT=$MSH/project/msh/runs/b2/warmstart_adapter_3seed
rm -rf "$OUT"
cd "$MSH/project/msh"
$MSH/envs/vllm/bin/python -m scripts.train_sft --model "$MODEL" --data "$DATA" --out "$OUT" \
  --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 8 --max-length 12288
echo "done $OUT"
