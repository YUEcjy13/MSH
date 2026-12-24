#!/bin/bash
#SBATCH -J msh-b2-synthl
#SBATCH -p gpu-L20
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_synth_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_synth_%j.err
# Synthetic emission grid: score -> train (8 epochs) -> measure.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"; MODEL="$MSH/model/Qwen3-4B-Instruct-2507"
OUT="${OUT:-runs/synth/emission}"
"$PY" -m scripts.synth_emission --model "$MODEL" --out "$OUT" --n-per-cell 20 --stage score
"$PY" -m scripts.synth_emission --model "$MODEL" --out "$OUT" --n-per-cell 20 --stage train
"$PY" -m scripts.train_sft --model "$MODEL" --data "$OUT/train.jsonl" --out "$OUT/adapter" \
  --epochs 8 --lr 1e-4 --batch-size 1 --grad-accum 8 --max-length 4096
"$PY" -m scripts.synth_emission --model "$MODEL" --out "$OUT" --n-per-cell 20 --stage measure \
  --adapter "$OUT/adapter"
echo "=== synth done ==="
