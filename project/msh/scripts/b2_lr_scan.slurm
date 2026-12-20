#!/bin/bash
#SBATCH -J msh-b2-lr-scan
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_lr_scan_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_lr_scan_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
: "${LR:?set LR}"
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=$MSH/project/msh/runs/b2/arms_action_only/msh/mix.jsonl
OUT=$MSH/project/msh/runs/b2/s3/lr_scan/lr_${LR}
cd "$MSH/project/msh"
[ -e "$OUT" ] && { echo "refusing overwrite $OUT"; exit 1; }
"$MSH/envs/vllm/bin/python" -m scripts.train_sft --model "$MSH/model/Qwen3-4B-Instruct-2507" \
  --data "$DATA" --out "$OUT" --init-adapter "$MSH/project/msh/runs/b2/warmstart_adapter_3seed" \
  --epochs 8 --lr "$LR" --batch-size 1 --grad-accum 8 --max-length 12288 --seed 100
echo "=== lr $LR done ==="
