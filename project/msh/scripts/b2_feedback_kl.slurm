#!/bin/bash
#SBATCH -J msh-b2-feedback-kl
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_feedback_kl_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_feedback_kl_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
OUT=${OUT:-$MSH/project/msh/runs/b2/s3/feedback_kl_s100}
DATA=${DATA:-runs/b2/s3/feedback_kl_records.jsonl}
INIT=${INIT:-$MSH/project/msh/runs/b2/warmstart_adapter_3seed}
[ -e "$OUT" ] && { echo "refusing overwrite $OUT"; exit 1; }
"$MSH/envs/vllm/bin/python" -m scripts.train_feedback_kl \
  --data "$DATA" \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --init-adapter "$INIT" \
  --out "$OUT" --epochs 15 --lr 3e-6 --max-length 12288
# Provenance: the adapter config does not record where training started, so
# two arms with the same LoRA shape are indistinguishable after the fact.
printf '{"data": "%s", "init_adapter": "%s", "epochs": 15, "lr": 3e-6, "max_length": 12288}\n' \
  "$DATA" "$INIT" > "$OUT/msh_run.json"
echo "=== feedback KL done ==="
