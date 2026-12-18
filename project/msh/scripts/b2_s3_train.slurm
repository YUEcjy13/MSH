#!/bin/bash
#SBATCH -J msh-b2-s3-train
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_s3_train_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_s3_train_%j.err
# Train the S3 main arms from theta0, one adapter per (arm, training seed).
# Env: ARMS_DIR (contains <arm>/mix.jsonl), OUT, ARMS=msh,warm_only, SEEDS=100,101,102
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
THETA0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
: "${ARMS_DIR:?}" "${OUT:?}"
ARMS=${ARMS:-msh,warm_only}
SEEDS=${SEEDS:-100,101,102}
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
mkdir -p "$OUT"
for arm in ${ARMS//,/ }; do
  DATA=$ARMS_DIR/$arm/mix.jsonl
  [ -f "$DATA" ] || { echo "missing $DATA"; exit 1; }
  for seed in ${SEEDS//,/ }; do
    DST=$OUT/${arm}_s${seed}
    if [ -e "$DST" ]; then echo "refusing to overwrite $DST"; exit 1; fi
    echo "=== train $arm seed=$seed -> $DST ==="
    "$MSH/envs/vllm/bin/python" -m scripts.train_sft --model "$MODEL" --data "$DATA" \
      --out "$DST" --init-adapter "$THETA0" --epochs 1 --lr 5e-5 \
      --batch-size 1 --grad-accum 8 --max-length 12288 --seed "$seed"
  done
done
echo "=== S3 training done -> $OUT ==="
