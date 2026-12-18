#!/bin/bash
#SBATCH -J msh-b2-warm3
#SBATCH -p gpu-L20
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_warm3_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_warm3_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY=""
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_STUDENT=vllm MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=qwen3-4b-base MSH_PROMPT_BUDGET=32768 MSH_VLLM_MAX_TOKENS=512
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
TRAIN_IDS=$(cat "$MSH/project/msh/manifests/b2_full_train.txt")
VLLM=$MSH/envs/vllm/bin/vllm
PY=$BASE/env/bin/python
TRAIN_PY=$MSH/envs/vllm/bin/python
LOG=$MSH/project/msh/runs/b2_warm3_vllm_${SLURM_JOB_ID}.log
PID=""
cleanup(){ [ -n "$PID" ] && kill -9 "$PID" 2>/dev/null || true; }
trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name qwen3-4b-base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }; sleep 5; done
curl -sf http://127.0.0.1:8000/health >/dev/null
cd "$MSH/project/msh"
OUT_DATA=$MSH/project/msh/data/sft/b2_warmstart_3seed.jsonl
rm -f "$OUT_DATA"
for S in 100 101 102 103 104; do
  OUT_ROLL=$MSH/project/msh/runs/b2/warmstart_rollout_s$S
  echo "=== seed $S rollout ==="
  $PY -m scripts.rollout --split train --task-ids "$TRAIN_IDS" --workers 3 --max-steps 40 \
    --student vllm --vllm-model-name qwen3-4b-base --seed "$S" --out "$OUT_ROLL"
  $PY -m scripts.evaluate --split train --src "$OUT_ROLL" --out "$OUT_ROLL/summary.json"
  PART=$MSH/project/msh/data/sft/b2_warmstart_s$S.jsonl
  $PY -m scripts.export_sft --src "$OUT_ROLL" --split train --out "$PART"
  cat "$PART" >> "$OUT_DATA"
done
kill -9 "$PID" 2>/dev/null || true
pkill -9 -P "$PID" 2>/dev/null || true
fuser -k 8000/tcp 2>/dev/null || true
wait "$PID" 2>/dev/null || true; PID=""
sleep 5
echo "=== combined records: $(wc -l < "$OUT_DATA") ==="
SFT_OUT=$MSH/project/msh/runs/b2/warmstart_adapter_3seed
rm -rf "$SFT_OUT"
$TRAIN_PY -m scripts.train_sft --model "$MODEL" --data "$OUT_DATA" --out "$SFT_OUT" \
  --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 8 --max-length 12288
echo "=== warmstart 3seed done: $SFT_OUT ==="
