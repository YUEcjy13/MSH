#!/bin/bash
#SBATCH -J msh-b2-warm
#SBATCH -p gpuB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_warmstart_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_warmstart_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE=$MSH/extension/appworld-dev
export HOME="$MSH/envs/home"
export TMPDIR="$MSH/tmp"
export HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export APPWORLD_ROOT="$BASE/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
export MSH_PROXY=""
export MSH_STUDENT=vllm
export MSH_VLLM_BASE_URL=http://127.0.0.1:8000/v1
export MSH_VLLM_MODEL_NAME=qwen3-4b-base
export MSH_PROMPT_BUDGET=32768
export MSH_VLLM_MAX_TOKENS=${MSH_VLLM_MAX_TOKENS:-512}
MODEL=$MSH/model/Qwen3-4B-Instruct-2507
TRAIN_IDS=$(cat "$MSH/project/msh/manifests/b2_full_train.txt")
VLLM=$MSH/envs/vllm/bin/vllm
PY=$BASE/env/bin/python
TRAIN_PY=$MSH/envs/vllm/bin/python
OUT_ROLL=$MSH/project/msh/runs/b2/warmstart_rollout
SFT_DATA=$MSH/project/msh/data/sft/b2_warmstart.jsonl
SFT_OUT=$MSH/project/msh/runs/b2/warmstart_adapter
LOG=$MSH/project/msh/runs/b2_warmstart_vllm_${SLURM_JOB_ID}.log
PID=""
cleanup(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT
"$VLLM" serve "$MODEL" --served-model-name qwen3-4b-base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  kill -0 "$PID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:8000/health >/dev/null
cd "$MSH/project/msh"
echo "=== B2 warmstart rollout: $(echo "$TRAIN_IDS" | tr ',' '\n' | wc -l) train tasks ==="
# rollouts are resumable; do not delete a previous partial run
$PY -m scripts.rollout --split train --task-ids "$TRAIN_IDS" --workers 4 \
  --max-steps 40 --student vllm --vllm-model-name qwen3-4b-base --out "$OUT_ROLL"
$PY -m scripts.evaluate --split train --src "$OUT_ROLL" --out "$OUT_ROLL/summary.json"
mkdir -p "$(dirname "$SFT_DATA")"
$PY -m scripts.export_sft --src "$OUT_ROLL" --split train --out "$SFT_DATA"
echo "=== B2 warmstart: stop vLLM before SFT ==="
kill "$PID" 2>/dev/null || true
for _ in $(seq 1 10); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
kill -9 "$PID" 2>/dev/null || true
PID=""
sleep 5
echo "=== B2 warmstart SFT ==="
rm -rf "$SFT_OUT"
$TRAIN_PY -m scripts.train_sft --model "$MODEL" --data "$SFT_DATA" --out "$SFT_OUT" \
  --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 8 --max-length 12288
echo "=== B2 warmstart done: $SFT_OUT ==="
