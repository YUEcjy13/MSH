#!/bin/bash
#SBATCH -J msh-b2-feedback-sweep
#SBATCH -p 7495-128C-384G
#SBATCH -N 1 -n 1 -c 4
#SBATCH --time=05:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_feedback_sweep_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_feedback_sweep_%j.err
# Teacher-only feedback sweep (CPU, no GPU).  MSH_PROXY="" because compute
# nodes reach the Ark endpoint directly; the login node does not.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY="" PYTHONPATH="$MSH/project/msh"
export APPWORLD_ROOT="$MSH/extension/appworld-dev/root_msh"
export MSH_SPLITS_MANIFEST="$MSH/project/msh/manifests/splits_manifest_b2.json"
cd "$MSH/project/msh"
OUT=${OUT:-runs/b2/s3/feedback_sweep_records.jsonl}
TEXTS=${TEXTS:-runs/b2/s3/feedback_sweep_texts.json}
if [ -e "$OUT" ] && [ "${FORCE:-0}" != "1" ]; then echo "refusing overwrite $OUT"; exit 1; fi
SKIP_ARGS=()
if [ -n "${SKIP_EXISTING:-}" ]; then SKIP_ARGS=(--skip-existing "$SKIP_EXISTING"); fi
"$MSH/extension/appworld-dev/env/bin/python" -m scripts.feedback_sweep \
  --rollouts ${ROLLOUTS:-runs/b2/warmstart_rollout_s100} \
  --split ${SPLIT:-train} --max-steps 40 --max-tokens ${MAX_TOKENS:-1200} \
  ${SKIP_ARGS[@]+"${SKIP_ARGS[@]}"} \
  --out "$OUT" --texts-out "$TEXTS"
echo "=== feedback sweep done: $OUT ($(wc -l < "$OUT") records) ==="
