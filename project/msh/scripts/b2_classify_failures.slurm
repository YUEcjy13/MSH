#!/bin/bash
#SBATCH -J msh-b2-classify
#SBATCH -p 7495-128C-384G
#SBATCH -N 1 -n 1 -c 2
#SBATCH --time=02:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_classify_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_classify_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MSH_PROXY="" PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/extension/appworld-dev/env/bin/python" -m scripts.classify_failures \
  --records "${RECORDS:-runs/b2/s3/feedback_kl_sweep_records.jsonl}" \
  --out "${OUT:-runs/b2/s3/failure_taxonomy.json}" \
  --max-tokens "${MAX_TOKENS:-300}" ${LIMIT:+--limit $LIMIT}
echo "=== classify done: ${OUT:-runs/b2/s3/failure_taxonomy.json} ==="
