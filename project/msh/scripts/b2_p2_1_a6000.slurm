#!/bin/bash
#SBATCH -J msh-p21
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p21a6_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p21a6_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"
BASE="$MSH/model/Qwen3-8B"
TH0="$MSH/project/msh/runs/b2/warmstart_adapter_8b"
echo "=== (1) 8B ell for ladder rows ==="
"$PY" -m scripts.probe_repair_nll --data runs/b2/s3/per_level_repair_only.jsonl \
  --base "$BASE" --adapters "theta0_8b=$TH0" --out runs/b2/s3/p21_ladder_ell8b.json \
  --greedy-match --max-length 8192
echo "=== (2) 8B internalize probe: 33 ladder rows x 16 steps ==="
"$PY" -m scripts.internalize_probe --data runs/b2/s3/per_level_repair_only.jsonl \
  --meta runs/b2/s3/p21_ladder_ell8b.json --base "$BASE" --theta0 "$TH0" \
  --out runs/b2/s3/p21_ladder_steps8b.json --max-steps 16 --eval-every 0,1,2,4,8,16 --max-length 8192
echo "=== (3) 8B internalize probe: 40 A1 x 8 steps ==="
"$PY" -m scripts.internalize_probe --data runs/b2/s3/a1_candidates.jsonl \
  --meta runs/b2/s3/a1_logprobs.json --ids-file runs/b2/s3/p1a40_ids.txt \
  --base "$BASE" --theta0 "$TH0" --out runs/b2/s3/p21_a1_steps8b.json \
  --max-steps 8 --eval-every 0,1,2,4,8 --max-length 8192
echo "=== (4) 8B own-lead rescoring (teacher premium) ==="
"$PY" -m scripts.rescore_own_leadin --data runs/b2/s3/per_level_repair_only.jsonl \
  --base "$BASE" --theta0 "$TH0" --out runs/b2/s3/p21_own_leadin_8b.json --max-lead-tokens 400
echo "=== p21 done ==="
