#!/bin/bash
#SBATCH -J msh-p22
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p22_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/p22_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"
BASE="$MSH/model/Mistral-7B-Instruct-v0.3"
TH0="$MSH/project/msh/runs/b2/warmstart_adapter_mistral"
echo "=== (1) Mistral warm-start SFT on the same b2 records ==="
"$PY" -m scripts.train_sft --model "$BASE" --data data/sft/b2_warmstart_3seed_mistral.jsonl \
  --out "$TH0" --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 8 --max-length 12288
echo "=== (2) Mistral ell for ladder rows ==="
"$PY" -m scripts.probe_repair_nll --data runs/b2/s3/per_level_repair_only_mistral.jsonl \
  --base "$BASE" --adapters "theta0=$TH0" --out runs/b2/s3/p22_ladder_ell.json \
  --greedy-match --max-length 8192
echo "=== (3) Mistral internalize probe: chosen 17 rows x 16 steps ==="
"$PY" -m scripts.internalize_probe --data runs/b2/s3/per_level_repair_only_mistral.jsonl \
  --meta runs/b2/s3/p22_ladder_ell.json --ids-file runs/b2/s3/p22_chosen17_ids.txt \
  --base "$BASE" --theta0 "$TH0" --out runs/b2/s3/p22_ladder_steps.json \
  --max-steps 16 --eval-every 0,1,2,4,8,16 --max-length 8192
echo "=== (4) Mistral A1 40 x 8 steps ==="
"$PY" -m scripts.internalize_probe --data runs/b2/s3/a1_candidates_mistral.jsonl \
  --meta runs/b2/s3/a1_logprobs.json --ids-file runs/b2/s3/p1a40_ids.txt \
  --base "$BASE" --theta0 "$TH0" --out runs/b2/s3/p22_a1_steps.json \
  --max-steps 8 --eval-every 0,1,2,4,8 --max-length 8192
echo "=== (5) Mistral own-lead rescoring (teacher premium) ==="
"$PY" -m scripts.rescore_own_leadin --data runs/b2/s3/per_level_repair_only_mistral.jsonl \
  --base "$BASE" --theta0 "$TH0" --out runs/b2/s3/p22_own_leadin.json --max-lead-tokens 400
echo "=== p22 done ==="
