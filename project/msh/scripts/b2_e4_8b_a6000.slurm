#!/bin/bash
#SBATCH -J msh-b2-e4-8ba
#SBATCH -p gpu-A6000
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e4_8b_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_e4_8b_%j.err
# E4: the same 17 a* actions, measured on Qwen3-8B.  Step 1 warm-start with
# the 4B recipe; step 2 the same 8-pass action-only run; step 3 the probe.
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
PY="$MSH/envs/vllm/bin/python"
MODEL="$MSH/model/Qwen3-8B"
WS="$MSH/project/msh/runs/b2/warmstart_adapter_8b"
ARM="$MSH/project/msh/runs/b2/arms_action_only/msh_8b"
"$PY" -m scripts.train_sft --model "$MODEL" --data data/sft/b2_warmstart_3seed.jsonl \
  --out "$WS" --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 8 --max-length 12288
"$PY" -m scripts.train_sft --model "$MODEL" --data runs/b2/arms_action_only/msh/mix.jsonl \
  --init-adapter "$WS" --out "$ARM" --epochs 8 --lr 1e-4 --batch-size 1 \
  --grad-accum 8 --max-length 12288
"$PY" -m scripts.probe_repair_nll --data runs/b2/s3/p0fix_star_only.jsonl \
  --base "$MODEL" --adapters "e4_8b=$ARM" --out "${OUT:-runs/b2/s3/e4_8b.json}" \
  --greedy-match --max-length 12288
echo "=== e4 8b done ==="
