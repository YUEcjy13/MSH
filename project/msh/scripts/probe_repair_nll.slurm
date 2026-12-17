#!/bin/bash
#SBATCH -J msh-probe-nll
#SBATCH -p gpuB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/probe_nll_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/probe_nll_%j.err
set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home"; export TMPDIR="$MSH/tmp"; export HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$MSH/project/msh"
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll \
  --data data/full/round1_repair_only_mix.jsonl \
  --base "$MSH/model/Qwen3-4B-Instruct-2507" \
  --adapters "base=,v3=runs/full/round1_v3_sft/adapter,v4=runs/full/round1_v4_sft/adapter" \
  --out runs/full/probe_repair_nll.json
