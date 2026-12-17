#!/bin/bash
#SBATCH -J msh-round1v5-sft
#SBATCH -p gpuB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/round1_v5_lr5e5_sft_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/round1_v5_lr5e5_sft_%j.err
set -e
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home"; export TMPDIR="$MSH/tmp"; export HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export APPWORLD_ROOT="$MSH/dataset/appworld"; export APPWORLD_CACHE="$MSH/envs/cache/appworld"; export MSH_PROXY=""
export PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
"$MSH/envs/msh/bin/python" scripts/build_round1_sft.py \
  --repairs runs/full/p1_m2/repairs --repairs runs/full/p1_iter/repairs \
  --repairs runs/full/p1/repairs --repairs runs/full/p1b/repairs \
  --warmstart data/sft/warmstart_train_combined3_plan.jsonl \
  --out data/full/round1_v5_mix.jsonl --repeat 3 --tw 1.0 --repair-only
"$MSH/envs/vllm/bin/python" -m scripts.train_sft \
  --data data/full/round1_v5_mix.jsonl --out runs/full/round1_v5_lr5e5_sft/adapter \
  --model "$MSH/model/Qwen3-4B-Instruct-2507" \
  --init-adapter runs/sft/warmstart_4b_clean_3ep_12k \
  --epochs 1 --max-length 12288 --batch-size 1 --grad-accum 8 --seed 20261219 --lr 5e-5
