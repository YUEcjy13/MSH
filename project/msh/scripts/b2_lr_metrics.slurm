#!/bin/bash
#SBATCH -J msh-b2-lr-metrics
#SBATCH -p gpuB
#SBATCH -N 1 -n 1 -c 12
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH -o /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_lr_metrics_%j.out
#SBATCH -e /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh/runs/b2_lr_metrics_%j.err
set -euo pipefail
MSH=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
export HOME="$MSH/envs/home" TMPDIR="$MSH/tmp" HF_HOME="$MSH/envs/cache/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$MSH/project/msh"
cd "$MSH/project/msh"
IDS="22cc237_3@star,29caf6f_1@star,2a163ab_3@star,302c169_2@star,5e3a9d2_6@star,60d0b5b_2@star,60d0b5b_3@star,692c77d_1@star,771d8fc_3@star,82e2fac_1@star,9a1c4e2_3@star,b0a8eae_1@star,cf6abd2_1@star,f4a7c2d_1@star,f8c2e5b_6@star,h1b6e2f_3@star,s6d9a3f_5@star"
"$MSH/envs/vllm/bin/python" -m scripts.probe_repair_nll   --data runs/b2/s3/p0prime_forward.jsonl --base "$MSH/model/Qwen3-4B-Instruct-2507"   --adapters "theta0=$MSH/project/msh/runs/b2/warmstart_adapter_3seed,lr3e-6=$MSH/project/msh/runs/b2/s3/lr_scan/lr_3e-6,lr1e-5=$MSH/project/msh/runs/b2/s3/lr_scan/lr_1e-5,lr3e-5=$MSH/project/msh/runs/b2/s3/lr_scan/lr_3e-5,lr1e-4=$MSH/project/msh/runs/b2/s3/lr_scan/lr_1e-4"   --task-ids "$IDS" --greedy-match --max-length 4096   --out runs/b2/s3/lr_scan/action_metrics.json
echo "=== lr metrics done ==="
