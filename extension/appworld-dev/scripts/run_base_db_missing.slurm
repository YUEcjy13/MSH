#!/bin/bash
#SBATCH --job-name=msh-b0-db
#SBATCH --partition=9462-64C-1024G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:29:00
#SBATCH --output=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/extension/appworld-dev/logs/slurm_b0_db_%j.out
#SBATCH --error=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/extension/appworld-dev/logs/slurm_b0_db_%j.err

set -u
ROOT=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE="$ROOT/extension/appworld-dev"
cd "$BASE/repo" || exit 1
export APPWORLD_ROOT="$BASE/root"
export PYTHONPATH=.
export PYTHONHASHSEED=0
export PATH="$BASE/env/bin:$PATH"
export MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

echo "HOST=$(hostname) START=$(date -Is) JOB=$SLURM_JOB_ID"
for app in venmo splitwise todoist amazon; do
  log="$BASE/logs/base_db_slurm_${app}_${SLURM_JOB_ID}.log"
  echo "=== START $app $(date -Is) ==="
  "$BASE/env/bin/python" -u "generate/data/${app}.py" --small_scale >"$log" 2>&1
  rc=$?
  echo "=== END $app rc=$rc $(date -Is) ==="
  if [ "$rc" -eq 0 ]; then
    ls -lh "$BASE/root/data/base_dbs/${app}.db"
  else
    echo "FAIL $app"
    tail -40 "$log"
  fi
done
echo "DONE=$(date -Is)"
