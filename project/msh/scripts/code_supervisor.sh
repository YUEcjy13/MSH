#!/bin/bash
cd /seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/project/msh
while true; do
  N=$(wc -l < runs/hijack_rl/precheck_code_n80g4.jsonl 2>/dev/null || echo 0)
  [ "$N" -ge 1280 ] && { echo "ALL_DONE $N" >> runs/hijack_rl/code_resume.log; break; }
  A=$(scontrol show job 2112071 2>/dev/null | grep -o "JobState=[A-Z]*" | head -1)
  if [ "$A" != "JobState=RUNNING" ] && [ "$A" != "JobState=PENDING" ]; then
    Q=$(squeue -u yaoli -p normal_test -h -o "%i" 2>/dev/null | grep -c '^[0-9]')
    if [ "$Q" -eq 0 ]; then
      sleep 120
      Q=$(squeue -u yaoli -p normal_test -h -o "%i" 2>/dev/null | grep -c '^[0-9]')
      [ "$Q" -eq 0 ] && sbatch scripts/b2_hijack_step0_codeV.slurm >> runs/hijack_rl/code_resume.log 2>&1
    fi
  fi
  sleep 60
done
