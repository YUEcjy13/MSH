#!/usr/bin/env bash
set -u
ROOT=/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH
BASE="$ROOT/extension/appworld-dev"
cd "$BASE/repo" || exit 1
export APPWORLD_ROOT="$BASE/root"
export PYTHONPATH=.
export PYTHONHASHSEED=0
for app in "$@"; do
  log="$BASE/logs/base_db_small_${app}.log"
  echo "=== START $app $(date -Is) ==="
  "$BASE/env/bin/python" -u "generate/data/${app}.py" --small_scale >"$log" 2>&1 &
  pid=$!
  echo "pid=$pid log=$log"
  # wait up to 30 min, never let a stuck app block the rest
  for i in $(seq 1 360); do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 5
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "TIMEOUT $app; killing $pid"
    kill -TERM "$pid" 2>/dev/null || true
    sleep 2
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null
    echo "FAIL $app timeout"
    tail -40 "$log"
    continue
  fi
  wait "$pid"; rc=$?
  echo "=== END $app rc=$rc $(date -Is) ==="
  if [ "$rc" -ne 0 ]; then
    echo "FAIL $app"
    tail -60 "$log"
  else
    ls -lh "$BASE/root/data/base_dbs/${app}.db" 2>/dev/null || true
  fi
done
echo "ALL DONE $(date -Is)"
