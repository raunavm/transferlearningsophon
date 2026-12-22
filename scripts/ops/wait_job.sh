#!/bin/bash
# scripts/ops/wait_job.sh <job>...: returns when every named job has completed or failed; prints the end of each log
for j in "$@"; do
  for i in $(seq 1 180); do
    s=$(kubectl --request-timeout=30s get job -n cms-ml "$j" -o jsonpath='{.status.conditions[*].type}' 2>/dev/null)
    case "$s" in *Complete*|*Failed*) break;; esac
    sleep 20
  done
  echo "== $j $s"; kubectl --request-timeout=30s logs -n cms-ml "job/$j" --tail=12 | cut -c1-250
done
