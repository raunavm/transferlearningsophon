#!/bin/bash
# Share our pod slots (cap 40, user) among the sizes jobs listed in scripts/ops/fill_jobs.txt, in that order (longest
# cells first, user 13 Dec 3). Running pods are kept; the slots left are given in that order, each job up to its cells
# left, so a lower job only ever loses pods that have not started (Pending), and a job whose parallelism is below its
# cells left can no longer refill a freed slot ahead of a higher job.
# Pods of jobs not listed (search, older extensions, the pull pod) are counted as fixed.
# 14 Dec 01:1x: the first version counted pods after each raise, before they existed, and put 45 up.
CAP=40
DIR=$(cd "$(dirname "$0")" && pwd)
JOBS=$(grep -v '^#' "$DIR/fill_jobs.txt")
PODS=$(kubectl get pods -n cms-ml --no-headers 2>/dev/null | grep raunav | grep -E "Running|Pending|ContainerCreating")
fixed=$(echo "$PODS" | grep -c . )
for J in $JOBS; do fixed=$((fixed - $(echo "$PODS" | grep -c "^$J-"))); done
# running pods of every listed job are kept; the slots left are shared in order
running=0
for J in $JOBS; do running=$((running + $(echo "$PODS" | grep "^$J-" | grep -c " Running "))); done
budget=$((CAP - fixed - running))
for J in $JOBS; do
  par=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.parallelism}' 2>/dev/null) || continue
  comp=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.completions}')
  ok=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.status.succeeded}'); ok=${ok:-0}
  run=$(echo "$PODS" | grep "^$J-" | grep -c " Running ")
  left=$((comp - ok)); extra=$((left - run)); [ $extra -gt $budget ] && extra=$budget; [ $extra -lt 0 ] && extra=0
  new=$((run + extra))
  if [ "$new" != "$par" ]; then
    kubectl patch job -n cms-ml "$J" --type=merge -p "{\"spec\":{\"parallelism\":$new}}" >/dev/null \
      && echo "$J parallelism $par -> $new (running $run, left $left)"
  fi
  budget=$((budget - extra))
done
