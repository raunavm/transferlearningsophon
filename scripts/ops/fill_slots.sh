#!/bin/bash
# Share our pod slots (cap 40, user) among the sizes jobs listed in scripts/ops/fill_jobs.txt, in that order (longest
# cells first, user 13 Dec 3). Running pods are kept; the slots left are given in that order, each job up to its cells
# left, so a lower job only ever loses pods that have not started (Pending), and a job whose parallelism is below its
# cells left can no longer refill a freed slot ahead of a higher job.
# Pods of jobs not listed (search, older extensions, the pull pod) are counted as fixed.
# 14 Dec 01:1x: the first version counted pods after each raise, before they existed, and put 45 up.
# 14 Dec 02:3x: strict priority between tiers (lines --- in fill_jobs.txt). Once a job of a tier has pods waiting for a
# node (Pending), every job of the tiers below gets no extra pods (and loses its own Pending ones): the scheduler tends to place freshly created pods ahead of pods in back-off, so the
# 3e5 extensions waited 77 min while new row pods took the freed GPUs. Pods already on a node (ContainerCreating) count
# as running, so lowering parallelism never removes one. A100 jobs (own quota) go last in fill_jobs.txt.
CAP=40
DIR=$(cd "$(dirname "$0")" && pwd)
JOBS=$(grep -v '^#' "$DIR/fill_jobs.txt")
PODS=$(kubectl get pods -n cms-ml --no-headers 2>/dev/null | grep raunav | grep -E "Running|Pending|ContainerCreating")
fixed=$(echo "$PODS" | grep -c . )
for J in $JOBS; do fixed=$((fixed - $(echo "$PODS" | grep -c "^$J-"))); done
# running pods of every listed job are kept; the slots left are shared in order
running=0
for J in $JOBS; do running=$((running + $(echo "$PODS" | grep "^$J-" | grep -c -E " (Running|ContainerCreating) "))); done
budget=$((CAP - fixed - running))
starved=0
tierpend=0
for J in $JOBS; do
  if [ "$J" = --- ]; then [ $tierpend -gt 0 ] && starved=1; continue; fi
  par=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.parallelism}' 2>/dev/null) || continue
  comp=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.completions}')
  ok=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.status.succeeded}'); ok=${ok:-0}
  run=$(echo "$PODS" | grep "^$J-" | grep -c -E " (Running|ContainerCreating) ")
  pend=$(echo "$PODS" | grep "^$J-" | grep -c " Pending ")
  left=$((comp - ok)); extra=$((left - run)); [ $extra -gt $budget ] && extra=$budget; [ $extra -lt 0 ] && extra=0; [ $starved = 1 ] && extra=0
  new=$((run + extra))
  if [ "$new" != "$par" ]; then
    kubectl patch job -n cms-ml "$J" --type=merge -p "{\"spec\":{\"parallelism\":$new}}" >/dev/null \
      && echo "$J parallelism $par -> $new (running $run, left $left)"
  fi
  budget=$((budget - extra))
  tierpend=$((tierpend + pend))
done
