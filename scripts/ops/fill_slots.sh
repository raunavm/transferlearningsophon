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
# 14 Dec 04:2x: a Pending pod blocks a lower-tier job only if that job's pods request at least as much memory (they would
# take the same nodes): one 48Gi JetClass-II cell waiting 92 min had held every 24Gi JetClass row cell back (23 running).
# 14 Dec 06:1x: only the critical path (3e5) blocks (---); other gating cells come first but block nothing (...): one
# 24Gi JetClass cell waiting 64 min had left 13 of 40 slots idle (GPUs went to other users, not to it).
CAP=40
DIR=$(cd "$(dirname "$0")" && pwd)
# one run at a time (the pod watch and a manual run could both grant the same free slots)
mkdir "$DIR/.fill_lock" 2>/dev/null || { echo "fill_slots: another run holds $DIR/.fill_lock"; exit 0; }
trap 'rmdir "$DIR/.fill_lock"' EXIT
JOBS=$(grep -v '^#' "$DIR/fill_jobs.txt")
PODS=$(kubectl get pods -n cms-ml --no-headers 2>/dev/null | grep raunav | grep -E "Running|Pending|ContainerCreating")
fixed=$(echo "$PODS" | grep -c . )
for J in $JOBS; do fixed=$((fixed - $(echo "$PODS" | grep -c "^$J-"))); done
# running pods of every listed job are kept; the slots left are shared in order
running=0
for J in $JOBS; do running=$((running + $(echo "$PODS" | grep "^$J-" | grep -c -E " (Running|ContainerCreating) "))); done
budget=$((CAP - fixed - running))
minpend=99999
tiermin=99999
DOWN=
UP=
for J in $JOBS; do
  if [ "$J" = --- ]; then [ $tiermin -lt $minpend ] && minpend=$tiermin; continue; fi
  if [ "$J" = === ]; then minpend=99999; tiermin=99999; continue; fi    # === : a separate pool (A100 quota) below
  if [ "$J" = ... ]; then tiermin=99999; continue; fi                  # ... : order only; the tier above blocks nothing
  par=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.parallelism}' 2>/dev/null) || continue
  comp=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.completions}')
  ok=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.status.succeeded}'); ok=${ok:-0}
  run=$(echo "$PODS" | grep "^$J-" | grep -c -E " (Running|ContainerCreating) ")
  pend=$(echo "$PODS" | grep "^$J-" | grep -c " Pending ")
  mem=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.template.spec.containers[0].resources.requests.memory}'); mem=${mem%Gi}
  [ -n "$par" ] && [ -n "$comp" ] && [ -n "$mem" ] || { echo "fill_slots: $J not read (API error), skipped"; continue; }
  left=$((comp - ok)); extra=$((left - run)); [ $extra -gt $budget ] && extra=$budget; [ $extra -lt 0 ] && extra=0; [ $mem -ge $minpend ] && extra=0
  new=$((run + extra))
  # decreases are applied before increases (below), so a raise never creates pods before a lower job's are removed
  [ "$new" -lt "$par" ] && DOWN="$DOWN $J:$par:$new:$run:$left"
  [ "$new" -gt "$par" ] && UP="$UP $J:$par:$new:$run:$left"
  budget=$((budget - extra))
  [ $pend -gt 0 ] && [ $mem -lt $tiermin ] && tiermin=$mem
done
# 14 Dec 04:3x: patches in list order raised a higher job before lowering the jobs below it: 43 pods for seconds.
for P in $DOWN $UP; do
  IFS=: read -r J par new run left <<< "$P"
  kubectl patch job -n cms-ml "$J" --type=merge -p "{\"spec\":{\"parallelism\":$new}}" >/dev/null \
    && echo "$J parallelism $par -> $new (running $run, left $left)"
done
