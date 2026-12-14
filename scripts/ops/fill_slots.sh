#!/bin/bash
# Give free pod slots to our sizes jobs, in the order listed in scripts/ops/fill_jobs.txt (longest cells first),
# never above the pod cap (40, user). Raises a job's parallelism only; never lowers it.
# The free count is taken once and spent as slots are handed out: pods from an earlier raise may not exist yet when
# counted (14 Dec 01:1x: counting after every raise put 45 pods up).
# Usage: scripts/ops/fill_slots.sh            (jobs from fill_jobs.txt)
CAP=40
DIR=$(cd "$(dirname "$0")" && pwd)
act=$(kubectl get pods -n cms-ml --no-headers 2>/dev/null | grep raunav | grep -cE "Running|Pending|ContainerCreating")
# pods the controller still owes: parallelism raised above the active pods of each listed job
owed=0
for J in $(grep -v '^#' "$DIR/fill_jobs.txt"); do
  par=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.parallelism}' 2>/dev/null) || continue
  comp=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.completions}')
  ok=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.status.succeeded}'); ok=${ok:-0}
  a=$(kubectl get pods -n cms-ml --no-headers 2>/dev/null | grep "^$J-" | grep -cE "Running|Pending|ContainerCreating")
  want=$((comp - ok)); [ "${par:-0}" -lt $want ] && want=$par
  [ $want -gt $a ] && owed=$((owed + want - a))
done
free=$((CAP - act - owed))
for J in $(grep -v '^#' "$DIR/fill_jobs.txt"); do
  [ $free -le 0 ] && break
  par=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.parallelism}' 2>/dev/null) || continue
  comp=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.spec.completions}')
  ok=$(kubectl get job -n cms-ml "$J" -o jsonpath='{.status.succeeded}'); ok=${ok:-0}
  left=$((comp - ok)); new=$((par + free)); [ $new -gt $left ] && new=$left
  if [ $new -gt $par ]; then
    kubectl patch job -n cms-ml "$J" --type=merge -p "{\"spec\":{\"parallelism\":$new}}" >/dev/null \
      && echo "$J parallelism $par -> $new (active $act, owed $owed)" && free=$((free - (new - par)))
  fi
done
