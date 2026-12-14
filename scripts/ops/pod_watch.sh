#!/bin/bash
# Pod watch for the sizes jobs (user 14 Dec, A6): every minute, print each sizes pod that newly finished or failed,
# then give freed slots to fill_jobs.txt (fill_slots.sh). State (pod -> phase) in pod_watch_state.txt, kept across
# restarts so no change is missed. Runs until killed.
DIR=$(cd "$(dirname "$0")" && pwd); S=$DIR/pod_watch_state.txt
pods () { kubectl get pods -n cms-ml --no-headers 2>/dev/null | grep -E "ft-budget-fixed-sizes|budget-readout-sizes" | awk '{print $1, $3}' | sort; }
[ -f "$S" ] || pods > "$S"
while true; do
  cur=$(pods)
  if [ -n "$cur" ]; then
    ev=$(comm -13 "$S" <(echo "$cur") | grep -E " (Completed|Error|OOMKilled|CrashLoopBackOff|Failed|Evicted)$")
    echo "$cur" > "$S"
    if [ -n "$ev" ]; then echo "$ev"; "$DIR/fill_slots.sh" 2>&1; fi
  fi
  sleep 60
done
