#!/bin/bash
# The watcher of 26 Dec: the self-supervised runs, the flavor steps of docs/ops/queue_1226.txt and the three fine-tunings. Exits at each event: act, start again.
cd "$(dirname "$0")/../.." && WATCH_STATE=watch_jobs_state_1226.txt exec python3 -u scripts/ops/watch_jobs.py refit5-fit-flavf1-s3-raunav \
  ft-budget-flav3-jc2b1e6-raunav $(cut -d'|' -f1 docs/ops/queue_1226.txt) "$@"
