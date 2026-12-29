#!/bin/bash
# watch_flavor.sh without waking on every start (user 27 Dec: no report of each job that starts): starts are printed and
# the watch goes on; it exits at anything else (an end, a failure, an epoch line it reports, an error of the watcher).
cd "$(dirname "$0")/../.."
while true; do
  OUT=$(bash scripts/ops/watch_flavor.sh "$@" 2>&1); RC=$?
  echo "$(date -u +%H:%M) ${OUT}"
  [ ${RC} -eq 0 ] || exit ${RC}
  echo "${OUT}" | grep -v '^$' | grep -qv ' STARTED on ' && exit 0
  sleep 5
done
