#!/bin/bash
# The sizes rate scan as run (user 14 Dec, A6): pull the raw per-cell scan through the read-only pull pod, then apply
# the rules. Usage: scripts/ops/rate_scan.sh [OUT.json] [--sizes|--ssl]   (default scripts/ops/rate_scan_last.json, --sizes;
# --ssl: the self-supervised rows, LEDGER 2026-12-18)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-scripts/ops/rate_scan_last.json}
MODE=${2:---sizes}
case "${MODE}" in --sizes|--ssl) ;; *) echo "FATAL: mode ${MODE}: --sizes or --ssl"; exit 1;; esac
P=$(kubectl get pods -n cms-ml --no-headers 2>/dev/null | awk '/^pull-host-raunav/ && $3=="Running"{print $1}')
[ -n "$P" ] || { echo "FATAL: no running pull-host-raunav pod (kubectl apply -f experiments/FIGS/k8s/job-pull-host-raunav.yaml)"; exit 1; }
kubectl exec -i -n cms-ml "$P" -- python3 - rate_search < experiments/FIGS/pull_mlst_data.py > "$OUT"
python3 experiments/FT/rate_search.py "$OUT" "${MODE}"
