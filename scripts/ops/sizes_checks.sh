#!/bin/bash
# The checks before the sizes read-out (user 14 Dec ~18:15, 1) as run: the builder's cells (sizes_row_cells with the
# search's own seed-1 cells) are checked in the read-only pull pod, then summarized here.
# Usage: scripts/ops/sizes_checks.sh OUT.json [sizes_metrics.json]
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:?OUT.json}
P=$(kubectl get pods -n cms-ml --no-headers 2>/dev/null | awk '/^pull-host-raunav/ && $3=="Running"{print $1}')
[ -n "$P" ] || { echo "FATAL: no running pull-host-raunav pod"; exit 1; }
{ printf 'import json\nEXPECTED = json.loads(r"""%s""")\n' \
    "$(python3 -c "import sys, json; sys.path.insert(0, 'scripts'); import build_ft_budget_jobs as B; print(json.dumps(B.sizes_row_cells(with_search=True)))")"
  cat experiments/FT/sizes_checks.py; } | kubectl exec -i -n cms-ml "$P" -- python3 - > "$OUT"
python3 experiments/FT/sizes_checks.py summarize "$OUT" ${2:-}
