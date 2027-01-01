#!/usr/bin/env python3
"""Fine-tuning cells that did not finish, as one new Indexed Job made from specs of build_ft_budget_jobs.py.

The JetClass-II cells of 29 Dec asked for 28Gi. Training fits, the scoring of the 903,922 test jets needs 31 to 37 GiB
(memory_peak_bytes of the earlier cells), so they were killed after the trained state was saved. The new spec runs the
same commands with --memory, and a cell whose state is saved (it is copied only after every check of the training) is
only scored, never trained again. Nothing else changes.

    python3 scripts/build_ft_finish_jobs.py --name ft-budget-...-raunav --cells SPEC:2,3 SPEC:0 [--products A B]
"""
from __future__ import annotations

import argparse
import pathlib
import re

K8S = pathlib.Path(__file__).resolve().parents[1] / "experiments/FT/k8s/budget"
START = "          [ -d ${CELL} ] && mv ${CELL} ${CELL}.partial.$(date -u +%s)\n"
END = "          [ \"${LEAN:-0}\" = 1 ] || cp ${RUN}/net_epoch-${LAST}_state.pt ${CELL}/net_last_epoch_state.pt\n"
SCORE = """          for D in ${CELL}.partial.*; do      # an attempt that a retry moved aside after its training was complete
            [ ! -f ${CELL}/net_best_epoch_state.pt ] || break
            [ -f ${D}/net_best_epoch_state.pt ] || continue
            [ ! -d ${CELL} ] || mv ${CELL} ${CELL}.unfinished.$(date -u +%s)
            mv ${D} ${CELL}
          done
          if [ -f ${CELL}/net_best_epoch_state.pt ]; then
          echo "$(date -u +%FT%TZ) pod=${POD_NAME} node=${NODE_NAME} ref=${REPO_REF} score only" >> ${CELL}/ATTEMPTS
          else
"""


def once(s: str, a: str, b: str) -> str:
    if s.count(a) != 1:
        raise SystemExit(f"FATAL: {s.count(a)} times in the spec: {a[:70]!r}")
    return s.replace(a, b)


def build(name: str, cells: list, memory: str, products: list, parallelism: int) -> str:
    """cells: [(spec file name, [cell numbers of its case block])], all with the same commands and the same tag."""
    lines, bodies = [], []
    for f, idx in cells:
        s = (K8S / f).read_text()
        found = dict(re.findall(r"^            (\d+)\) (TASK=.*;;)$", s, re.M))
        lines += [found[str(i)] for i in idx]
        body = re.sub(r"^            \d+\) TASK=.*;;\n", "", s[s.index("          set -euo"):s.index("        resources:")], flags=re.M)
        bodies.append(re.sub(r"[^\n]*JOB_COMPLETION_INDEX[^\n]*\n", "IDX\n", body))
    if len(set(bodies)) != 1:
        raise SystemExit("FATAL: the specs differ in their commands")
    if any("TASK=jc2b;" not in x or "LEAN=1;" not in x for x in lines) or len(set(lines)) != len(lines):
        raise SystemExit("FATAL: only lean JetClass-II cells, each once")
    s = (K8S / cells[0][0]).read_text()
    s = re.sub(r"^            \d+\) TASK=.*;;\n", "", s, flags=re.M)
    s = re.sub(r"(?:CELLS=\([^)]*\); )?IDX=.*JOB_COMPLETION_INDEX.*\n", "IDX=${JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}\n", s)
    s = once(s, "case ${IDX} in\n", "case ${IDX} in\n" + "".join(f"            {i}) {x}\n" for i, x in enumerate(lines)))
    s = re.sub(r"^  name: \S+", f"  name: {name}", s, count=1, flags=re.M)
    for k, v in (("completions", len(lines)), ("parallelism", parallelism), ("backoffLimitPerIndex", 1)):
        s = re.sub(rf"^  {k}: \d+", f"  {k}: {v}", s, count=1, flags=re.M)
    s = re.sub(r'memory: "\d+Gi", cpu', f'memory: "{memory}", cpu', s)
    s = once(once(s, START, SCORE + START), END, END + "          fi\n")
    if products:
        s = re.sub(r"(key: nvidia.com/gpu.product\n\s+operator: In\n\s+values: )\[.*?\]", lambda m: m[1] + str(products).replace("'", '"'), s)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cells", nargs="+", required=True, help="SPEC:0,3 with SPEC as in experiments/FT/k8s/budget")
    ap.add_argument("--memory", default="40Gi")
    ap.add_argument("--products", nargs="*", default=[])
    ap.add_argument("--parallelism", type=int, default=1)
    a = ap.parse_args()
    if not (a.name.startswith("ft-budget-") and a.name.endswith("-raunav")):
        raise SystemExit("FATAL: ft-budget-...-raunav")
    cells = [(f"job-{x.split(':')[0]}-raunav.yaml", [int(i) for i in x.split(":")[1].split(",")]) for x in a.cells]
    out = K8S / f"job-{a.name}.yaml"
    out.write_text(build(a.name, cells, a.memory, a.products, a.parallelism))
    print(out)


if __name__ == "__main__":
    main()
