"""RW-D (user 2026-12-16): are the frozen and fine-tuned 188-way read-outs (curves_v2/pairs188_{probe,ft}_rwc) on the
same test jets? Matching label sequences alone do not show it. Read-only on /data, CPU.

Prints one IDENTITY line per check:
  - the parquet both builders name (/data/finetune/jc2_bal/test.parquet): its rows, and its jet_pt / jet_energy;
  - every fine-tuned 10^6 cell the read-out used (build_ft_budget_jobs.paper_cells): its stored per-jet jet_pt and
    jet_energy (features/observers.npz) against the parquet's, row by row, and its labels;
  - every linear-probe test extraction the read-out used: its rows (rows.npy = 0..n-1 of the one file it streamed), its
    row count, its labels.
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pyarrow.parquet as pq

REPO = pathlib.Path(__file__).resolve().parents[2]
TEST = pathlib.Path("/data/finetune/jc2_bal/test.parquet")
PROBE = pathlib.Path("/data/results/eval/v2_linprobe_bal")
MODELS = sorted(p.stem for p in (REPO / "experiments/FIGS/data/v2/curves_v2/pairs188_probe_rwc").glob("*.json"))


def main() -> int:
    cols = [c for c in ("jet_pt", "jet_energy") if c in pq.read_schema(TEST).names]
    t = pq.read_table(TEST, columns=cols)
    obs = {c: t.column(c).to_numpy().astype(np.float32) for c in cols}
    pt = obs["jet_pt"]
    print(f"IDENTITY parquet {TEST}: {pt.size} rows, compared columns {cols}", flush=True)
    spec = importlib.util.spec_from_file_location("bfb", REPO / "scripts/build_ft_budget_jobs.py")
    bfb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bfb)
    cells = {m: pathlib.Path(c) for m, c in bfb.paper_cells("jc2b", 1_000_000).items()}
    ref = np.load(PROBE / "mtx-l188-s1/jc2bal/test/best70/label188.npy")
    bad = 0
    ft_models = sorted(p.stem for p in (REPO / "experiments/FIGS/data/v2/curves_v2/pairs188_ft_rwc").glob("*.json"))
    for m in ft_models:
        f = cells[m] / "features"
        o = np.load(f / "observers.npz")
        same = (all(np.array_equal(o[c], v) for c, v in obs.items())
                and np.array_equal(np.load(f / "label188.npy"), ref))
        bad += not same
        print(f"IDENTITY ft {m} {cells[m]}: observers and labels row by row = parquet: {same}", flush=True)
    for m in MODELS:
        ck = "init" if m.startswith("init-") else "best70"
        d = PROBE / m / "jc2bal" / "test" / ck
        man = json.loads((d / "manifest.json").read_text())
        rows = np.load(d / "rows.npy")
        same = (man["n_test_files"] == 1 and man["n_stream"] == pt.size and np.array_equal(rows, np.arange(pt.size))
                and np.array_equal(np.load(d / "label188.npy"), ref))
        bad += not same
        print(f"IDENTITY probe {m}: one file, {man['n_stream']} rows streamed in order, labels = reference: {same}",
              flush=True)
    print(f"IDENTITY done: {bad} failing", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
