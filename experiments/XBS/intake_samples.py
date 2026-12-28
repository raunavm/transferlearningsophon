#!/usr/bin/env python3
"""A read-only look at X->bb / X->bs files that have just arrived, before anything is staged: files and sizes, trees and
columns against the present samples, jet counts, mass and pT ranges, non-finite values, repeated jets, and jets shared
with our staged samples, the present raw files and every JetClass-II file (pretraining and test).

A jet is identified by the exact float32 bits of jet_pt, jet_eta, jet_energy, jet_sdmass (key B of
experiments/EVAL/check_split_jets.py: no label, and in every file we have); jet_pt and jet_eta alone are the looser key,
which finds a jet whose groomed mass or energy was recomputed. The files carry no event number and no generated jet, so
a second simulation of the same event cannot be seen. Control: the first staged QCD evaluation file is searched for in
JetClass-II together with the new jets, and every one of its jets must be found among the test files.

    python3 experiments/XBS/intake_samples.py --folder /data/Xbb-Xbs-data \\
        --signals xbb=Xbb_ntuple xbs=Xbs_ntuple --scale 1 5 20 --out <new file>.json

Every input is opened for reading; the one file written is --out, which must not exist yet.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("stage_xbx", REPO / "experiments/XBS/stage_xbx.py")
ST = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ST)

KEY = ("jet_pt", "jet_eta", "jet_energy", "jet_sdmass")
WINDOW = ST.X.SOPHON_WINDOW
BASE = ("double", "float", "uint64", "int64", "uint32", "int32", "int16", "uint8", "int8", "bool")
ROWS = 50_000            # jets read at a time
JET_LEVEL = [*KEY, "jet_phi", "jet_label"]


# ------------------------------------------------------------ keys
def key(cols) -> np.ndarray:
    """64-bit hash of the float32 bits of the columns, jet by jet."""
    h = np.zeros(len(cols[0]), np.uint64)
    with np.errstate(over="ignore"):
        for i, c in enumerate(cols):
            b = (np.ascontiguousarray(c, np.float32) + np.float32(0)).view(np.uint32).astype(np.uint64)
            h = h * np.uint64(0x9E3779B97F4A7C15) + b + np.uint64(i + 1)
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h ^= h >> np.uint64(31)
    return h


def keys(d: dict) -> dict:
    """{"jet": every KEY column, "pt_eta": the looser key}; empty if a column is absent."""
    return {"jet": key([d[c] for c in KEY]), "pt_eta": key([d[c] for c in KEY[:2]])} if all(c in d for c in KEY) else {}


# ------------------------------------------------------------ one file
def kind(t: str) -> str:
    """'list float' or 'scalar int32' from a ROOT or arrow type name."""
    many = "vector" in t or "[" in t or "list<" in t
    return ("list " if many else "scalar ") + next((b for b in BASE if b in t), t)


def columns(path: str) -> tuple[dict, dict]:
    """({tree: entries}, {column: kind} of the largest tree)."""
    trees = ST.inspect(path)["trees"]
    if not trees:
        return {}, {}
    big = max(trees, key=lambda k: trees[k]["entries"])
    return {k: v["entries"] for k, v in trees.items()}, {ST.BRANCH_MAP.get(c, c): kind(t) for c, t in trees[big]["branches"].items()}


def chunks(path: str, tree: str, only=None):
    import awkward as ak
    if path.endswith(".parquet"):
        for b in pq.ParquetFile(path).iter_batches(ROWS, columns=only):
            yield ak.from_arrow(pa.Table.from_batches([b]))
    else:
        import uproot
        with uproot.open(path) as f:
            yield from f[tree].iterate(step_size=ROWS, library="ak", filter_name=only)


def read(path: str, tree: str, only=None) -> tuple[dict, dict, dict]:
    """(jet-level columns, {column: values that are missing or not finite}, {particle code without a type: count})."""
    import awkward as ak
    jets, bad, codes = {}, {}, {}
    known = [c for v in ST.PID_CODES.values() for c in v]
    for a in chunks(path, tree, only):
        for c in a.fields:
            name = ST.BRANCH_MAP.get(c, c)
            flat = np.asarray(ak.flatten(a[c], axis=None))
            n = int(ak.sum(ak.is_none(a[c]))) + (int((~np.isfinite(flat)).sum()) if flat.dtype.kind == "f" else 0)
            bad[name] = bad.get(name, 0) + n
            if name == ST.PID_BRANCH:
                for v, m in zip(*np.unique(np.abs(flat), return_counts=True)):
                    if v not in known:
                        codes[str(v)] = codes.get(str(v), 0) + int(m)
            if name in (*KEY, "jet_phi", "jet_label"):
                jets.setdefault(name, []).append(np.ma.filled(np.ma.asarray(ak.to_numpy(a[c])).astype(np.float64), np.nan))
    return {c: np.concatenate(v) for c, v in jets.items()}, {c: n for c, n in bad.items() if n}, codes


# ------------------------------------------------------------ one signal
def sample_files(d: pathlib.Path) -> list[str]:
    return sorted(str(p) for p in d.rglob("*") if p.suffix in (".root", ".parquet"))


def back_to_back(phi: list) -> dict:
    """Share of neighbouring rows more than 2.8 apart in phi, and of random pairs: a large excess means that neighbouring
    rows are the two jets of one event, so a jet-by-jet split would put one event on both sides."""
    far = lambda a, b: np.abs((a - b + np.pi) % (2 * np.pi) - np.pi) > 2.8
    near = [far(p[:-1], p[1:]) for p in phi if p.size > 1]
    p = np.concatenate(phi)
    q = np.random.default_rng(1).permutation(p)
    return {"neighbours": float(np.concatenate(near).mean()) if near else None, "random_pairs": float(far(p, q).mean())}


def survey(files: list[str], ref: dict, required: list[str], only=None, workers: int = 1) -> tuple[dict, dict]:
    """(the record of one signal's files, its jet-level columns)."""
    out, jets, phi = {"files": [], "bytes": 0}, {}, []
    def one(f):
        trees, cols = columns(f)
        return trees, cols, read(f, max(trees, key=trees.get), only) if trees else None

    with ThreadPoolExecutor(workers) as ex:
        done = list(ex.map(one, files))
    for f, (trees, cols, got) in zip(files, done):
        size = pathlib.Path(f).stat().st_size
        r = {"file": f, "bytes": size, "trees": trees, "missing": sorted(set(ref) - set(cols)), "new": sorted(set(cols) - set(ref)),
             "other_type": {c: [ref[c], cols[c]] for c in sorted(set(ref) & set(cols)) if ref[c] != cols[c]}}
        derived = set(ST.PID_CODES) if ST.PID_BRANCH in cols else set()
        r["missing_for_our_networks"] = sorted(set(required) - set(cols) - derived)
        if trees:
            d, r["not_finite"], r["codes_without_type"] = got
            r["jets"] = max(trees.values())
            r["repeated_jets"] = r["jets"] - np.unique(keys(d)["jet"]).size if keys(d) else None
            for c, v in d.items():
                jets.setdefault(c, []).append(v)
            if "jet_phi" in d:
                phi.append(d["jet_phi"])
        out["files"].append(r)
        out["bytes"] += size
    n = sum(r.get("jets", 0) for r in out["files"])
    jets = {c: np.concatenate(v) for c, v in jets.items() if sum(map(len, v)) == n}      # a column of every file
    out["columns_of_first_file"] = columns(files[0])[1]
    out["jets"] = n
    for c in ("jet_pt", "jet_sdmass"):
        if c in jets and n:
            v = jets[c][np.isfinite(jets[c])]
            out[c] = {"min": float(v.min()), "max": float(v.max()), "percentiles_1_5_50_95_99": np.percentile(v, [1, 5, 50, 95, 99]).tolist()}
    if "jet_label" in jets:
        out["jet_label"] = {str(int(a)): int(b) for a, b in zip(*np.unique(jets["jet_label"], return_counts=True))}
    if phi:
        out["back_to_back"] = back_to_back(phi)
    if {"jet_pt", "jet_sdmass"} <= set(jets):
        sel, win = selected(jets), ST.X.in_window(jets["jet_sdmass"], *WINDOW)
        out["selected"], out["selected_in_window"] = int(sel.sum()), int((sel & win).sum())
        out["evaluation_in_window_at_present_split"] = int(round(out["selected_in_window"] * ST.EVAL_FRACTION))
    for k, v in keys(jets).items():
        out[f"repeated_{k}"] = n - np.unique(v).size
    return out, jets


def selected(d: dict) -> np.ndarray:
    pt, m, M = d["jet_pt"], d["jet_sdmass"], ST.MS
    return (pt > M.PT_LO) & (pt < M.PT_HI) & (m > M.MSD_LO) & (m < M.MSD_HI)


# ------------------------------------------------------------ against what we have
def load_keys(files: list[str]) -> dict:
    parts = [keys({c: t.column(c).to_numpy() for c in KEY}) for t in (ST.read_table(f, list(KEY)) for f in files)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


def staged_sets(root: pathlib.Path) -> dict:
    """{name: files} of the staged training, validation and evaluation jets."""
    out = {f"{s}/{p}": root / s / p for s in ("xbb", "xbs", "qcd") for p in ("pool", "eval")}
    out = {k: sorted(map(str, d.glob("*.parquet"))) for k, d in out.items()}
    for s in ("xbb", "xbs"):
        for p in ("train", "val"):
            out[f"pairs/{s}/{p}"] = sorted(map(str, (root / "pairs" / s).glob(f"{p}*.parquet")))
    return {k: v for k, v in out.items() if v}


def _scan(a):
    path, sets = a
    t = pq.read_table(path, columns=list(KEY))
    k = keys({c: t.column(c).to_numpy() for c in KEY})
    return ST.MS.jc2_role(path) or "no role", t.num_rows, {n: {x: np.intersect1d(k[x], v[x]) for x in v} for n, v in sets.items()}


def jc2_overlap(folder: pathlib.Path, sets: dict, workers: int) -> dict:
    """{role of the JetClass-II file: files, jets, and per set how many of its different jets are in them}."""
    files, out, hits = sorted(map(str, folder.glob("*.parquet"))), {}, {}
    small = {n: {x: np.unique(v) for x, v in k.items()} for n, k in sets.items()}
    with ThreadPoolExecutor(workers) as ex:
        for role, n, h in ex.map(_scan, ((f, small) for f in files)):
            r = out.setdefault(role, {"files": 0, "jets": 0})
            r["files"] += 1
            r["jets"] += n
            for s, v in h.items():
                for x, q in v.items():
                    hits.setdefault((role, s, x), []).append(q)
    for (role, s, x), q in hits.items():
        out[role].setdefault(s, {})[x] = int(np.unique(np.concatenate(q)).size)
    return out


def pair_sizes(jets: dict, qcd: tuple, scales) -> dict:
    """{scale: jets per class of the training pair} if the sample were scale times as large and split as now: the held-out
    QCD jets are fixed, so in every (pT, mass) cell the draw stops at the smaller of the two (xbx.matched_draw)."""
    edges = ST.X.grid_edges()
    n = (edges[0].size - 1) * (edges[1].size - 1)
    count = lambda p, m: (lambda c: np.bincount(c[c >= 0], minlength=n))(ST.X._cells(p, m, edges))
    ok = selected(jets)
    s, q = count(jets["jet_pt"][ok], jets["jet_sdmass"][ok]), count(qcd[3], qcd[4])
    return {f"{k:g}": int(np.clip(np.minimum((1 - ST.EVAL_FRACTION) * k * s, q).sum() - ST.N_VAL, 0, ST.N_TRAIN)) for k in scales}


# ------------------------------------------------------------ report
def flags(rep: dict) -> list[str]:
    out = []
    for s, r in rep["signals"].items():
        n = lambda c: sum(bool(f.get(c)) for f in r["files"])
        for c, text in (("missing_for_our_networks", "without a column our networks read"), ("missing", "without a column of the present samples"),
                        ("new", "with a new column"), ("other_type", "with a column of another type"), ("not_finite", "with values that are not finite"),
                        ("codes_without_type", "with particle codes that have no type")):
            if n(c):
                names = sorted({x for f in r["files"] for x in f.get(c) or ()})
                out.append(f"{s}: {n(c)} of {len(r['files'])} files {text}: {', '.join(names)}")
        if n("trees") < len(r["files"]) or any(len(f["trees"]) > 1 for f in r["files"]):
            out.append(f"{s}: a file with no tree or more than one")
        if r.get("repeated_jet") is None:
            out.append(f"{s}: no key: jets could not be compared")
        elif r["repeated_jet"]:
            out.append(f"{s}: {r['repeated_jet']:,} repeated jets")
        if r.get("evaluation_in_window_at_present_split", 0) < ST.X.A5_EVAL_FLOOR:
            out.append(f"{s}: fewer than {ST.X.A5_EVAL_FLOOR:,} evaluation jets in the mass window at the present split")
        for name, h in [*rep["present"].items(), *((f"JetClass-II {k}", v) for k, v in rep.get("jetclass2", {}).items())]:
            if h.get(s, {}).get("jet"):
                out.append(f"{s}: {h[s]['jet']:,} jets also in {name}")
    c = rep.get("control")
    if c and c["found_in_test_files"] != c["jets"]:
        out.append(f"CONTROL FAILED: {c['found_in_test_files']:,} of {c['jets']:,} known JetClass-II test jets found")
    return out


def page(rep: dict) -> str:
    L = [f"INTAKE {rep['folder']}"]
    for s, r in rep["signals"].items():
        L += [f"\n{s}: {len(r['files'])} files, {r['bytes'] / 1e6:,.0f} MB, {r['jets']:,} jets"
              f" ({min(f.get('jets', 0) for f in r['files']):,} to {max(f.get('jets', 0) for f in r['files']):,} a file)"]
        for c, name in (("jet_pt", "pT"), ("jet_sdmass", "soft-drop mass")):
            if c in r:
                p = r[c]["percentiles_1_5_50_95_99"]
                L += [f"  {name}: {r[c]['min']:.1f} to {r[c]['max']:.1f} GeV; 5%, 50%, 95%: {p[1]:.1f}, {p[2]:.1f}, {p[3]:.1f}"]
        if "selected" in r:
            L += [f"  after our selection {r['selected']:,}; of these in {WINDOW[0]:g}-{WINDOW[1]:g} GeV {r['selected_in_window']:,}"
                  f" (evaluation at the present split: about {r['evaluation_in_window_at_present_split']:,})"]
        L += [f"  jet_label: {r.get('jet_label')}", f"  repeated jets: {r.get('repeated_jet')}; same pT and eta: {r.get('repeated_pt_eta')}",
              f"  back to back in phi: {r.get('back_to_back')}", f"  training pair, jets per class by sample size: {r.get('pair_sizes')}"]
    L += ["\nJets of the new sample found in what we have (all four columns / pT and eta only)"]
    for name, h in rep["present"].items():
        L += [f"  {name}: " + ", ".join(f"{s} {v['jet']:,} / {v['pt_eta']:,}" for s, v in h.items())]
    for role, v in rep.get("jetclass2", {}).items():
        L += [f"  JetClass-II {role} ({v['files']} files, {v['jets']:,} jets): "
              + ", ".join(f"{s} {v[s]['jet']:,} / {v[s]['pt_eta']:,}" for s in rep["signals"] if s in v)]
    if "control" in rep:
        L += [f"  control: {rep['control']['found_in_test_files']:,} of {rep['control']['jets']:,} staged QCD evaluation jets found in the test files"]
    return "\n".join(L + ["\nTO LOOK AT"] + [f"  - {f}" for f in rep["flags"] or ["nothing"]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folder", type=pathlib.Path, required=True)
    ap.add_argument("--signals", nargs="+", required=True, metavar="NAME=SUBFOLDER", help="e.g. xbb=Xbb_ntuple xbs=Xbs_ntuple")
    ap.add_argument("--present", type=pathlib.Path, default="/data/Xbb-Xbs-data", help="the present raw files")
    ap.add_argument("--staged", type=pathlib.Path, default="/data/xbx/v2")
    ap.add_argument("--jc2", type=pathlib.Path, default=ST.JC2, help="the JetClass-II files")
    ap.add_argument("--scale", type=float, nargs="+", default=[1], help="also give the training pair of a sample this many times as large")
    ap.add_argument("--jet-level", action="store_true", help="read the jet-level columns only: no check of the particle values")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"FATAL: {a.out} exists")
    ST.JC2 = str(a.jc2)          # where pool_index reads the held-out QCD
    signals = {s: sample_files(a.folder / d) for s, d in (x.split("=") for x in a.signals)}
    empty = [s for s, f in signals.items() if not f]
    if empty:
        raise SystemExit(f"FATAL: no .root or .parquet file for {empty} in {a.folder}")
    raw = sample_files(a.present)
    ref, required = columns(raw[0])[1], ST.config_branches()
    rep, jets = {"folder": str(a.folder), "reference_file": raw[0], "signals": {}, "present": {}}, {}
    for s, files in signals.items():
        rep["signals"][s], jets[s] = survey(files, ref, required, JET_LEVEL if a.jet_level else None, a.workers if a.jet_level else 1)
        print(f"{s}: read", flush=True)
    new = {s: k for s, k in ((s, keys(d)) for s, d in jets.items()) if k}
    have = {f"the present raw files, {pathlib.Path(d).name}": [f for f in raw if str(pathlib.Path(f).parent) == d]
            for d in sorted({str(pathlib.Path(f).parent) for f in raw})}
    have.update({f"staged {k}": v for k, v in staged_sets(a.staged).items()})
    control = {}
    for name, files in have.items():
        k = load_keys(files)
        rep["present"][name] = {s: {x: int(np.isin(v[x], k[x]).sum()) for x in v} for s, v in new.items()}
        if name == "staged qcd/eval":
            control = load_keys(files[:1])
    for s in new:
        other = [new[t] for t in new if t != s]
        if other:
            rep["present"].setdefault("the other new signal", {})[s] = {
                x: int(np.isin(new[s][x], np.concatenate([o[x] for o in other])).sum()) for x in new[s]}
    if new and a.jc2.is_dir():
        r = jc2_overlap(a.jc2, {**new, **({"control": control} if control else {})}, a.workers)
        rep["jetclass2"] = r
        if control:
            rep["control"] = {"jets": int(np.unique(control["jet"]).size), "found_in_test_files": r.get("ft_test", {}).get("control", {}).get("jet", 0)}
        qcd = ST.pool_index("qcd", a.staged)
        for s in new:
            rep["signals"][s]["pair_sizes"] = pair_sizes(jets[s], qcd, a.scale)
    rep["flags"] = flags(rep)
    text = page(rep)
    with open(a.out, "x") as f:
        f.write(json.dumps(rep, indent=1) + "\n")
    print(text)
    print("INTAKE COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
