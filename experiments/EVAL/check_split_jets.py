#!/usr/bin/env python3
"""No evaluation or downstream-training jet occurs, as a jet, in any pretraining file; no downstream test jet occurs in
a downstream training or validation set. Extends experiments/EVAL/check_test_disjoint.py from one test set and the
JetClass-II training subsets to every downstream set and all 2,010 JetClass-II files. Reads only; CPU.

The pretraining file lists are read from the runs' recipe.json (what pretrain_v2.py was given), never typed here.
A jet is identified by the exact float32 bits of jet-level columns, hashed to 64 bits per key:
  A   jet_label, jet_pt, jet_eta, jet_sdmass, genjet_pt, genjet_sdmass      check_test_disjoint.py's key
  B   jet_pt, jet_eta, jet_energy, jet_sdmass                               label-free; every staged set has it
  C   jet_pt, jet_eta                                                       loose: finds a jet whose groomed mass, label
                                                                            or energy changed; chance matches expected
  D   jet_pt, jet_eta, jet_phi, jet_energy                                  for the samples without a soft-drop mass
  G   genjet_pt, genjet_eta, genjet_phi, genjet_energy                      same generated jet, simulated twice
  E   pt, eta, mass of the first entry of aux_genpart                       same hard process (siblings of one event)
Controls: (1) the subsets of /data/finetune/jc2 (v1, drawn from the pretraining training files) must be found in full;
(2) rows of downstream sets written into parquet copies of pretraining files must be found, exactly as many as planted,
with the label and the generator columns intact and changed; (3) every staged JetClass-II row must be found at its
recorded source row. Chance: expected accidental matches from the measured single-column collision rates.

    python3 check_split_jets.py scan  --work /tmp/w/keys --workers 6
    python3 check_split_jets.py check --work /tmp/w/keys --out /tmp/w/split_jets.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

JC2 = "/jc2/jet_data"
MTX, FT, XBX = "/data/results/mtx_v2", "/data/finetune", "/data/xbx/v2"
SRC_MULT = 10_000_000
KEYS = {"A": ("jet_label", "jet_pt", "jet_eta", "jet_sdmass", "genjet_pt", "genjet_sdmass"),
        "B": ("jet_pt", "jet_eta", "jet_energy", "jet_sdmass"), "C": ("jet_pt", "jet_eta"),
        "D": ("jet_pt", "jet_eta", "jet_phi", "jet_energy"),
        "G": ("genjet_pt", "genjet_eta", "genjet_phi", "genjet_energy"), "E": ("aux0_pt", "aux0_eta", "aux0_mass")}
AUX = {"aux0_pt": "aux_genpart_pt", "aux0_eta": "aux_genpart_eta", "aux0_mass": "aux_genpart_mass"}
JC1_KEY = {"J": ("aux_genpart_pt", "aux_genpart_eta", "aux_genpart_phi")}   # JetClass: the generated parent particle, one per jet
SCALARS = sorted({c for k in "ABCDG" for c in KEYS[k]})
JC1 = ["HToBB", "HToCC", "HToGG", "HToWW2Q1L", "HToWW4Q", "TTBar", "TTBarLep", "WToQQ", "ZToQQ", "ZJetsToNuNu"]


# ------------------------------------------------------------ keys
def mix(h):
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def bits(x) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype.kind in "iub":
        return x.astype(np.int64).view(np.uint64)
    x = np.ascontiguousarray(x, dtype=np.float32) + np.float32(0)          # -0 -> +0
    return x.view(np.uint32).astype(np.uint64)


def hash_cols(cols) -> np.ndarray:
    h = np.zeros(len(cols[0]), np.uint64)
    with np.errstate(over="ignore"):
        for i, c in enumerate(cols):
            h = mix(h * np.uint64(0x9E3779B97F4A7C15) + bits(c) + np.uint64(i + 1))
    return h


def first(col) -> np.ndarray:
    """First entry of each list, NaN where the list is empty."""
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if isinstance(a, pa.ChunkedArray):
        a = a.chunk(0)
    o, v = a.offsets.to_numpy(), a.values.to_numpy(zero_copy_only=False)
    out, m = np.full(len(o) - 1, np.nan, np.float32), np.diff(o) > 0
    out[m] = v[o[:-1][m]]
    return out


def read_cols(path) -> dict:
    names = set(pq.read_schema(path).names)
    want = [c for c in SCALARS + ["jc2bal_src", "xbx_class", "label"] if c in names]
    sch = pq.read_schema(path)
    aux = [c for c in AUX.values() if c in names and pa.types.is_list(sch.field(c).type)]
    want += [c for c in JC1_KEY["J"] if c in names and c not in aux and not pa.types.is_list(sch.field(c).type)]
    t = pq.read_table(path, columns=want + aux)
    out = {c: t.column(c).to_numpy() for c in want}
    for k, c in AUX.items():
        if c in aux:
            out[k] = first(t.column(c))
    return out


def keys_of(cols: dict) -> dict:
    out = {}
    for k, need in {**KEYS, **JC1_KEY}.items():
        if all(c in cols for c in need):
            h = hash_cols([cols[c] for c in need])
            # no generator jet / no recorded parton: not an identity, so a value no other row shares
            if k in "GEJ":
                bad = ~(np.asarray(cols[need[0]], np.float64) > 0)
                h[bad] = 0
            out[k] = h
    return out


# ------------------------------------------------------------ the JetClass-II files
def runs(repo) -> list:
    return [x.split("#")[0].strip() for x in open(f"{repo}/configs/arms/v2_paper_runs.txt") if x.split("#")[0].strip()]


def pretraining_lists(repo) -> tuple:
    """(training paths, validation basenames) of every paper run's recipe.json; they must be one list."""
    seen = set()
    for r in runs(repo):
        d = json.load(open(f"{MTX}/{r}/recipe.json"))
        seen.add((tuple(sorted(os.path.basename(p) for p in d["data_train"])), tuple(sorted(d["data_val"]))))
    if len(seen) != 1:
        raise SystemExit(f"FATAL: {len(seen)} different pretraining file lists")
    return seen.pop()


def scan_file(path):
    c = read_cols(path)
    sel = (c["jet_pt"] > 200) & (c["jet_pt"] < 2500) & (c["jet_sdmass"] > 20) & (c["jet_sdmass"] < 500)
    k = keys_of(c)
    return os.path.basename(path), np.stack([k[x] for x in KEYS]), sel, c["jet_label"].astype(np.int16)


def scan(a):
    a.work.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(f"{JC2}/*.parquet"))
    names, off, K, S, L = [], [0], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (n, k, s, l) in enumerate(ex.map(scan_file, files, chunksize=2)):
            names.append(n); off.append(off[-1] + k.shape[1]); K.append(k); S.append(s); L.append(l)
            if i % 100 == 99 or i == len(files) - 1:
                print(f"{i + 1}/{len(files)} files, {off[-1]:,} rows, {time.time() - t0:.0f} s", flush=True)
    K = np.concatenate(K, axis=1)
    for i, x in enumerate(KEYS):
        np.save(a.work / f"key_{x}.npy", K[i])
    np.save(a.work / "selected.npy", np.concatenate(S)); np.save(a.work / "label.npy", np.concatenate(L))
    json.dump({"names": names, "offsets": off}, open(a.work / "files.json", "w"))
    print("SCAN COMPLETE", flush=True)


# ------------------------------------------------------------ the downstream sets
def downstream(repo) -> dict:
    """{set: (kind, [files])}. kind: test | train | val | control."""
    j, out = lambda *p: "/".join(p), {}
    bal = j(FT, "jc2_bal")
    for f in sorted(glob.glob(f"{bal}/*.parquet")):
        n = os.path.basename(f)[:-8]
        out[f"jc2_bal/{n}"] = ("test" if "test" in n else "val" if n.startswith("val") else "train", [f])
    for d in ("jc2_v2", "jc2_sib"):
        for f in sorted(glob.glob(f"{FT}/{d}/*.parquet")):
            n = os.path.basename(f)[:-8]
            out[f"{d}/{n}"] = ("test" if "test" in n else "val" if n.startswith("val") else "train", [f])
    out["xbx/qcd/eval"] = ("test", sorted(glob.glob(f"{XBX}/qcd/eval/*.parquet")))
    for s in ("xbb", "xbs"):
        out[f"xbx/{s}/eval"] = ("test", sorted(glob.glob(f"{XBX}/{s}/eval/*.parquet")))
        out[f"xbx/{s}/pool"] = ("pool", sorted(glob.glob(f"{XBX}/{s}/pool/*.parquet")))
        out[f"xbx/pairs/{s}/train"] = ("train", sorted(glob.glob(f"{XBX}/pairs/{s}/train_*.parquet")))
        out[f"xbx/pairs/{s}/val"] = ("val", [f"{XBX}/pairs/{s}/val.parquet"])
    for f in sorted(glob.glob(f"{FT}/jc1/*.parquet")):
        n = os.path.basename(f)[:-8]
        out[f"jc1/{n}"] = ("val" if n.startswith("val") else "train", [f])
    out["jc1/test"] = ("test", [f for c in JC1 for f in sorted(glob.glob(f"/data/JetClass/Pythia/test_20M/{c}_*.root"))[:2]])
    for d, sub in (("top", "top_sub"), ("qg", "qg_v2_sub")):
        for f in sorted(glob.glob(f"{FT}/{sub}/*.parquet")):
            n = os.path.basename(f)[:-8]
            out[f"{d}/{n}"] = ("val" if n.startswith("val") else "train", [f])
    out["top/test"] = ("test", [f"{FT}/top/top_test.parquet"])
    out["qg/test"] = ("test", [f"{FT}/qg_v2/qg_chunk18.parquet", f"{FT}/qg_v2/qg_chunk19.parquet"])
    for f in sorted(glob.glob(f"{FT}/jc2/*.parquet")):
        out[f"CONTROL jc2(v1)/{os.path.basename(f)[:-8]}"] = ("control", [f])
    return out


def load_set(files) -> dict:
    parts = []
    for f in files:
        if f.endswith(".root"):
            import uproot
            with uproot.open(f) as r:
                a = r["tree"].arrays(["jet_pt", "jet_eta", "jet_phi", "jet_energy", "jet_sdmass", *JC1_KEY["J"]], library="np")
            parts.append(dict(a))
        else:
            parts.append(read_cols(f))
    return {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}


class Index:
    """Sorted keys of a set of rows: which query rows are in it, and where."""

    def __init__(self, key, rows):
        o = np.argsort(key[rows], kind="stable")
        self.k, self.r = key[rows][o], rows[o]

    def hit(self, q):
        i = np.searchsorted(self.k, q)
        i[i == self.k.size] = 0
        return (self.k[i] == q) & (q != 0), self.r[i]


def dup_rows(k) -> int:
    k = k[k != 0]
    return int(k.size - np.unique(k).size)


def check(a):
    repo = a.repo
    train, val = pretraining_lists(repo)
    meta = json.load(open(a.work / "files.json"))
    names, off = meta["names"], np.array(meta["offsets"])
    pos = {n: i for i, n in enumerate(names)}
    if [n for n in list(train) + list(val) if n not in pos]:
        raise SystemExit("FATAL: a pretraining file was not scanned")
    K = {x: np.load(a.work / f"key_{x}.npy") for x in KEYS}
    sel, lab = np.load(a.work / "selected.npy"), np.load(a.work / "label.npy")
    census = json.load(open(f"{FT}/jc2_bal/census.json"))["files"]
    held, ftest = ([os.path.basename(f) for f in census[r]] for r in ("ft_heldout", "ft_test"))
    role = np.full(off[-1], 9, np.int8)                       # 0 pretrain train, 1 pretrain val, 2 held-out, 3 test
    counts = np.zeros(len(names), int)
    for r, fl in enumerate((train, val, held, ftest)):
        for n in fl:
            i = pos[n]
            role[off[i]:off[i + 1]] = r
            counts[i] += 1
    R = ("pretrain_train", "pretrain_val", "heldout", "test")
    res = {"pretraining": {"n_runs": len(runs(repo)), "train_files": len(train), "val_files": len(val),
                           "files_in_no_role_or_two": [n for n, c in zip(names, counts) if c != 1],
                           "rows": {x: int((role == i).sum()) for i, x in enumerate(R)},
                           "rows_selected": {x: int((sel & (role == i)).sum()) for i, x in enumerate(R)}}}
    print(json.dumps(res["pretraining"], indent=1), flush=True)

    def where(r):
        i = int(np.searchsorted(off, r, side="right") - 1)
        return names[i], int(r - off[i])

    # ---- the JetClass-II release itself: duplicates within and between the four roles
    rel = {}
    for x in KEYS:
        k = K[x]
        o = np.argsort(k, kind="stable")
        s = k[o]
        same = (s[1:] == s[:-1]) & (s[1:] != 0)
        i = np.flatnonzero(same)
        ra, rb = o[i], o[i + 1]
        fa, fb = np.searchsorted(off, ra, side="right"), np.searchsorted(off, rb, side="right")
        m = np.zeros((4, 4), int)
        np.add.at(m, (np.minimum(role[ra], role[rb]), np.maximum(role[ra], role[rb])), 1)
        ex = [(where(p), where(q)) for p, q in list(zip(ra[fa != fb], rb[fa != fb]))[:6]]
        rel[x] = {"adjacent_equal_pairs": int(i.size), "in_different_files": int((fa != fb).sum()),
                  "row_distance_in_same_file_max": int(np.abs(ra - rb)[fa == fb].max()) if (fa == fb).any() else None,
                  "by_role_pair": {f"{R[p]}|{R[q]}": int(m[p, q]) for p in range(4) for q in range(p, 4)}, "examples": ex}
        print("release", x, json.dumps(rel[x]), flush=True)
    res["release"] = rel

    pre = np.flatnonzero(role <= 1)
    I = {x: Index(K[x], pre) for x in KEYS}
    IH = {x: Index(K[x], np.flatnonzero(role == 2)) for x in "AB"}
    IT = {x: Index(K[x], np.flatnonzero(role == 3)) for x in "AB"}

    # ---- every downstream set against every pretraining row
    sets, D, C = {}, {}, {}
    for name, (kind, files) in downstream(repo).items():
        c = load_set(files)
        k = keys_of(c)
        n = len(next(iter(k.values())))
        r = {"kind": kind, "files": len(files), "jets": n, "keys": sorted(k), "in_pretraining": {}, "duplicate_rows": {},
             "hits": {}}
        for x, q in k.items():
            r["duplicate_rows"][x] = dup_rows(q)
            if x not in I:
                continue
            h, rows = I[x].hit(q)
            r["in_pretraining"][x] = int(h.sum())
            if kind != "control" and 0 < h.sum():
                j = np.flatnonzero(h)
                r["hits"][x] = [{"row": int(p), "at": where(rows[p]),
                                 "set_values": {v: float(c[v][p]) for v in ("jet_pt", "jet_eta", "jet_energy", "jet_sdmass", "jet_label") if v in c}}
                                for p in j[:40]]
        if name.startswith(("jc2_bal", "jc2_v2", "jc2_sib", "CONTROL")):
            r["in_heldout"], r["in_test"] = {}, {}
            for x in "AB":
                r["in_heldout"][x], r["in_test"][x] = int(IH[x].hit(k[x])[0].sum()), int(IT[x].hit(k[x])[0].sum())
        if name.startswith("xbx") and "xbx_class" in c:
            for cl in (0, 1):
                m = c["xbx_class"] == cl
                if m.any():
                    r[f"class{cl}"] = {"jets": int(m.sum()), "in_pretraining_B": int((I["B"].hit(k["B"])[0] & m).sum()),
                                       "in_heldout_B": int((IH["B"].hit(k["B"])[0] & m).sum()),
                                       "in_test_B": int((IT["B"].hit(k["B"])[0] & m).sum())}
        if "jc2bal_src" in c:
            src = c["jc2bal_src"]
            fl = np.array([pos[n_] for n_ in (ftest if name.startswith("jc2_sib") else held + ftest)])   # stage_jc2_siblings.py: test list alone
            g = off[fl[src // SRC_MULT]] + src % SRC_MULT
            r["source_row_agrees"] = {x: int((K[x][g] == k[x]).sum()) for x in k}
            r["source_role"] = {R[i]: int((role[g] == i).sum()) for i in range(4)}
            r["source_selected"] = int(sel[g].sum())
        if "jet_label" in c:
            b = np.bincount(c["jet_label"], minlength=188)
            r["classes_absent"], r["max_per_class"] = int((b == 0).sum()), int(b.max())
        sets[name] = r
        D[name] = (kind, k)
        if name in ("jc2_bal/test", "jc2_bal/pairs_test", "xbx/qcd/eval", "xbx/xbb/eval", "jc2_bal/train_N1000000_s1"):
            C[name] = c
        print(name, json.dumps({q: v for q, v in r.items() if q != "hits"}), flush=True)
    res["sets"] = sets

    # ---- downstream sets of one task against each other
    pairs = {}
    for t in ("jc2", "xbx/pairs/xbb", "xbx/pairs/xbs", "jc1", "top", "qg"):
        if t.startswith("xbx/"):
            s = t.split("/")[-1]
            mem = [f"xbx/pairs/{s}/train", f"xbx/pairs/{s}/val", f"xbx/{s}/pool", f"xbx/{s}/eval", "xbx/qcd/eval"]
        elif t == "jc2":
            mem = [n for n in D if n.startswith(("jc2_bal/", "jc2_v2/", "jc2_sib/", "xbx/qcd", "xbx/pairs"))]
        else:
            mem = [n for n in D if n.startswith(t + "/")]
        for i, p in enumerate(mem):
            for q in mem[i + 1:]:
                kp, kq = D[p][1], D[q][1]
                x = "B" if "B" in kp and "B" in kq else "D"
                n = int(np.isin(kq[x], kp[x]).sum())
                gen = {y: int((np.isin(kq[y], kp[y]) & (kq[y] != 0)).sum()) for y in "GEJ" if y in kp and y in kq}
                pairs[f"{p} ({D[p][0]}) | {q} ({D[q][0]})"] = {"key": x, "rows_of_second_in_first": n, "generator_level": gen,
                                                              "rows_of_first_in_second": int(np.isin(kp[x], kq[x]).sum())}
    res["between_sets"] = pairs
    for n, v in pairs.items():
        print("between", n, v, flush=True)

    # ---- chance matches from the measured single-column collision rates
    rng = np.random.default_rng(20261221)
    sample = [names[i] for i in rng.choice(np.flatnonzero(np.isin(names, list(train))), 40, replace=False)]
    P = load_set([f"{JC2}/{n}" for n in sample])
    T = C["jc2_bal/test"]
    def rate(v):
        up, cp = np.unique(bits(P[v]), return_counts=True)
        ut, ct = np.unique(bits(T[v]), return_counts=True)
        _, a1, b1 = np.intersect1d(up, ut, return_indices=True)
        return float((cp[a1] * ct[b1]).sum() / (len(P[v]) * len(T[v])))
    p1 = {v: rate(v) for v in ("jet_pt", "jet_eta", "jet_energy", "jet_sdmass", "genjet_pt", "genjet_sdmass", "jet_phi")}
    N, M = len(T["jet_pt"]), len(pre)
    res["chance"] = {"single_column_rate": p1, "pretraining_rows": M, "test_rows": N,
                     "expected_C": N * M * p1["jet_pt"] * p1["jet_eta"],
                     "expected_B_times_sdmass_only": N * M * p1["jet_pt"] * p1["jet_eta"] * p1["jet_sdmass"],
                     "hash_collisions_64bit": N * M / 2 ** 64}
    print("chance", json.dumps(res["chance"]), flush=True)

    # ---- planted copies in pretraining files, through the same reader
    res["planted"] = []
    for host, (sname, c) in zip((train[700], val[3], train[5], val[-1], train[-1]), C.items()):
        t = pq.read_table(f"{JC2}/{host}", columns=SCALARS + list(AUX.values()))
        n = 25
        at, frm = np.sort(rng.choice(t.num_rows, n, replace=False)), rng.choice(len(c["jet_pt"]), n, replace=False)
        for mode in ("copied", "label and generator columns changed"):
            u = t
            for v in SCALARS:
                x = np.array(t.column(v).to_numpy())
                if v in c and (mode == "copied" or not v.startswith(("jet_label", "genjet"))):
                    x[at] = c[v][frm]
                u = u.set_column(u.schema.get_field_index(v), v, pa.array(x))
            f = a.work / "planted.parquet"
            pq.write_table(u, f)
            kk = keys_of(read_cols(str(f)))
            i = pos[host]
            full = {}
            q = D[sname][1]
            for x in q:
                key = K[x].copy()
                key[off[i]:off[i + 1]] = kk[x]
                full[x] = int(Index(key, pre).hit(q[x])[0].sum()) - sets[sname]["in_pretraining"][x]
            res["planted"].append({"host": host, "set": sname, "mode": mode, "planted": n, "extra_hits": full})
            print("planted", json.dumps(res["planted"][-1]), flush=True)
    a.out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print("CHECK COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("scan", "check"))
    ap.add_argument("--work", type=pathlib.Path, required=True)
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parents[2]) if len(pathlib.Path(__file__).resolve().parents) > 2 else ".")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    scan(a) if a.cmd == "scan" else check(a)
