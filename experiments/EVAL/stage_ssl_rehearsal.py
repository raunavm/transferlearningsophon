#!/usr/bin/env python3
"""A small copy of every input of the self-supervised evaluation, for its rehearsal (scripts/ssl_rehearsal.py).

Reads /data, writes only under --root. A rehearsal pod mounts --root as its own /data, so the jobs' hard-coded paths and
scripts run unchanged and nothing they write can reach a real result. Every file keeps the name and path it has on /data.

  runs       stand-ins for the three self-supervised runs: 80 epochs of records and best_window_epoch.json as
             pretrain_v2.write_window_best writes it. The chosen epoch (CHOSEN) holds one saved state of the running run
             1 (its epochs 9, 4 and 2, from 0); every other epoch of the window holds its epoch 0, so a job that loads
             the wrong epoch is seen in the sha256. Also mtx-l188-s1 as it is, and two networks with stored results in the
             self-supervised checkpoint's form (trunk.*, decoder.*): the 188-class run 1 (mtx-ctl188-s1) and the untrained
             network (mtx-ctluntr-s1), for experiments/EVAL/ssl_path_control.py. The untrained one lies beside run 2's
             initial trunk: beside its own it is refused, as it must be (extract_v2.load_headless)
  samples    the first rows of every training, validation and test file, the pairs' index restricted to them, and the
             JetClass test files' first events
  supervised the label sets' stored outputs on the test rows kept (scores, labels), with the accuracies of those rows
  jc1        for the mean-token probe on JetClass: the validation file, the stored labels of the validation and test jets kept
  large      for the rejection on the large pair samples, in the folder large_b, which that group's pod mounts in place of the pairs' files
             and scores: some of the pairs' test jets (pick), and of the label sets' stored scores those jets

The numbers made from these files are not results: they never enter the paper or a file its build reads.

    python3 experiments/EVAL/stage_ssl_rehearsal.py --root /data/results/eval/ssl_proof_1222/root runs samples supervised
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path("/data")
RUN1 = "results/mtx_v2/mtx-mpmcfm-s1"
REF = "results/mtx_v2/mtx-l188-s1"
CHOSEN = {"mtx-mpmcfm-s1": (74, 9), "mtx-mpmcfm-s2": (71, 4), "mtx-mpmcfm-s3": (77, 2)}    # run: (its epoch, run 1's state)
DECOY = 0
CONTROLS = ("mtx-ctl188-s1", "mtx-ctluntr-s1")
RUN2 = "results/mtx_v2/mtx-mpmcfm-s2"
N_EPOCHS, WINDOW = 80, range(70, 80)
N_TRAIN, N_SMALL, N_VAL, N_TEST = 20_480, 4_096, 4_096, 40_960      # probe training set; fine-tuning sets; val_fixed; test
N_BENCH_TRAIN, N_BENCH_TEST = 20_480, 8_192                         # top and quark/gluon full sets, test sets
N_BBCC_TRAIN, N_BBCC_TEST = 8_192, 16_384
N_XBX_SIDE, N_XBX_VAL, N_XBX_EVAL_FILES, N_QCD_FILES, N_QCD_ROWS, N_ROOT = 4_096, 8_192, 8, 2, 20_000, 1_000
POOLED = [f"mtx-{r}-s{k}" for r in ("l188", "l162", "r42q1", "r16q1") for k in (1, 2, 3)] + \
         ["mtx-rand2p1-s1", "mtx-rand2p2-s2", "mtx-rand2p3-s1", "mtx-rand2p4-s2", "mtx-rand2p5-s2"]
CLASS_TOKEN = [m for m in POOLED if m.startswith(("mtx-l188", "mtx-r16q1"))]
ATTN = POOLED + ["initbn-s1", "initbn-s2", "initbn-s3"]
N_LARGE, N_PLAIN = 86_657, 2_000                                    # large-sample rejection: signal jets below this row; plain background jets a pair
SUBSETS = "finetune/ssl_rehearsal_subsets_sha256.json"              # ft_v2.py verify's table for the small files


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class Stage:
    def __init__(self, root: pathlib.Path):
        self.root = root

    def dst(self, rel: str) -> pathlib.Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def copy(self, rel: str, to: str = "") -> None:
        p = self.dst(to or rel)
        if not p.exists():
            shutil.copyfile(DATA / rel, p.with_name(p.name + ".tmp"))
            os.replace(p.with_name(p.name + ".tmp"), p)

    def write(self, rel: str, text: str) -> None:
        p = self.dst(rel)
        p.with_name(p.name + ".tmp").write_text(text)
        os.replace(p.with_name(p.name + ".tmp"), p)

    def npz(self, rel: str, arrays: dict) -> None:
        p = self.dst(rel)
        np.savez(p.with_name("tmp." + p.name), **arrays)
        os.replace(p.with_name("tmp." + p.name), p)

    def npy(self, rel: str, a: np.ndarray) -> None:
        p = self.dst(rel)
        np.save(p.with_name("tmp." + p.name), a)
        os.replace(p.with_name("tmp." + p.name), p)

    def head(self, rel: str, n: int, balanced: str = "") -> int:
        """The first n rows of a parquet file (balanced: the first n of each value 0 and 1 of that column, in file
        order), with its schema. Returns the rows written."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        p = self.dst(rel)
        if p.exists():
            return pq.ParquetFile(p).metadata.num_rows
        pf, parts, got = pq.ParquetFile(DATA / rel), [], {0: 0, 1: 0}
        for b in pf.iter_batches(batch_size=4096):
            if balanced:
                y, keep = np.asarray(b.column(b.schema.get_field_index(balanced))).astype(int), []
                for i, v in enumerate(y):
                    if got[v] < n:
                        got[v] += 1
                        keep.append(i)
                b = b.take(pa.array(keep, pa.int64()))
                done = min(got.values()) >= n
            else:
                b = b.slice(0, n - got[0])
                got[0] += b.num_rows
                done = got[0] >= n
            parts.append(b)
            if done:
                break
        t = pa.Table.from_batches(parts, schema=parts[0].schema)
        pq.write_table(t, p.with_name(p.name + ".tmp"), row_group_size=4096)
        os.replace(p.with_name(p.name + ".tmp"), p)
        print(f"{rel}: {t.num_rows} of {pf.metadata.num_rows} rows", flush=True)
        return t.num_rows


def ssl_form(state: dict, decoder: dict) -> dict:
    """A network's trunk in the self-supervised checkpoint's form: trunk.mod.* without the output layer, and decoder.*
    (dropped by every reader)."""
    names = {k if k.startswith("mod.") else f"mod.{k}": v for k, v in state.items()}
    return {**{f"trunk.{k}": v for k, v in names.items() if not k.startswith("mod.fc.")}, **decoder}


def runs(s: Stage, only: str = "") -> None:
    """The stand-in runs and the controls; only: that control alone, added to the record."""
    import torch
    pt = _load("pretrain_v2", "experiments/MTX/pretrain_v2.py")
    src = DATA / RUN1
    held = sorted((src / "metrics").glob("epoch-*.json"))
    record = json.loads((s.root / "stage_runs.json").read_text()) if only else {"source": str(src), "states": {}}

    def stand_in(run: str, epoch: int, state: pathlib.Path, decoy: pathlib.Path, start: str = RUN1) -> None:
        rel = f"results/mtx_v2/{run}"
        for e in range(N_EPOCHS):
            d = json.loads(held[e % len(held)].read_text())
            d["run"], d["epoch"] = run, e
            d["selection"] = {**d["selection"], "value": -1.0 if e == epoch else -2.0 - 0.001 * (N_EPOCHS - e)}
            s.write(f"{rel}/metrics/epoch-{e:03d}.json", json.dumps(d, indent=1))
        out = s.root / rel
        pt.write_window_best(out, N_EPOCHS, {"rehearsal": "experiments/EVAL/stage_ssl_rehearsal.py"})
        for e in WINDOW:
            p = out / f"net_epoch-{e}_state.pt"
            if not p.exists():
                shutil.copyfile(state if e == epoch else decoy, p)
        s.write(f"{rel}/best_epoch.json", json.dumps({"epoch": epoch, "metric": "-val.loss", "value": -1.0}))
        s.copy(f"{RUN1}/recipe.json", f"{rel}/recipe.json")
        s.copy(f"{start}/init_trunk.pt", f"{rel}/init_trunk.pt")
        s.write(f"{rel}/DONE", "stand-in for the rehearsal, not a finished run\n")
        record["states"][run] = {"epoch": epoch, "state": str(state), "sha256": sha256(state), "decoy_sha256": sha256(decoy)}

    for run, (epoch, k) in ({} if only else CHOSEN).items():
        stand_in(run, epoch, src / f"net_epoch-{k}_state.pt", src / f"net_epoch-{DECOY}_state.pt")
    ref = DATA / REF
    best = json.loads((ref / "best_window_epoch.json").read_text())["epoch"]
    for e in range(N_EPOCHS):
        s.copy(f"{REF}/metrics/epoch-{e:03d}.json")
    for f in ("DONE", "best_epoch.json", "best_window_epoch.json", "recipe.json", "init_trunk.pt", "init_bn_state.pt", "init_bn.json",
              f"net_epoch-{best}_state.pt"):
        s.copy(f"{REF}/{f}")
    load = lambda p: torch.load(str(p), map_location="cpu", weights_only=True)      # noqa: E731
    dec = {k: v for k, v in load(src / f"net_epoch-{DECOY}_state.pt").items() if k.startswith("decoder.")}
    for run, state, frm in ((CONTROLS[0], load(ref / f"net_epoch-{best}_state.pt"), f"net_epoch-{best}_state.pt"),
                            (CONTROLS[1], load(ref / "init_bn_state.pt")["trunk"], "init_bn_state.pt")):
        if only not in ("", run):
            continue
        p = s.dst(f"results/mtx_v2/_forms/{run}.pt")
        torch.save(ssl_form(state, dec), p)
        stand_in(run, 75, p, src / f"net_epoch-{DECOY}_state.pt", RUN2 if run == CONTROLS[1] else RUN1)
        record["states"][run]["from"] = str(ref / frm)
    s.write("stage_runs.json", json.dumps(record, indent=1) + "\n")
    print("RUNS STAGED", json.dumps(record["states"]))


def samples(s: Stage) -> None:
    import pyarrow.parquet as pq
    n_file = pq.ParquetFile(DATA / "finetune/jc2_bal/test.parquet").metadata.num_rows
    stored = np.load(DATA / "results/eval/v2_linprobe_bal/mtx-l188-s1/jc2bal/test/best70/label188.npy", mmap_mode="r").size
    if n_file != stored:
        raise SystemExit(f"FATAL: the test file has {n_file} rows, the stored labels {stored}: a prefix is not a prefix")
    sizes = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py").SSL_SIZES
    bal = "finetune/jc2_bal"
    for n in sizes:
        s.head(f"{bal}/train_N{n}_s1.parquet", N_TRAIN if n == 1_000_000 else min(n, N_SMALL))
        s.head(f"finetune/jc1/train_N{n}_s1.parquet", min(n, N_SMALL))
    s.head(f"{bal}/val.parquet", N_SMALL)
    s.head(f"{bal}/test.parquet", N_TEST)
    for d in (bal, "finetune/jc1"):
        s.head(f"{d}/val_fixed.parquet", N_VAL)
        s.copy(f"{d}/DONE")
    s.head(f"{bal}/pairs_bbcc_train.parquet", N_BBCC_TRAIN)
    s.head(f"{bal}/pairs_bbcc_test.parquet", N_BBCC_TEST)
    z = np.load(DATA / bal / "pairs_bbcc_index.npz")
    kept = {"train": z["train_rows"][:N_BBCC_TRAIN], "test": z["test_rows"][:N_BBCC_TEST]}
    s.npz(f"{bal}/pairs_bbcc_index.npz", {f"{k}_rows": v for k, v in kept.items()})
    p = np.load(DATA / bal / "pairs_index.npz")
    s.npz(f"{bal}/pairs_index.npz", {k: p[k][np.isin(p[k], kept[k.split("/")[0]])] if "/bb_vs_cc/" in k else p[k] for k in p.files})
    # top and quark/gluon, every subset the full-set job verifies
    for d, full in (("top_sub", 1_200_000), ("qg_v2_sub", 1_600_000)):
        for f in sorted((DATA / "finetune" / d).glob("*.parquet")):
            s.head(f"finetune/{d}/{f.name}", N_BENCH_TRAIN if f"_N{full}_" in f.name else N_SMALL)
        s.copy(f"finetune/{d}/DONE")
    s.head("finetune/top/top_test.parquet", N_BENCH_TEST)
    for f in ("qg_v2/qg_chunk18", "qg_v2/qg_chunk19", "qg_herwig/qg_herwig_chunk0", "qg_herwig/qg_herwig_chunk1"):
        s.head(f"finetune/{f}.parquet", N_BENCH_TEST // 2)
    table = {f"/data/{q.relative_to(s.root)}": {"sha256": sha256(q), "bytes": q.stat().st_size}
             for q in sorted((s.root / "finetune").glob("*/*.parquet"))}
    s.write(SUBSETS, json.dumps({"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": table}, indent=1) + "\n")
    # the resonance benchmark
    for sig in ("xbb", "xbs"):
        s.head(f"xbx/v2/pairs/{sig}/train_00.parquet", N_XBX_SIDE, balanced="xbx_class")
        s.head(f"xbx/v2/pairs/{sig}/val.parquet", N_XBX_VAL)
        for f in sorted((DATA / f"xbx/v2/{sig}/eval").glob("*.parquet"))[:N_XBX_EVAL_FILES]:
            s.copy(f"xbx/v2/{sig}/eval/{f.name}")
        for f in (f"pairs/{sig}/DONE", f"{sig}/eval/DONE", f"closure/{sig}/PASS"):
            s.copy(f"xbx/v2/{f}")
    for f in sorted((DATA / "xbx/v2/qcd/eval").glob("*.parquet"))[:N_QCD_FILES]:
        s.head(f"xbx/v2/qcd/eval/{f.name}", N_QCD_ROWS)
    s.copy("xbx/v2/qcd/eval/DONE")
    jetclass(s)
    print("SAMPLES STAGED")


def jetclass(s: Stage) -> None:
    """The first events of the 20 JetClass test files the fine-tuning cells score (the first two of each class)."""
    import uproot
    b = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py")
    for c in b.JC1_CLASSES:
        for f in sorted((DATA / "JetClass/Pythia/test_20M").glob(f"{c}_*.root"))[:2]:
            p = s.dst(f"JetClass/Pythia/test_20M/{f.name}")
            if p.exists():
                continue
            t = uproot.open(f)["tree"]
            a = t.arrays(entry_stop=N_ROOT, library="ak")
            tmp = p.with_name("tmp." + p.name)
            with uproot.recreate(tmp) as out:
                out["tree"] = {k: a[k] for k in a.fields}
            os.replace(tmp, p)
    print("JETCLASS TEST FILES STAGED", flush=True)


def jc1(s: Stage) -> None:
    """For the mean-token probe on JetClass: the validation file's first rows, and the 188-class run's stored labels of the
    validation and test jets kept (jetclass: the first N_ROOT events of each test file)."""
    rows = _load("ssl_jc1_control", "experiments/EVAL/ssl_jc1_control.py").test_rows
    s.head("finetune/jc1/val.parquet", N_SMALL)
    for split in ("val", "test"):
        rel = f"results/eval/v2_linprobe/mtx-l188-s1/jc1/{split}/best70/label188.npy"
        y = np.load(DATA / rel)
        s.npy(rel, y[:N_SMALL] if split == "val" else y[rows(y.size, 20 * N_ROOT)])


def supervised(s: Stage) -> None:
    ev = "results/eval"
    rp = _load("roc_points", "experiments/FT/roc_points.py")
    b = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py")
    y0 = np.load(DATA / f"{ev}/v2_linprobe_bal/mtx-l188-s1/jc2bal/test/best70/label188.npy")[:N_TEST]
    acc = lambda z: float((z.argmax(1) == y0.astype(np.int64)).mean())      # noqa: E731
    bbcc = np.load(DATA / "finetune/jc2_bal/pairs_bbcc_index.npz")["test_rows"][:N_BBCC_TEST]
    for pooled, models, tree, probs, fits, feat in ((True, POOLED, "v2_pooled_bal", "fits_probs", "fits", "pooled.npy"),
                                                     (False, CLASS_TOKEN, "v2_linprobe_bal", "fits_v5_probs", "fits_v5", "features.npy")):
        for m in models:
            fit = f"{ev}/{tree}/{fits}/{m}.json"
            if (s.root / fit).exists():
                continue
            z, _y, _src = rp.probe_logits188(m, "best70", pooled=pooled)          # refuses scores that are not the fit's
            d = f"{ev}/{tree}/{m}/jc2bal/test/best70"
            for f in (feat, "label188.npy"):
                s.npy(f"{d}/{f}", np.load(DATA / d / f, mmap_mode="r")[:N_TEST])
            q = np.load(DATA / f"{ev}/{tree}/{probs}/{m}/best70/jc2bal_N1000000.npz")
            s.npz(f"{ev}/{tree}/{probs}/{m}/best70/jc2bal_N1000000.npz",
                  {k: q[k][:N_TEST] if k in ("rows", "y", "p") else q[k] for k in q.files})
            if pooled:
                q = np.load(DATA / f"{ev}/{tree}/{probs}/{m}/best70/jc2bal_pairs_bb_vs_cc.npz")
                keep = np.isin(q["rows"], bbcc)
                s.npz(f"{ev}/{tree}/{probs}/{m}/best70/jc2bal_pairs_bb_vs_cc.npz",
                      {k: q[k][keep] if k in ("rows", "y", "s") else q[k] for k in q.files})
            doc = json.loads((DATA / fit).read_text())
            doc["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"] = acc(z[:N_TEST])
            doc["rehearsal"] = f"accuracy on the first {N_TEST} test jets"
            s.write(fit, json.dumps(doc, indent=1))
            print(fit, flush=True)
    s.npy(f"{ev}/v2_linprobe_bal/mtx-l188-s1/jc2bal/test/best70/label188.npy", y0)
    for m in ATTN:
        d = f"{ev}/v2_attn/{m}"
        if (s.root / d / "metrics.json").exists():
            continue
        q = np.load(DATA / d / "test_logits.npz")
        a = {k: q[k][:N_TEST] for k in q.files}
        s.npz(f"{d}/test_logits.npz", a)
        s.copy(f"{d}/probe.pt")
        doc = json.loads((DATA / d / "metrics.json").read_text())
        doc.update(n_test=N_TEST, test_accuracy=acc(a["logits"]), rehearsal=f"the first {N_TEST} test jets",
                   test_label188_sha256=hashlib.sha256(a["y"].astype(np.int16).tobytes()).hexdigest())
        s.write(f"{d}/metrics.json", json.dumps(doc, indent=1))
        print(d, flush=True)
    fixed = json.loads((DATA / "results/ft_v2/fixed/fixed_metrics.json").read_text())
    for m, cell in b.paper_cells("jc2b", 1_000_000).items():
        if m not in POOLED and not m.startswith("scratch-"):
            continue
        rel = str(pathlib.Path(cell).relative_to(DATA))
        z = np.load(DATA / rel / "features/logits.npy", mmap_mode="r")[:N_TEST]
        s.npy(f"{rel}/features/logits.npy", np.asarray(z))
        s.npy(f"{rel}/features/label188.npy", np.load(DATA / rel / "features/label188.npy", mmap_mode="r")[:N_TEST])
        for f in ("ft_manifest.json", "early_stop.json", "init_checkpoint.json", "train.log", "DONE"):
            if (DATA / rel / f).exists():
                s.copy(f"{rel}/{f}")
        fixed["cells"][rel[rel.index("leg_"):]]["accuracy"] = acc(z)
        print(rel, flush=True)
    fixed["rehearsal"] = f"JetClass-II accuracies at 1e6 on the first {N_TEST} test jets"
    s.write("results/ft_v2/fixed/fixed_metrics.json", json.dumps(fixed))
    print("SUPERVISED OUTPUTS STAGED")


def pick(row: np.ndarray, side: np.ndarray, runs: list, first: int, plain: int) -> np.ndarray:
    """The rows taken of one pair: the signal jets below row `first`, the first `plain` background jets, and every background
    jet that one of runs' scores passes at 80% signal efficiency. A plain sample this small leaves some runs without a
    passing jet, which large_pair_rejection.py refuses."""
    s, b = (side == 1) & (row < first), side == 0
    take = b & (np.cumsum(b) <= plain)
    for x in runs:
        take |= b & (x >= np.sort(x[s])[::-1][int(np.ceil(0.8 * s.sum())) - 1])
    return row[s | take]


def large(s: Stage) -> None:
    rj, st = _load("large_pair_rejection", "experiments/EVAL/large_pair_rejection.py"), _load("stage_bbcc_pairs", "experiments/EVAL/stage_bbcc_pairs.py")
    bal, src, to = DATA / "finetune/jc2_bal", DATA / "results/eval/large_pairs", "large_b"
    held, rows = {}, {}
    for pair in rj.PAIRS:
        for kind, runs in (("frozen", [m for k, v in rj.SETS.items() if k != "scratch" for m in v]), ("ft", [m for v in rj.SETS.values() for m in v])):
            for m in runs:
                with np.load(src / f"{kind}__{m}__{pair}.npz") as z:
                    held[pair, f"{kind}__{m}"] = {k: z[k] for k in z.files}
        got = [a for (p, _), a in held.items() if p == pair]
        if any(not np.array_equal(a["row"], got[0]["row"]) for a in got):
            raise SystemExit(f"FATAL: {pair}: two networks scored other jets")
        rows[pair] = pick(got[0]["row"], got[0]["side"], [a[k].astype(np.float64) for a in got for k in ("linear", "attentive", "fine-tuned") if k in a],
                          N_LARGE, N_PLAIN)
    every = np.unique(np.concatenate(list(rows.values())))
    st.subset([bal / p for p in st.TEST_PARTS], every, s.dst(f"{to}/{st.TEST_PARTS[0]}"))      # its row i is row every[i] of the pairs' files
    index = {}
    for (pair, name), a in held.items():
        keep = np.isin(a["row"], rows[pair])
        a = {k: v[keep] for k, v in a.items()}
        a["row"] = np.searchsorted(every, a["row"])
        s.npz(f"{to}/scores/{name}__{pair}.npz", a)
        index |= {f"test/{pair}/{side}": a["row"][a["side"] == v] for side, v in (("signal", 1), ("background", 0))}
    s.npz(f"{to}/pairs_index.npz", index)
    print("LARGE SAMPLES STAGED", {k: int(v.size) for k, v in index.items()})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=pathlib.Path)
    ap.add_argument("parts", nargs="+", choices=("runs", "samples", "supervised", "large", "untrained", "jc1"))
    a = ap.parse_args(argv)
    if "ssl_proof" not in str(a.root) or a.root.resolve() == DATA:
        raise SystemExit(f"FATAL: --root {a.root} is not a rehearsal folder")
    s = Stage(a.root)
    for p in a.parts:
        t = time.time()
        {"runs": runs, "samples": samples, "supervised": supervised, "large": large, "jc1": jc1, "untrained": lambda s: runs(s, CONTROLS[1])}[p](s)
        print(f"STAGE {p} COMPLETE {time.time() - t:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
