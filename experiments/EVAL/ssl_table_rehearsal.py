#!/usr/bin/env python3
"""The last three steps of the self-supervised evaluation (docs/ops/ssl_tables_wiring_1221.txt section 6, steps 14-16) on
the rehearsal's products: the pull, the merge into a scratch checkout's data/v2 and the table build with v2_ssl.SHOW on.

    python3 experiments/EVAL/ssl_table_rehearsal.py pull --tree <checkout> --out /data/pull
    python3 experiments/EVAL/ssl_table_rehearsal.py build --tree <checkout> --out /data/pull

pull runs <checkout>'s experiments/FIGS/pull_mlst_data.py as the pod does (from stdin) and keeps the archive. build
 1. merges the self-supervised files of the archive into the checkout, index.json = {**old, **new} (the small samples' files of
    the supervised models stay out: the checkout's own are the paper's);
 2. builds the tables with SHOW off, as after a pull whose switch nobody turned;
 3. turns SHOW on and calls v2_ssl.check: it must refuse the rehearsal's products, which are on other jets than the label sets';
 4. gives the self-supervised files, and only them, the label sets' identity fields (jets, counts, recipe), prints each one, and
    builds again; a row of every table and the macros are printed beside the values read from the products.
The checkout is a scratch one in the pod. Its numbers are those of networks after three to ten epochs: they go nowhere."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tarfile

LABELS = "/data/results/eval/{}/jc2{}/test/best70/label188.npy"
OURS = re.compile(r"(budget/(ssl_metrics|ft_attempts_ssl)|(linprobe/pooled|meantoken/jc1|attn|curves_v2/pairs188_(pooled|attn|ft_ssl)|xbx_ssl_v5/xb[bs]"
                  r"|compute)/mtx-mpmcfm-s\d|bootstrap_ssl/\w+)\.json")
DATA = "experiments/FIGS/data/v2"
LARGE = pathlib.Path("/data/results/eval/large_pairs")
PER_RUN = ("linprobe/pooled", "attn", "curves_v2/pairs188_pooled", "curves_v2/pairs188_attn", "curves_v2/pairs188_ft_ssl", "xbx_ssl_v5/xbb",
           "xbx_ssl_v5/xbs")


def pull(tree: pathlib.Path, out: pathlib.Path) -> None:
    import numpy as np
    want = pathlib.Path(LABELS.format("v2_linprobe/mtx-l188-s1", ""))
    if not want.exists():       # the archive's class counts read it; the staged class-balanced labels stand in
        want.parent.mkdir(parents=True, exist_ok=True)
        np.save(want, np.load(LABELS.format("v2_linprobe_bal/mtx-l188-s1", "bal")))
    out.mkdir(parents=True, exist_ok=True)
    with open(tree / "experiments/FIGS/pull_mlst_data.py") as script, open(out / "v2.tgz", "wb") as f:
        subprocess.run([sys.executable, "-"], stdin=script, stdout=f, check=True)
    with tarfile.open(out / "v2.tgz") as t:
        names = sorted(n for n in t.getnames())
    ours = [n for n in names if OURS.fullmatch(n)]
    print(f"PULLED {len(names)} files, {len(ours)} of the self-supervised runs")
    print("\n".join(ours))


def merge(tree: pathlib.Path, out: pathlib.Path) -> None:
    d = tree / DATA
    index = json.loads((d / "index.json").read_text())
    with tarfile.open(out / "v2.tgz") as t:
        new = json.loads(t.extractfile("index.json").read())
        for n in (n for n in t.getnames() if OURS.fullmatch(n)):
            b = t.extractfile(n).read()
            if hashlib.sha256(b).hexdigest() != new[n]:
                raise SystemExit(f"FATAL: {n} is not the file its index lists")
            (d / n).parent.mkdir(parents=True, exist_ok=True)
            (d / n).write_bytes(b)
            index[n] = new[n]
    for n in ("rejection_ssl.json", "jets_ssl.json"):        # copied by hand, as the wiring note says: no pull takes them
        b = (LARGE / n).read_bytes()
        (d / "large_pairs" / n).write_bytes(b)
        index[f"large_pairs/{n}"] = hashlib.sha256(b).hexdigest()
    (d / "index.json").write_text(json.dumps(dict(sorted(index.items())), indent=1) + "\n")


def tables(tree: pathlib.Path, log: pathlib.Path) -> dict:
    r = subprocess.run([sys.executable, "experiments/FIGS/mlst_v2_tables.py"], cwd=tree, capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    done = "V2 TABLES COMPLETE" in r.stdout
    print(f"BUILD {log.name} rc={r.returncode} complete={done}", flush=True)
    if r.returncode or not done:
        print((r.stdout + r.stderr)[-3000:])
        raise SystemExit(f"FATAL: the table build stopped ({log})")
    print("\n".join(ln for ln in r.stdout.splitlines() if "self-supervised" in ln))
    return {p.name: p.read_text() for p in sorted((tree / "paper/journal/v2/tables").iterdir()) if p.is_file()}


def refusal(tree: pathlib.Path) -> str:
    """What v2_ssl.shown stops with, '' if it does not."""
    r = subprocess.run([sys.executable, "-c", "import sys, pathlib; sys.path.insert(0, 'experiments/FIGS'); import v2_ssl; "
                        f"print(v2_ssl.shown(pathlib.Path('.'), pathlib.Path('{DATA}')))"], cwd=tree, capture_output=True, text=True)
    return "" if r.returncode == 0 else r.stderr.strip()


def same_identity(tree: pathlib.Path, runs: list) -> None:
    """The label sets' identity fields into the self-supervised files, each change printed."""
    sys.path.insert(0, str(tree / "experiments/FIGS"))
    import v2_ssl as S
    d = tree / DATA
    index = json.loads((d / "index.json").read_text())
    read = lambda rel: json.loads((d / rel).read_text())      # noqa: E731

    def put(rel: str, doc: dict, pairs: list) -> None:
        for where, key, value in pairs:
            if where.get(key) != value:
                show = lambda v: (json.dumps(v)[:60])      # noqa: E731
                print(f"  {rel} {key}: {show(where.get(key))} -> {show(value)}")
                where[key] = value
        b = (json.dumps(doc) + "\n").encode()
        (d / rel).write_bytes(b)
        index[rel] = hashlib.sha256(b).hexdigest()

    for f, ref in S.BOOTS.items():
        doc = read(f"{S.BOOT}/{f}")
        put(f"{S.BOOT}/{f}", doc, [(doc, "jets_sha256", read(ref)["jets_sha256"])])
    ref = read(f"{S.ATTN}/mtx-l188-s1.json")
    curve = read("curves_v2/pairs188_probe_rwc/mtx-l188-s1.json")["curves"]
    for m in runs:
        doc = read(f"{S.ATTN}/{m}.json")
        put(f"{S.ATTN}/{m}.json", doc, [(doc, k, ref[k]) for k in ("n_read", "recipe", "test_label188_sha256")])
        for rel in S.CURVES:
            doc = read(f"{rel}/{m}.json")
            put(f"{rel}/{m}.json", doc, [(c, "label_sha256", curve[p]["label_sha256"]) for p, c in doc["curves"].items() if p in curve])
        for s in S.SIGNALS:
            r, doc = read(f"xbx_v5/{s}/mtx-l188-s1.json"), read(f"{S.XBX}/{s}/{m}.json")
            a, b = r["signals"][s], doc["signals"][s]
            put(f"{S.XBX}/{s}/{m}.json", doc,
                [(doc, k, r[k]) for k in ("window", "mx", "grid", "linear_only")]
                + [(b, k, a[k]) for k in ("n_train_per_class", "n_val", "n_sig_in_window", "n_qcd_in_window", "eps_b_star")]
                + [(b["linear"], k, a["linear"][k]) for k in ("n_s", "n_b")])
    want = {k.split("/")[0]: c for k, c in read("budget/fixed_metrics.json")["cells"].items()}
    doc = read(S.SSL_FT)
    put(S.SSL_FT, doc, [(c, f, want[k.split("/")[0]].get(f)) for k, c in doc["cells"].items() for f in ("n_jets", "label188_sha256")
                        if f in c or f in want[k.split("/")[0]]])
    # the bootstraps' differences: the label sets' side is scored on the small sample there, the tables' on the full one
    attn = S.attn_accuracy(d)
    ft = {f"mtx-{k.split('/')[1]}": c["accuracy"] for rel in ("budget/fixed_metrics.json", S.SSL_FT) for k, c in read(rel)["cells"].items()
          if k.startswith("leg_jc2b/") and k.endswith("/N1000000/s1")}
    for w, acc in (("attn", attn), ("ft", ft)):
        rel = f"{S.BOOT}/{w}_jc2bal_N1000000.json"
        doc, side = read(rel), lambda ms: sum(acc[m] for m in ms) / len(ms)      # noqa: E731
        put(rel, doc, [(e["accuracy"], "delta", side(e["a"]) - side(e["b"])) for e in doc["diffs"].values()
                       if "accuracy" in e and {*e["a"], *e["b"]} <= set(acc)])
    # the large samples: the label sets' own records and jets, this model's rejections at their number of background jets
    ref, sup, doc, own = (read(f) for f in ("large_pairs/jets.json", "large_pairs/rejection.json", S.BIG, S.BIG_JETS))
    put(S.BIG_JETS, own, [(own, p, j) for p, j in ref.items()])
    changes = []
    for p, j in ref.items():
        for r in ("attentive", "fine-tuned"):
            cell, mean = doc[p][r]["0.9"], lambda v: sum(v) / len(v)      # noqa: E731
            ssl = cell["sets"]["ssl"]
            rej = [j["background"] / n for n in ssl["passing"]]
            changes += [(ssl, "rejection", rej), (ssl, "mean", mean(rej))]
            changes += [(cell["sets"], k, sup[p][r]["0.9"]["sets"][k]) for k in ("17", "188")]
            m = {"ssl": mean(rej), **{k: sup[p][r]["0.9"]["sets"][k]["mean"] for k in ("17", "188")}}
            changes += [(cell["ratios"][q], "difference", m[q.split("/")[0]] - m[q.split("/")[1]]) for q in ("ssl/17", "188/ssl")]
            changes += [(cell["ratios"][q], "ratio", m[q.split("/")[0]] / m[q.split("/")[1]]) for q in ("ssl/17", "188/ssl")]
    put(S.BIG, doc, changes)
    (d / "index.json").write_text(json.dumps(dict(sorted(index.items())), indent=1) + "\n")


def expected(tree: pathlib.Path, runs: list) -> None:
    """The values the printed cells must hold, read from the products."""
    import numpy as np
    d = tree / DATA
    read = lambda rel: json.loads((d / rel).read_text())      # noqa: E731
    ms = lambda v: f"{np.mean(v):.4f} +- {np.std(v, ddof=1):.4f}"      # noqa: E731
    print("PRODUCT attentive accuracy %", ms([100 * read(f"attn/{m}.json")["test_accuracy"] for m in runs]))
    print("PRODUCT mean-token accuracy %", ms([100 * read(f"linprobe/pooled/{m}.json")["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"] for m in runs]))
    for s in ("xbb", "xbs"):
        print(f"PRODUCT {s} efficiency %", ms([100 * read(f"xbx_ssl_v5/{s}/{m}.json")["signals"][s]["linear"]["eps_s_at_star"] for m in runs]))
    b = read("bootstrap_ssl/pooled_jc2bal_pairs_bb_vs_cc.json")["models"]
    print("PRODUCT bb against cc rejection at 90%", ms([b[m]["r90"]["value"] for m in runs]))
    cells = read("budget/ssl_metrics.json")["cells"]
    for k in sorted({(c.split("/")[0], c.split("/")[2]) for c in cells}, key=str):
        v = [cells[f"{k[0]}/{m.removeprefix('mtx-')}/{k[1]}/s1"] for m in runs]
        for f in ("accuracy", "r30"):
            if all(isinstance(c.get(f), (int, float)) for c in v):
                print(f"PRODUCT fine-tuned {k[0]} {k[1]} {f}", ms([c[f] * (100 if f == "accuracy" else 1) for c in v]))


def build(tree: pathlib.Path, out: pathlib.Path) -> None:
    runs = [ln for ln in (tree / "configs/arms/v2_ssl_runs.txt").read_text().split("\n") if ln.startswith("mtx-")]
    merge(tree, out)
    off = tables(tree, out / "build_show_off.txt")
    f = tree / "experiments/FIGS/v2_ssl.py"
    text = f.read_text()
    if text.count("\nSHOW = False\n") != 1:
        raise SystemExit("FATAL: v2_ssl.py has no single SHOW = False")
    f.write_text(text.replace("\nSHOW = False\n", "\nSHOW = True\n"))
    lack = sorted(f"{p}/{m}.json" for m in runs for p in PER_RUN if not (tree / DATA / p / f"{m}.json").exists())
    if lack:
        raise SystemExit(f"FATAL: the pull holds no {lack}: run the earlier groups first")
    why = refusal(tree)
    print("REFUSED on the small samples' jets:" if why else "FATAL: products on other jets were accepted", why[-6000:], sep="\n")
    if not why:
        raise SystemExit(1)
    print("IDENTITY FIELDS SET, self-supervised files only:")
    same_identity(tree, runs)
    if why := refusal(tree):
        raise SystemExit(f"FATAL: still refused:\n{why[-6000:]}")
    on = tables(tree, out / "build_show_on.txt")
    (out / "tables_on").mkdir(exist_ok=True)
    for n, t in on.items():
        (out / "tables_on" / n).write_text(t)
        a, b = off.get(n, "").splitlines(), t.splitlines()
        gone = [x for x in a if x not in b]
        new = [x for x in b if x not in a]
        if gone or new:
            print(f"TABLE {n}: {len(new)} lines new, {len(gone)} gone or changed")
            print("\n".join([f"  + {x[:400]}" for x in new[:60]] + [f"  - {x[:400]}" for x in gone[:20]]))
    expected(tree, runs)
    print("TABLE REHEARSAL COMPLETE")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("pull", "build"))
    ap.add_argument("--tree", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    if not pathlib.Path("/data/stage_runs.json").exists():
        raise SystemExit("FATAL: /data is not the rehearsal's folder")
    {"pull": pull, "build": build}[a.what](a.tree.resolve(), a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
