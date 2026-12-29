"""TEST NUMBERS of the self-supervised model, to look at the paper's layout and text before the real ones exist.

    python3 experiments/FIGS/ssl_test_numbers.py level                  # accuracy and X->bb efficiency level with 17 classes
    python3 experiments/FIGS/ssl_test_numbers.py above,below            # accuracy above, efficiency below
    python3 experiments/FIGS/ssl_test_numbers.py level,above,full,full  # the attentive probe's two cases, then fine-tuning's
    python3 experiments/FIGS/ssl_test_numbers.py below --resonance  # and the present resonance study complete

Run by scripts/build_render_job.py --checkpoint --ssl-test-numbers CASE, in the render pod's clone only: it writes every
file v2_ssl.shown() asks for from the supervised runs' files with altered numbers (each file says so under MARK), turns
v2_ssl.SHOW on, settles the fine-tuning rates and prints TEST NUMBERS on every page of the clone's checkpoint.tex.
It stops outside the render pod and when any real product of the model is there."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/FIGS"))
import v2_rev38 as V38  # noqa: E402
import v2_sizes as SZ  # noqa: E402
import v2_ssl as SS  # noqa: E402
import xbx_data as XD  # noqa: E402
import xbx_test_numbers as XT  # noqa: E402

MARK, POD, POD_ENV = SS.TEST_MARK, pathlib.Path("/workspace/repo"), "SSL_TEST_NUMBERS"
ARM = {"17": "R16_Q1", "188": "L188"}
JITTER = 0.02                       # the runs' spread, as a share of the difference between 188 and 17 classes
BOOT_ACC, BOOT_EFF = 0.0005, 0.2    # the test sample's SD of a difference: accuracy (fraction), efficiency (points)
# TEST NUMBERS on every page, outside the text block; the shipout hook leaves the layout as it is
WATERMARK = r"""\AddToHook{shipout/foreground}{%
  \put(0.5\paperwidth,-1.3cm){\makebox(0,0){\textcolor{red}{\sffamily\bfseries\LARGE TEST NUMBERS}}}%
  \put(0.5\paperwidth,\dimexpr1.1cm-\paperheight\relax){\makebox(0,0){\textcolor{red}{\sffamily\bfseries\Large TEST NUMBERS}}}}
\AddToHook{shipout/background}{%
  \put(0.5\paperwidth,-0.5\paperheight){\makebox(0,0){\rotatebox{55}{\textcolor{red!15}{\sffamily\bfseries
    \fontsize{80}{80}\selectfont TEST NUMBERS}}}}}
"""


def cases(arg: str) -> dict:
    """{(read-out, quantity): case} of CASE[,CASE[,CASE,CASE]]."""
    c = arg.split(",")
    if len(c) not in (1, 2, 4) or set(c) - set(SS.CASES):
        raise SystemExit(f"FATAL: {arg!r}: one, two or four of {', '.join(SS.CASES)}")
    c = c * (4 // len(c))
    return dict(zip((("Attn", "Acc"), ("Attn", "Bb"), ("Ft", "Acc"), ("Ft", "Bb")), c))


def in_render_pod() -> bool:
    return REPO == POD and bool(os.environ.get("KUBERNETES_SERVICE_HOST")) and os.environ.get(POD_ENV) == "1"


def no_real_product(data: pathlib.Path) -> None:
    runs = SS.ssl_runs(REPO)
    there = [p for p in [*(p for m in runs for p in SS.products(data, m)), data / SS.SSL_FT, data / SS.BOOT, data / SS.BIG] if p.exists()]
    if there:
        raise SystemExit(f"FATAL: products of the self-supervised model are there already: {there[:3]}")


def share(case: str, coarse, full, test: float) -> float:
    """Where the test runs lie between the 17-class (0) and the 188-class model (1); above: as far from both, in
    units of the uncertainties."""
    if case != "above":
        return {"below": -1.5, "level": 0.0, "full": 0.98}[case]
    a, b = (float(np.hypot(np.std(v, ddof=1), test)) for v in (coarse, full))
    return a / (a + b)


def write(data: pathlib.Path, got: dict, want: dict, builder) -> list:
    """Every product of the three runs under data, from the supervised runs' files; the paths written."""
    R, per = got["R"], got["summary"][3]
    runs = R._pooled(got["summary"][4])
    ms, new = {k: list(runs[a]) for k, a in ARM.items()}, []
    read = lambda rel: json.loads((data / rel).read_text())      # noqa: E731

    def put(rel: str, doc: dict) -> None:
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({MARK: "not a result: supervised numbers altered to test the layout", **doc}))
        new.append(p)

    def runs3(s: float, get) -> list:
        """Three runs' values at the share s between the means of get(run) over the 17- and the 188-class runs."""
        c, f = (np.mean([get(m) for m in ms[k]]) for k in ("17", "188"))
        return [float(c + (s + JITTER * j) * (f - c)) for j in (-1, 0, 1)]

    eff = lambda rel, pair: lambda m: read(f"{rel}/{m}.json")["curves"][pair][SS.EFF_KEY]      # noqa: E731
    attn = SS.attn_accuracy(data)
    ft = lambda key, n, met: lambda m: R._ft(per, key, m, n, met)      # noqa: E731
    sizes = SZ.Sizes(R, per, runs)

    def ft_accuracy(t: str, n: int):
        recs = {**sizes.records(t, n, ARM["17"]), **sizes.records(t, n, ARM["188"])}
        return lambda m: recs[m]["accuracy"]

    sup = {"Attn": SS.EFF_DIRS["Attn"][1], "Ft": SS.EFF_DIRS["Ft"][1]}
    both = lambda get: ([get(m) for m in ms["17"]], [get(m) for m in ms["188"]])      # noqa: E731
    at = {("Attn", "Acc"): share(want["Attn", "Acc"], *both(attn.get), BOOT_ACC),
          ("Ft", "Acc"): share(want["Ft", "Acc"], *both(ft_accuracy("jc2b", 1_000_000)), BOOT_ACC)}
    for w, d in sup.items():
        at[w, "Bb"] = share(want[w, "Bb"], *both(eff(d, SS.BB)), BOOT_EFF / 100)

    ssl = SS.ssl_runs(REPO)
    pool = runs3(at["Attn", "Acc"], lambda m: read(f"merged_accuracy/mean_token__{m}.json")["188 classes"] / 100)
    probe = runs3(at["Attn", "Acc"], attn.get)
    curves = dict(zip(SS.CURVES, (("Attn", "curves_v2/pairs188_probe_rwc"), ("Attn", sup["Attn"]), ("Ft", sup["Ft"]))))
    xbx = XD.path(data, "xbx_v5").relative_to(data)
    res = {s: runs3(at["Attn", "Bb"], lambda m, s=s: read(f"{xbx}/{s}/{m}.json")["signals"][s]["linear"]["eps_s_at_star"])
           for s in SS.SIGNALS}
    for k, m in enumerate(ssl):
        sha, twin = f"test-{k + 1}", ms["17"][k]
        put(f"{SS.SSL_POOLED}/{m}.json", {"model": m, "checkpoint_sha256": sha,
                                          "cells": {"best70": {"jc2bal": {"1000000": {"accuracy": pool[k], "accuracy_stored": pool[k]}}}}})
        put(f"{SS.ATTN}/{m}.json", {**read(f"{SS.ATTN}/{twin}.json"), "model": m, "run_dir": f"test/{m}",
                                    "checkpoint_sha256": sha, "test_accuracy": probe[k], "test_accuracy_stored": probe[k]})
        for d, (w, src) in curves.items():
            doc = read(f"{src}/{twin}.json")
            for pair, _ in V38.PAIRS:
                doc["curves"][pair][SS.EFF_KEY] = min(runs3(at[w, "Bb"], eff(src, pair))[k], 1.0)
            put(f"{d}/{m}.json", {**doc, "model": m, "family": SS.FAMILIES[d]})
        for s in SS.SIGNALS:
            doc = read(f"{xbx}/{s}/{ms['188'][0]}.json")
            doc["signals"][s].pop("head", None)
            doc["signals"][s]["linear"]["eps_s_at_star"] = res[s][k]
            put(f"{XD.path(data, SS.XBX).relative_to(data)}/{s}/{m}.json", {**doc, "model": m, "checkpoint_sha256": sha, "readout": "pooled (test)"})

    # the fine-tuning read-out: every cell of the builder, its recipe, the label sets' test jets
    fixed = {k.split("/")[0]: c for k, c in read("budget/fixed_metrics.json")["cells"].items()}
    row = {f"{builder.TASKS[c['task']][4]}/{c['init']}/N{c['n']}/s1": c for c in builder.ssl_row_cells(with_search=True)}
    cells, s = {}, at["Ft", "Acc"]
    for key, folder in builder.ssl_readout_cells().items():
        tree, init, size, _ = key.split("/")
        c, k, n = row.get(key), int(init[-1]) - 1, int(size[1:])
        task = {"leg_top": "top", "leg_qg": "qg"}.get(tree)
        acc = ft(task, n, "accuracy") if task else ft_accuracy(c["task"], n)
        if not task and s < 0:      # below 17 classes at every size: half way from training from scratch
            low = np.mean([r["accuracy"] for r in sizes.records(c["task"], n, "SCRATCH").values()])
            top, full = (np.mean([acc(m) for m in ms[a]]) for a in ("17", "188"))
            values = [float((low + top) / 2 + JITTER * j * (full - top)) for j in (-1, 0, 1)]
        else:
            values = runs3(s, acc)
        recipe = {"lr": c["lr"], "max_epochs": str(c["epochs"]), "steps_per_epoch": str(c["spe"] // builder.BATCH),
                  "subset": f"test/train_N{n}_s1.parquet"} if c else {"lr": "1e-4"}
        cells[key] = {"accuracy": values[k], "dir": folder,
                      **{f: fixed[tree][f] for f in ("n_jets", "label188_sha256") if f in fixed[tree]},
                      "recipe": {**recipe, "head_lr_mult": str(SS.HEAD_LR / float(recipe["lr"]))},
                      "init_checkpoint": {"run_dir": f"test/{ssl[k]}", "metric": "-val.loss", "sha256": f"test-{k + 1}"}}
        if task:
            cells[key]["r30"] = runs3(s, ft(task, n, "r30"))[k]
        if task == "qg":
            cells[key]["herwig"] = {"accuracy": runs3(s, ft("qg_herwig", n, "accuracy"))[k]}
    put(SS.SSL_FT, {"cells": cells, "missing": [], "root": builder.SSL_ROOT})

    # the bootstraps: the values above and the differences to the label sets
    value = {"pooled": (pool, None), "attn": (probe, attn.get), "ft": (
        [cells[f"leg_jc2b/{m.removeprefix('mtx-')}/N1000000/s1"]["accuracy"] for m in ssl], ft_accuracy("jc2b", 1_000_000))}
    for f, ref in SS.BOOTS.items():
        v, get = value[f.split("_")[0]]
        doc = {"jets_sha256": read(ref)["jets_sha256"], "models": {
            m: {"r90": {"value": 100.0 + 10 * k}} if f == SS.BOOT_PAIRS else {"accuracy": {"value": v[k]}}
            for k, m in enumerate(ssl)}}
        if f != SS.BOOT_PAIRS and get:
            doc["diffs"] = {f"ssl-{a}": {"a": ssl, "b": ms[a], "accuracy": {
                "delta": float(np.mean(v) - np.mean([get(m) for m in ms[a]])), "boot_sd": BOOT_ACC}} for a in ARM}
        put(f"{SS.BOOT}/{f}", doc)
    put(SS.EFF_BOOT, {w: {SS.BB: {"differences": {f"SSL-{arm}": {
        "mean": 100 * float(np.mean([eff(SS.EFF_DIRS[w][0], SS.BB)(m) for m in ssl]) - np.mean([eff(d, SS.BB)(m) for m in ms[a]])),
        "sd_test": BOOT_EFF} for a, arm in ARM.items()}}} for w, d in sup.items()})

    # the large pair samples, in the case of the efficiency at 1%: between the 17- and the 188-class model, below 17
    # classes half as far on a log scale; the test terms as if the samples were independent
    ref = {p: d for p, d in read("large_pairs/rejection.json").items() if isinstance(d, dict)}
    jets = read("large_pairs/jets.json")
    big = {p: {} for p in ref}
    for p, d in ref.items():
        for w, r in (("Attn", "attentive"), ("Ft", "fine-tuned")):
            sets = {k: d[r]["0.9"]["sets"][k] for k in ("17", "188")}
            c, f = (sets[k]["mean"] for k in ("17", "188"))
            s = share(want[w, "Bb"], sets["17"]["rejection"], sets["188"]["rejection"], max(x["test"] for x in sets.values()))
            mid = c + s * (f - c) if s >= 0 else c * (f / c) ** (s / 2)
            n = [round(jets[p]["background"] / (mid * (1 + JITTER * j))) for j in (-1, 0, 1)]
            rej = [jets[p]["background"] / k for k in n]
            sets["ssl"] = {"runs": 3, "passing": n, "rejection": rej, "mean": float(np.mean(rej)),
                           "sd": float(np.std(rej, ddof=1)), "test": float(np.mean(rej) / np.sqrt(np.mean(n)))}
            ratios = {}
            for a, b in (("ssl", "17"), ("188", "ssl")):
                x, y = sets[a], sets[b]
                q = x["mean"] / y["mean"]
                ratios[f"{a}/{b}"] = {
                    "ratio": q, "sd_of_means": q * float(np.hypot(*(z["sd"] / z["mean"] / np.sqrt(3) for z in (x, y)))),
                    "test": q * float(np.hypot(*(z["test"] / z["mean"] for z in (x, y)))),
                    "difference": x["mean"] - y["mean"], "test_difference": float(np.hypot(x["test"], y["test"]))}
            big[p][r] = {"0.9": {"sets": sets, "ratios": ratios}}
    put(SS.BIG, big)
    put(SS.BIG_JETS, {**jets, "networks": {f"{f}__{m}": f"test-{k + 1}" for f in ("frozen", "ft") for k, m in enumerate(ssl)}})

    # GPU hours: a 17-class run's epochs, and one attempt of three hours
    for k, m in enumerate(ssl):
        put(f"compute/{m}.json", read(f"compute/{ms['17'][k]}.json"))
    put(f"budget/{SS.ATTEMPTS}", {"root": "test", "cells": {f"ssl/leg_jc2b/{ssl[0].removeprefix('mtx-')}/N1000000/s1": [
        {"start": "2026-12-28T00:00:00Z", "end": "2026-12-28T03:00:00Z", "end_kind": "done", "gpu": "NVIDIA GeForce RTX 3090",
         "init": ssl[0].removeprefix("mtx-"), "pod": "test", "lr": "1e-4", "n_train": "1000000", "node": "test", "task": None}]}})

    # table C4 shows the model's row only beside the label sets' mean-token rows; until those are pulled, the class
    # token's numbers stand in for them
    for s in SS.SIGNALS:
        if not (XD.path(data, "meantoken/xbx") / s).exists():
            for m in [m for a in ("L188", "L162", "R42_Q1", "R16_Q1") for m in runs[a]] + [runs[a][0] for a in R.RAND]:
                put(f"meantoken/xbx/{s}/{m}.json", {**read(f"xbx_v5/{s}/{m}.json"), "readout": "pooled (test)"})
    return new


def _replace(path: pathlib.Path, a: str, b: str) -> None:
    s = path.read_text()
    if s.count(a) != 1:
        raise SystemExit(f"FATAL: {path}: {s.count(a)} times, not once: {a!r}")
    path.write_text(s.replace(a, b))


def patch(root: pathlib.Path) -> None:
    """The clone's switch on, its fine-tuning rates settled at the search's first ones, the words on every page."""
    if not SS.SHOW:
        _replace(root / "experiments/FIGS/v2_ssl.py", "\nSHOW = False\n", "\nSHOW = True\n")
    # the rows still open at the search's first rate, the settled ones as recorded
    _replace(root / "scripts/build_ft_budget_jobs.py", "\nSSL_REHEARSAL_ENV = ",
             "\nSSL_ROW_RATE = {**{k: v[0] for k, v in SSL_SEARCH_START.items()}, **SSL_ROW_RATE}\nSSL_NOT_READ = ()\nSSL_REHEARSAL_ENV = ")
    _replace(root / SS.CHECKPOINT, "\n\\usepackage[hidelinks]{hyperref}\n", "\n\\usepackage[hidelinks]{hyperref}\n" + WATERMARK)


def index(data: pathlib.Path, new: list) -> None:
    doc = json.loads((data / "index.json").read_text())
    doc.update({str(p.relative_to(data)): hashlib.sha256(p.read_bytes()).hexdigest() for p in new})
    (data / "index.json").write_text(json.dumps(doc, indent=1, sort_keys=True))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case", help="CASE[,CASE[,CASE,CASE]]: accuracy, X->bb efficiency; attentive probe, then fine-tuned")
    ap.add_argument("--resonance", action="store_true", help="test numbers of the present resonance study too (xbx_test_numbers.py)")
    a = ap.parse_args()
    want = cases(a.case)
    if not in_render_pod():
        raise SystemExit(f"FATAL: test numbers are written only by the render job ({POD}, {POD_ENV}=1)")
    data = REPO / "experiments/FIGS/data/v2"
    no_real_product(data)
    new = XT.write(data) if a.resonance else []
    index(data, new)
    import mlst_v2_tables as V
    got = V.capture(REPO)
    patch(REPO)
    new += write(data, got, want, SZ.builder())
    index(data, new)
    print(f"SSL TEST NUMBERS: {len(new)} files, {' '.join('/'.join((*k, v)) for k, v in want.items())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
