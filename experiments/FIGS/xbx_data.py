"""Which resonance study the paper prints (X->bb and X->bs against QCD jets).

  the first study   classifiers trained on three quarters of the 200 GeV samples and tested on the rest: xbx, xbx_v5,
                    meantoken/xbx, xbx_ssl_v5, xbx_scratch, xbx_scratch_training
  the present one   trained on the extended samples, tested on the whole 200 GeV samples (scripts/build_xbx_ext_jobs.py):
                    xbx_v3/class, pooled, ssl (<signal>/<model>.json), scratch (<signal>/s<k>.json), scratch_training,
                    staging.json; pulled by scripts/ops/pull_xbx_v3.py

One switch: every reader asks path() for its folder, and new() is true only when every product of the present study is
there. Until then each number is the first study's, then each is the present one's, never a mix. The self-supervised
runs' fits follow the same switch; they are pulled with the model's other results (v2_ssl.shown stops without them)."""
from __future__ import annotations

import json
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
SIGNALS, SCRATCH_SEEDS = ("xbb", "xbs"), (1, 2, 3)
ROOT = "xbx_v3"
STAGING, TRAINING = f"{ROOT}/staging.json", f"{ROOT}/scratch_training/curves.json"
NEW = {"xbx": f"{ROOT}/class", "xbx_v5": f"{ROOT}/class", "meantoken/xbx": f"{ROOT}/pooled", "xbx_ssl_v5": f"{ROOT}/ssl",
       "xbx_scratch": f"{ROOT}/scratch", "xbx_scratch_training": f"{ROOT}/scratch_training"}
INIT = ("init-s1", "init-s2", "init-s3")
MEAN_TOKEN = ("mtx-l188", "mtx-l162", "mtx-r42q1", "mtx-r16q1", "mtx-rand2p")      # beside the self-supervised model
# Sophon, App. B.3 (arXiv:2405.12972): the extended samples' resonance masses, uniform between these (GeV)
MASS_LO, MASS_HI = 15, 500
TEST_MARK, TEST_ENV = "TEST NUMBERS", "SSL_TEST_NUMBERS"        # xbx_test_numbers.py, ssl_test_numbers.POD_ENV


def _runs(name: str) -> list[str]:
    lines = (REPO / "configs/arms" / name).read_text().splitlines()
    return [ln.split()[0] for ln in lines if ln.strip() and not ln.startswith("#")]


def class_models() -> list[str]:
    """The paper's runs and the third flavor-boundary runs. The networks with random weights are evaluated on the mean particle token only."""
    return _runs("v2_paper_runs.txt") + _runs("v2_flav_runs.txt")


def pooled_models() -> list[str]:
    bases = lambda m: any(m.startswith(p) and not m.startswith(p + "mass") for p in MEAN_TOKEN)       # noqa: E731
    return [m for m in _runs("v2_paper_runs.txt") if bases(m)] + list(INIT)


def products() -> list[str]:
    """Every file of the present study the paper needs, the self-supervised runs' apart (ssl_products)."""
    return [f"{ROOT}/class/{s}/{m}.json" for s in SIGNALS for m in class_models()] + \
        [f"{ROOT}/pooled/{s}/{m}.json" for s in SIGNALS for m in pooled_models()] + \
        [f"{ROOT}/scratch/{s}/s{k}.json" for s in SIGNALS for k in SCRATCH_SEEDS] + [STAGING, TRAINING]


def ssl_products() -> list[str]:
    return [f"{ROOT}/ssl/{s}/{m}.json" for s in SIGNALS for m in _runs("v2_ssl_runs.txt")]


def missing(data: pathlib.Path) -> list[str]:
    return [p for p in products() if not (data / p).exists()]


def new(data: pathlib.Path) -> bool:
    """The switch: the present study is complete."""
    return not missing(data)


def path(data: pathlib.Path, folder: str) -> pathlib.Path:
    """The folder that holds the first study's `folder` in the study the paper prints."""
    return data / (NEW[folder] if new(data) else folder)


def status(data: pathlib.Path) -> str:
    """A line for the build log."""
    lack, ssl = missing(data), [p for p in ssl_products() if not (data / p).exists()]
    if lack:
        n = len(products())
        return "resonance study: the first one" + ("" if len(lack) == n else
                                                   f"; {n - len(lack)} of {n} products of the present one pulled, missing {lack[:6]}")
    return "resonance study: the present one, every model" + (f"; no fit of the self-supervised runs ({len(ssl)} files)" if ssl else "")


def check(data: pathlib.Path) -> None:
    """Every file of the present study is its model's, of one design and on one test sample; else the build stops."""
    if not new(data):
        return
    read = lambda rel: json.loads((data / rel).read_text())      # noqa: E731
    stage, bad = read(STAGING), []
    if TEST_MARK in stage and os.environ.get(TEST_ENV) != "1" and TEST_MARK not in (REPO / "paper/journal/v2/checkpoint.tex").read_text():
        raise SystemExit(f"FATAL: {TEST_MARK} of the resonance study in a paper that does not say so on its pages")
    for s in SIGNALS:
        ref, n = None, stage[s]["n_train_per_class"]
        for rel in [p for p in products() + ssl_products() if f"/{s}/" in p and (data / p).exists()]:
            d, name = read(rel), pathlib.Path(rel).stem
            if "/scratch/" in rel:
                got = (d["window"], d["n_s"], d["n_b"], d["training"]["n_train_per_class"], d["eps_b_star"])
            else:
                v = d["signals"][s]
                pooled = str(d.get("readout", "")).startswith("pooled")
                if d["model"] != name or pooled != ("/class/" not in rel):
                    bad.append(f"{rel}: {d['model']}, read-out {d.get('readout')}")
                heads = v.get("head") or []
                if ("/class/" in rel) != (len(heads) == 3):
                    bad.append(f"{rel}: {len(heads)} trainings of the classifier")
                got = (v["window"], v["n_sig_in_window"], v["n_qcd_in_window"], v["n_train_per_class"], v["eps_b_star"])
                if any((r["n_s"], r["n_b"]) != got[1:3] for r in [v["linear"], *heads]):
                    bad.append(f"{rel}: read-outs on different jets")
            ref = ref or got
            if got != ref or got[3] != n:
                bad.append(f"{rel}: window, test jets, training jets {got}, not {ref} with {n}")
        for m in pooled_models():
            if m in INIT:               # the running averages of their normalization are recomputed (app:probes)
                if (c := read(f"{ROOT}/pooled/{s}/{m}.json")["checkpoint"]) != "init_bn":
                    bad.append(f"{s} {m}: checkpoint {c}, not init_bn")
                continue
            a, b = (read(f"{ROOT}/{k}/{s}/{m}.json").get("checkpoint_sha256") for k in ("class", "pooled"))
            if a != b:
                bad.append(f"{s} {m}: the two tokens come from different networks")
    if bad:
        raise SystemExit("FATAL: resonance study:\n" + "\n".join(bad[:20]))


def macros(data: pathlib.Path) -> dict:
    """The sizes and masses the text of the present study quotes; VXbxNew is defined only then, and the text asks for it."""
    if not new(data):
        return {}
    st = json.loads((data / STAGING).read_text())
    num = lambda n: f"{n:,}".replace(",", "{,}")       # noqa: E731
    mil = lambda n: f"{n / 1e6:.4g}"                   # noqa: E731
    ns = {st[s]["n_train_per_class"] for s in SIGNALS}
    if len(ns) != 1:
        raise SystemExit(f"FATAL: resonance study: training jets a class differ between the signals, {ns}")
    n = ns.pop()
    pool = [st[s]["n_selected"] for s in SIGNALS]
    if len({f"{x / 1e6:.0f}" for x in pool}) != 1:
        raise SystemExit(f"FATAL: resonance study: the extended samples hold {pool} jets, the text gives one number")
    out = {"VXbxNew": "", "VXbxTrainMassLo": str(MASS_LO), "VXbxTrainMassHi": str(MASS_HI),
           "VXbxPoolMillion": f"{pool[0] / 1e6:.0f}", "VXbxNTrainMillion": mil(n), "VXbxTwoNTrainMillion": mil(2 * n),
           "VXbxNValPerClass": num(st["xbb"]["n_val_per_class"])}
    ends = {json.loads((data / p).read_text())["training"]["epochs"] for p in products() if "/scratch/" in p}
    if len(ends) != 1:
        raise SystemExit(f"FATAL: resonance study: the runs from scratch have {ends} epochs")
    out["VXbxScratchEpochs"] = str(ends.pop())
    hours = sum(r["gpu_hours"] for r in json.loads((data / TRAINING).read_text())["runs"].values())
    out["VXbxScratchGpuHours"] = f"{round(hours, -1):.0f}"
    return out | {f"V{w}NTestJets": num(st[s]["n_test"]) for s, w in (("xbb", "Xbb"), ("xbs", "Xbs"))}
