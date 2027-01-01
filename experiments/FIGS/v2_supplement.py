"""The paper's numerical supplement: the label maps, the sampling and the value of every trained model behind the tables
and the figures, with a script that recomputes the means, spreads and differences.

  write(V, ..) called by mlst_v2_tables.py after the appendix tables (app_tables): every value that a table prints is
               recorded there (Values.named) and written here; the CSV files go into paper/journal/supplement/
  python3 experiments/FIGS/v2_supplement.py --aux checkpoint.aux --text checkpoint.txt --numbers numbers.tex --out x.zip
               after the paper is compiled: the table and figure numbers of README.txt, comparisons.txt from
               reproduce.py, the "a +- b" values of the paper that the supplement does not give (printed), the zip
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import subprocess
import sys
import zipfile

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "paper/journal/supplement"
LABELS = REPO / "configs/labelmaps"
NAME = {"L188": "188 classes", "L162": "162 classes", "R42_Q1": "43 classes", "R16_Q1": "17 classes",
        "RAND": "17 classes (random)", "FLAV_F0": "17 classes, four-quark decays in one label", "FLAV_F1R": "17 classes, four-quark decays split at random",
        "FLAV_F1": "17 classes, four-quark decays split by b quarks", "L162_MASS": "162 classes + mass regression",
        "R16_Q1_MASS": "17 classes + mass regression", "SCRATCH": "trained from scratch", "INIT": "random weights",
        "MPM": "self-supervised", "L188_GEN": "188 classes + matching", "R16_Q1_GEN": "17 classes + matching"}
FIELDS = ("quantity", "readout", "training_jets", "label_set", "run", "value")
FILES = ("README.txt", "reproduce.py", "comparisons.txt", "measurements.csv", "pretraining_validation.csv",
         "label_maps.csv", "sampling_groups.csv", "sample_counts.csv")


def _csv(name: str, fields, rows: list) -> None:
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def _read(p: pathlib.Path) -> dict:
    return json.loads(p.read_text())


def label_files(data: pathlib.Path) -> None:
    """label_maps.csv, sampling_groups.csv and sample_counts.csv."""
    import numpy as np
    import yaml
    maps = {f: {r["class_name"]: r for r in csv.DictReader((LABELS / f).open())} for f in
            ("rung_label_maps.v1.csv", "rand_label_map.v2.csv", "flavour_pair_map.v2.csv")}
    cols = [("rung_label_maps.v1.csv", k, NAME[k]) for k in ("L188", "L162", "R42_Q1", "R16_Q1")] + \
           [("rand_label_map.v2.csv", f"RAND2_p{i}", f"{NAME['RAND']} {i}") for i in range(1, 6)] + \
           [("flavour_pair_map.v2.csv", k, NAME[k]) for k in ("FLAV_F0", "FLAV_F1R", "FLAV_F1")]
    share = _read(LABELS / "realised_native_shares.v2.json")
    share = dict(zip(share["class_name"], share["share"]))
    cfg = yaml.safe_load((REPO / "configs/arms/L162.yaml").read_text())
    groups = cfg["weights"]["reweight_classes"]
    # the groups' formulas of the training configuration, evaluated on the 188 class indices
    text = (REPO / "configs/arms/L162.yaml").read_text()
    jet_label = np.arange(188)
    member = {g: eval(re.search(rf"^ *{g}: (.*)$", text, re.M)[1], {"jet_label": jet_label}) for g in groups}    # noqa: S307
    rows = []
    for c, r in maps["rung_label_maps.v1.csv"].items():
        i = int(r["jet_label"])
        g = [k for k in groups if member[k][i]]
        if len(g) != 1:
            raise SystemExit(f"FATAL: supplement: {c} is in the sampling groups {g}")
        rows.append([i, c, f"{share[c]:.10g}", g[0], *(maps[f][c][k] for f, k, _ in cols)])
    _csv("label_maps.csv", ["class_index", "class_name", "training_fraction", "sampling_group", *(n for *_, n in cols)], rows)
    _csv("sampling_groups.csv", ["sampling_group", "relative_weight"], list(zip(groups, cfg["weights"]["class_weights"])))
    census, test = _read(data / "jc2bal/census.json"), _read(data / "jc2bal/manifest.json")
    _csv("sample_counts.csv", ["class_index", "class_name", "downstream_training_pool", "test_pool", "test_jets"],
         counts(census, test, [r[1] for r in rows]))


def counts(census: dict, manifest: dict, names: list) -> list:
    pool, test, cap = census["counts"]["ft_heldout"], census["counts"]["ft_test"], int(manifest["test_per_class"])
    return [[i, c, pool[i], test[i], min(cap, test[i])] for i, c in enumerate(names)]


def measurements(V, data: pathlib.Path) -> list:
    """Every model's values as (quantity, readout, labeled jets, label set, run, value): what the appendix tables print
    (app_tables.Values.printed) and the few values that stand elsewhere. Accuracies, efficiencies and resolutions in percent."""
    import app_tables as AT
    got, size = dict(V.printed), {k: n for k, n, *_ in V.R.SUMMARY_PANELS}
    for key in ("top", "qg"):                                                 # table D1, this work's two rows
        for met in ("auc", "r50"):
            q = (f"{AT.DATASET[key]} {AT.METRIC[met]}", AT.TUNED, size[key])
            got[(*q, "L188")], got[(*q, "SCRATCH")] = (V.tuned(key, met)(a) for a in ("L188", AT.BASE))
    rejection = "{}, background rejection at {}% signal efficiency".format      # table C3
    small = _read(data / "large_pairs/sizes.json")["bb_vs_cc"]["fine-tuned"]["0.9"]["sets"]
    for a, k in (("L188", "188"), ("R16_Q1", "17")):
        for n in (10_000, 100_000):
            got[rejection(AT.PAIR["bb_vs_cc"], 90), AT.TUNED, n, a] = small[f"{k}_N{n}"]["rejection"]
        docs = [_read(data / f"curves_v2/large_ft/{m}.json") for m in V.runs[a]]
        for e in (80, 85, 95, 99):
            i = [round(x, 9) for x in docs[0]["eps_grid"]].index(e / 100)
            got[rejection(AT.PAIR["bb_vs_cc"], e), AT.TUNED, 1_000_000, a] = [d["curves"]["bb_vs_cc"]["rejection"][i] for d in docs]
    new = [_read(data / "fresh_cls/jetclass.json")["models"][m]["fresh"]["accuracy"] for m in V.runs["R16_Q1"]]      # table C11
    got["JetClass accuracy (%)", AT.TUNED + ", new class-attention layers", 1_000_000, "R16_Q1"] = [100 * x for x in new]
    return [(q, how, n, NAME[a], i, f"{float(x):.8g}") for (q, how, n, a), v in got.items() for i, x in enumerate(v, 1)]


def validation(V, data: pathlib.Path) -> list:
    """The validation accuracy after every pretraining epoch: (label set, run, epoch, accuracy in percent)."""
    import gen_third as GEN
    pre = {**{a: ms for a, ms in V.runs.items() if a != "MPM"}, **GEN.PRETRAIN}
    return [(NAME[a], i, e["epoch"] + 1, f"{100 * e['val_acc']:.4f}") for a, ms in pre.items() for i, m in enumerate(ms, 1)
            if all((data / f"compute/{x}.json").exists() for x in ms)
            for e in sorted(_read(data / f"compute/{m}.json")["epochs"], key=lambda e: e["epoch"])]


def write(V, data: pathlib.Path) -> None:
    label_files(data)
    _csv("measurements.csv", FIELDS, measurements(V, data))
    _csv("pretraining_validation.csv", ("label_set", "run", "epoch", "accuracy"), validation(V, data))


def _reproduce():
    import importlib.util
    spec = importlib.util.spec_from_file_location("reproduce", OUT / "reproduce.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def uncovered(text: str, summary) -> list:
    """The "a +- b" values of the paper's text (pdftotext) that no line of the supplement rounds to, with their line."""
    pool = [(abs(m), s) for _, _, m, s, _ in summary if s is not None]
    out = []
    for ln in text.splitlines():
        for a, less, b in re.findall(r"([\d,]*\d(?:\.\d+)?)\s*±\s*(<?)\s*([\d,]*\d(?:\.\d+)?)", ln):
            x, y = float(a.replace(",", "")), 0.0 if less else float(b.replace(",", ""))      # "< 0.01": rounds to zero
            places = len(b.split(".")[1]) if "." in b else 0
            # a whole number rounded to tens or hundreds
            zeros = len(b) - len(b.rstrip("0")) if not places else 0
            half = 0.5001 * 10.0 ** (zeros - places)
            if not any(abs(m - x) <= half and abs(s - y) <= half for m, s in pool):
                out.append((f"{a} ± {b}", ln.strip()[:110]))
    return out


def package(aux: pathlib.Path, text: pathlib.Path, numbers: pathlib.Path, out: pathlib.Path) -> None:
    """The table and figure numbers of README.txt, comparisons.txt, the zip, and what the paper prints beyond it."""
    ref = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux.read_text()))
    macro = {k: v.replace("{,}", ",") for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", numbers.read_text())}
    import v2_sizes
    macro["N1e5"] = f"{v2_sizes.jc2_set_jets()[100_000]:,}"
    readme = (OUT / "README.txt").read_text()
    sys.path.insert(0, str(REPO / "scripts"))
    import build_iop
    macro["title"] = build_iop.title(set(macro)).upper()
    lack = [k for k in re.findall(r"@([^@\s]+)@", readme) if k not in ref and k not in macro]
    if lack:
        raise SystemExit(f"FATAL: supplement README: no number for {lack}")
    readme = re.sub(r"@([^@\s]+)@", lambda m: ref.get(m[1]) or macro[m[1]], readme)
    done = subprocess.run([sys.executable, str(OUT / "reproduce.py")], capture_output=True, text=True, check=True)
    (OUT / "comparisons.txt").write_text(done.stdout)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.writestr(f, readme if f == "README.txt" else (OUT / f).read_text())
    rep = _reproduce()
    left = uncovered(text.read_text(), list(rep.summary()))
    print(f"SUPPLEMENT: {len(FILES)} files, {out.stat().st_size} bytes; values of the paper not in it: {len(left)}")
    for v, ln in left:
        print(f"  {v:18} | {ln}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("aux", "text", "numbers", "out"):
        ap.add_argument(f"--{k}", type=pathlib.Path, required=True)
    a = ap.parse_args()
    package(a.aux, a.text, a.numbers, a.out)
