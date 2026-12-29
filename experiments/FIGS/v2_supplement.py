"""The paper's numerical supplement: the label maps, the sampling and the value of every trained model behind the tables,
the text and the size figures, with a script that recomputes the means, spreads and differences.

  write(...)   called by mlst_v2_tables.py with the build's own readers, so a value here is the one the tables print:
               the CSV files into paper/journal/supplement/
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
        "FLAV_F1": "17 classes, four-quark decays split by b quarks", "L162_MASS": "162 classes + mass target",
        "R16_Q1_MASS": "17 classes + mass target", "SCRATCH": "trained from scratch", "INIT": "untrained network",
        "SOPHON": "Sophon (released)", "SOFTDROP": "soft-drop mass"}
PAIRS = {"bb_vs_cc": "X->bb vs X->cc", "bbqq_vs_ccqq": "X->bbqq vs X->ccqq", "bc_vs_bq_cs": "X->bc vs X->bq, X->cs",
         "gg_vs_qq": "X->gg vs X->qq", "qcd_bb_vs_cc": "QCD bb vs cc", "qcd_b_vs_light": "QCD b vs light",
         "qcd_c_vs_light": "QCD c vs light"}
READOUT = {"class_token": "linear probe, class token", "mlp": "MLP probe, class token",
           "mean_token": "linear probe, mean particle token", "attentive": "attentive probe", "fine-tuned": "fine-tuned"}
CLASS, FT = READOUT["class_token"], READOUT["fine-tuned"]
FIELDS = ("quantity", "readout", "training_jets", "label_set", "run", "value")
EFF_KEY = "eps_s_at_eps_b_0.01"
FILES = ("README.txt", "reproduce.py", "comparisons.txt", "measurements.csv", "pretraining_validation.csv",
         "label_maps.csv", "jetclass2_recall.csv", "sampling_groups.csv", "sample_counts.csv")
MERGED = {"Qcd": "QCD", "Quark": "quark flavor", "Lepton": "lepton flavor", "Both": "quark + lepton", "Neither": "no flavor partner"}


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


def measurements(R, data: pathlib.Path, runs: dict, lp_vals, ft_vals, sizes, third: dict, ssl: list) -> list:
    """Every model's values as (quantity, read-out, training jets, label set, run, value); accuracies, efficiencies,
    recalls and resolutions in percent. runs: mlst_results' {label set: models}, the random groupings pooled."""
    import flav_third as FT_
    import v2_checks as CK
    import v2_readouts as RO
    import v2_rev38 as V38
    import v2_ssl as SS
    import xbx_data as XD
    name = {**NAME, SS.SSL: SS.SSL_LABEL}
    nested = ("L188", "L162", "R42_Q1", "R16_Q1")
    mass, flav = ("L162_MASS", "R16_Q1_MASS"), ("FLAV_F0", "FLAV_F1R", "FLAV_F1")
    mem = {**{a: list(runs[a]) for a in nested + mass}, "RAND": [runs[a][0] for a in R.RAND]}
    mem3 = {a: list(runs[a]) + third.get(a, []) for a in flav}
    init = list(R.INIT_BN_MODELS)
    out: list = []

    def add(quantity, readout, n, arm, values):
        values = [float(v) for v in values]
        out.extend((quantity, readout, n, name[arm], i, f"{v:.8g}") for i, v in enumerate(values, 1))

    # tables 2 and E1: the tables' own readers
    full = dict(zip(("JetClass-II", "JetClass", "top", "quark/gluon"), (n for _, n, *_ in R.SUMMARY_PANELS)))
    word = {"JetClass-II": "JetClass-II accuracy (%)", "JetClass": "JetClass accuracy (%)",
            "top": "top tagging", "quark/gluon": "quark-gluon"}
    for vals, ro, refs in ((lp_vals, CLASS, ((R.INIT_BN, "INIT"), (R.SOPHON, "SOPHON"))),
                           (ft_vals, FT, (("trained from scratch", "SCRATCH"),))):
        for col, get in vals:
            task, met = col.rsplit(" ", 1)
            n = full[task]
            q = word[task] if "JetClass" in task else f"{word[task]} accuracy (%)" if met == "accuracy" else \
                f"{word[task]} rejection at 30% signal efficiency"
            f = 100 if met == "accuracy" else 1
            for arm, a in [(a, a) for a in mem] + list(refs):
                v = get(arm)
                if v:
                    add(q, ro, n, a, [f * x for x in v])
            if ssl and ro == FT and "JetClass" not in task:       # on the JetClass sets with the sizes below
                add(q, ro, n, SS.SSL, [f * x for x in get(SS.SSL)])
    # table D1: the two rows of this work on the binary benchmarks
    for key, n, *_ in R.SUMMARY_PANELS:
        if key in ("top", "qg"):
            for met, q in (("auc", "AUC"), ("r50", "rejection at 50% signal efficiency")):
                g = R.summary_ft(sizes.per, key, n, met)
                add(f"{word['top' if key == 'top' else 'quark/gluon']} {q}", FT, n, "L188", [g(m) for m in mem["L188"]])
                add(f"{word['top' if key == 'top' else 'quark/gluon']} {q}", FT, n, "SCRATCH", R.summary_scratch(sizes.per, key, n, met))
    # table C5 and figure 4, the sizes below the largest
    for t, task in (("jc2b", "JetClass-II"), ("jc1", "JetClass")):
        for n in sizes.sizes(t):
            for a in (*nested, *mass, "SCRATCH", *([SS.SSL] if ssl else [])):
                rec = sizes.records(t, n, a)
                if rec and (n != 1_000_000 or a == SS.SSL):
                    add(f"{task} accuracy (%)", FT, n, a, [100 * r["accuracy"] for r in rec.values()])
    # figure B2: the linear probes against the number of training jets
    scal = {m: _read(data / f"probe_scaling/{m}.json")["cells"] for a in nested + mass for m in mem[a]}
    for key, task in (("jc2bal", "JetClass-II"), ("jc1", "JetClass"), ("top", "top tagging"), ("qg", "quark-gluon")):
        for n in sorted({int(n) for m in mem["L188"] for n in scal[m][key]}):
            for a in nested + mass:
                if n < full[{"top tagging": "top", "quark-gluon": "quark/gluon"}.get(task, task)]:
                    add(f"{task} accuracy (%)", CLASS, n, a, [100 * scal[m][key][str(n)]["accuracy"] for m in mem[a]])
    # table C3: every read-out, and with electron and muon decays counted together
    acc = {a: ms for a, ms in {**mem, "INIT": init}.items()}
    for ro in RO.READOUTS:
        for key, q in (("188 classes", "JetClass-II accuracy (%)"),
                       ("e and mu merged", "JetClass-II accuracy, e and mu decays as one class (%)")):
            for a, ms in acc.items():
                files = [data / f"merged_accuracy/{ro[0]}__{m}.json" for m in ms]
                if (ro[0], key) == ("attentive", "188 classes"):      # the probe's own accuracy, as table C6 prints it
                    add(q, READOUT[ro[0]], 1_000_000, a, [100 * _read(data / f"attn/{m}.json")["test_accuracy"] for m in ms])
                elif all(p.exists() for p in files) and not (key == "188 classes" and ro[0] in ("class_token", "fine-tuned")):
                    add(q, READOUT[ro[0]], 1_000_000, a, [_read(p)[key] for p in files])
    for a in (*nested, "RAND"):
        add("JetClass-II accuracy (%)", READOUT["mlp"], 1_000_000, a,
            [100 * _read(data / f"linprobe/fits_v5_mlp/{m}.json")["cells"]["best70"]["jc2bal"]["accuracy"] for m in mem[a]])
    add("JetClass-II accuracy (%)", READOUT["mlp"], 1_000_000, "INIT",
        [100 * _read(data / f"linprobe/fits_v5_mlp/init-s{k}.json")["cells"]["init_bn"]["jc2bal"]["accuracy"] for k in (1, 2, 3)])
    for w, v in RO.ssl_values(R, data, ssl).items():
        if w != "Ft":           # fine-tuned: with the sizes above
            add("JetClass-II accuracy (%)", READOUT[dict((b, a) for a, b in RO.READOUTS)[w]], 1_000_000, SS.SSL, v)
    for a, docs in RO.meantoken(data, {a: mem[a] for a in (*nested, "RAND")}, "jc1").items():
        add("JetClass accuracy (%)", READOUT["mean_token"], 1_000_000, a,
            [100 * d["cells"]["best70"]["jc1"]["1000000"]["accuracy"] for d in docs])
    if jc := RO.ssl_jetclass(R, data, ssl):
        add("JetClass accuracy (%)", READOUT["mean_token"], 1_000_000, SS.SSL, jc["Pool"])
    # the pairs of classes: binary linear probes (Rej90) and the 188-class outputs (efficiency at 1% background)
    for pair, label in PAIRS.items():
        rej = dict(_read(data / f"pairs_rej90/{pair}.json")["models"])
        f = data / f"e38/rej90_flav_{pair}.json"
        rej.update(_read(f)["models"] if f.exists() else {})
        if pair == "bb_vs_cc":
            rej.update(_read(data / "e38/rej90_mass_bb_vs_cc.json")["models"])
        for ms in third.values():
            for m in ms:
                rej.update(_read(FT_.e38_file(data, pair, m))["models"])
        for a, ms in {**mem, **mem3}.items():
            if all(m in rej for m in ms):
                add(f"{label}, background rejection at 90% signal efficiency", "binary linear probe, class token", 200_000,
                    a, [rej[m]["rej90"] for m in ms])
        for ro, d, extra in ((CLASS, "pairs188_probe_rwc", {}), (READOUT["attentive"], "pairs188_attn", {**mem3, "INIT": init}),
                             (FT, "pairs188_ft_rwc", {**mem3, "SCRATCH": list(V38.FT_SCRATCH)})):
            for a, ms in {**mem, **extra}.items():
                files = [data / f"curves_v2/{d}/{m}.json" for m in ms]
                if all(p.exists() for p in files):
                    add(f"{label}, signal efficiency at 1% background (%)", ro, 1_000_000, a,
                        [100 * _read(p)["curves"][pair][EFF_KEY] for p in files])
        for ro, d in ((READOUT["mean_token"], "pairs188_pooled"), (READOUT["attentive"], "pairs188_attn"), (FT, "pairs188_ft_ssl")):
            if ssl:
                add(f"{label}, signal efficiency at 1% background (%)", ro, 1_000_000, SS.SSL,
                    [100 * _read(data / f"curves_v2/{d}/{m}.json")["curves"][pair][EFF_KEY] for m in ssl])
    # tables C2 and C3: the rejections of the 188-class outputs on the large samples of each pair
    arm = {"Full": "L188", "Res": "L162", "Mid": "R42_Q1", "Coarse": "R16_Q1", "Rand": "RAND", "Scratch": "SCRATCH",
           "FlavZero": "FLAV_F0", "FlavOneR": "FLAV_F1R", "FlavOne": "FLAV_F1", "Init": "INIT", "Ssl": SS.SSL}
    large = lambda pair, e: f"{PAIRS[pair]}, background rejection at {e}% signal efficiency, large test samples"      # noqa: E731
    for _, pair in RO.BIG_PAIRS:
        for w, ro in (("Lin", CLASS), ("Attn", READOUT["attentive"]), ("Ft", FT)):
            for a, rec in RO.big_sets(data, pair, w, ssl).items():
                add(large(pair, 90), ro, 1_000_000, arm[a], rec["rejection"])
    small_ft = _read(data / "large_pairs/sizes.json")["bb_vs_cc"]["fine-tuned"]["0.9"]["sets"]
    for n in (10_000, 100_000):
        for a, k in (("L188", "188"), ("R42_Q1", "43"), ("R16_Q1", "17")):
            add(large("bb_vs_cc", 90), FT, n, a, small_ft[f"{k}_N{n}"]["rejection"])
    for e in (80, 85, 95, 99):
        for a in ("L188", "R16_Q1"):
            docs = [_read(data / f"curves_v2/large_ft/{m}.json") for m in mem[a]]
            i = [round(x, 9) for x in docs[0]["eps_grid"]].index(e / 100)
            add(large("bb_vs_cc", e), FT, 1_000_000, a, [d["curves"]["bb_vs_cc"]["rejection"][i] for d in docs])
    # table attnsmall: the attentive probe below the largest sample, and the untrained networks' linear probe
    for probe, sets in CK.small(data, {**{a: mem[a] for a in nested}, "INIT": init}).items():
        for a, v in sets.items():
            for n in CK.SIZES[:-1]:
                if probe == "attentive" or a == "INIT":
                    add("JetClass-II accuracy (%)", READOUT["attentive"] if probe == "attentive" else CLASS, n, a, v[n])
    # section 4.2: both kinds of probe on the class token trained on 1,000 jets
    small = RO.small_values(data, {a: mem[a] for a in (*nested, "RAND")})
    add("JetClass-II accuracy (%)", CLASS, RO.SMALL_N, "RAND", small["accuracy"]["RAND"])       # nested: figure B2
    for a, v in small["rejection"].items():
        add(f"{PAIRS['bb_vs_cc']}, background rejection at 90% signal efficiency", "binary linear probe, class token", RO.SMALL_N, a, v)
    # figure 5(c, d) and table C1: the fraction of each JetClass class identified
    for ro, f in ((CLASS, "probe_jc1"), (FT, "ft_jc1_N1000000")):
        doc = _read(data / f"perclass_recall/{f}.json")
        for i, c in enumerate(doc["classes"]):
            for a, ms in {**mem, **({"SCRATCH": list(V38.FT_SCRATCH)} if ro == FT else {})}.items():
                add(f"JetClass recall, {c.removeprefix('label_')} (%)", ro, 1_000_000, a,
                    [100 * doc["models"][m]["recall"][i] for m in ms])
    # table E1: the validation accuracy of the checkpoint used, the best of the last ten epochs
    for a in (*nested, *mass, "RAND", *flav):
        add("pretraining validation accuracy, own classes (%)", "pretrained output layer", "", a,
            [100 * max(e["val_acc"] for e in sorted(_read(data / f"compute/{m}.json")["epochs"], key=lambda e: e["epoch"])[-10:])
             for m in {**mem, **mem3}[a]])
    # table C4: the resonance benchmark
    for sig, s in (("xbb", "X->bb"), ("xbs", "X->bs")):
        q = f"resonance benchmark {s}, signal efficiency at 1% QCD acceptance (%)"
        doc = {m: _read(XD.path(data, "xbx") / f"{sig}/{m}.json")["signals"][sig] for a in mem for m in mem[a]}
        for a in mem:
            add(q, "transfer classifier on frozen features", "", a,
                [100 * sum(h["eps_s_at_star"] for h in doc[m]["head"]) / len(doc[m]["head"]) for m in mem[a]])
        for a in ("L188", "L162"):
            add(q, "pretrained output scores", "", a,
                [100 * doc[m]["zero_shot_xbb" if sig == "xbb" else "zero_shot_xbq"]["eps_s_at_star"] for m in mem[a]])
        mean = RO.meantoken_eff(data, {a: mem[a] for a in (*nested, "RAND")}, sig)
        for a, v in mean.items():
            add(q, READOUT["mean_token"], "", a, v)
        if mean:
            for a in (*nested, "RAND"):
                add(q, CLASS, "", a, [100 * _read(XD.path(data, "xbx_v5") / f"{sig}/{m}.json")["signals"][sig]["linear"]["eps_s_at_star"]
                                      for m in mem[a]])
            if ssl:
                add(q, READOUT["mean_token"], "", SS.SSL, SS.resonance(data, ssl, sig))
        add(q, "transfer classifier and network", "", "SCRATCH",
            [100 * _read(XD.path(data, "xbx_scratch") / f"{sig}/s{k}.json")["eps_s_at_star"] for k in (1, 2, 3)])
    # table E2: the response r of the mass estimators, quantiles over the test jets
    for est, ro, arms in (("mlp", "MLP probe, class token", (*nested, *mass, "RAND")), ("regressed", "mass regression output", mass)):
        for k in ("q159", "median", "q841"):
            for a in arms:
                add(f"mass response, {k}", ro, "", a,
                    [_read(data / f"head/atlas_res_v3/{m}.json")["estimators"][est]["all"]["inclusive"][k] for m in mem[a]])
    for k in ("q159", "median", "q841"):
        add(f"mass response, {k}", "soft-drop mass", "", "SOFTDROP",
            [_read(data / "head/atlas_res_v3/mtx-l188-s1.json")["estimators"]["groomed"]["all"]["inclusive"][k]])
    return out


def recalls(R, data: pathlib.Path, runs: dict) -> tuple:
    """(fields, rows) of jetclass2_recall.csv: the linear probe's recall of each JetClass-II class in percent, one column a
    run, and the labels each class shares with 43 and 17 classes (table C1's categories, v2_rev38._kind)."""
    import v2_rev38 as V38
    doc = _read(data / "perclass_recall/probe_jc2.json")
    kind, names = V38._kind(R, REPO), V38._names(REPO)
    cols = [(f"{NAME[a]}, run {i}", doc["models"][m]["recall"]) for a in ("L188", "L162", "R42_Q1", "R16_Q1")
            for i, m in enumerate(runs[a], 1)] + \
           [(f"{NAME['RAND']} {i}", doc["models"][runs[a][0]]["recall"]) for i, a in enumerate(R.RAND, 1)]
    return (["class_index", "class_name", "merged in 43 classes", "merged in 17 classes", *(n for n, _ in cols)],
            [[c, names[c], MERGED[kind("R42_Q1", c)], MERGED[kind("R16_Q1", c)], *(f"{100 * v[c]:.6g}" for _, v in cols)]
             for c in range(188)])


def validation(data: pathlib.Path, runs: dict, R, third: dict) -> list:
    """The validation accuracy after every pretraining epoch: (label set, run, epoch, accuracy in percent)."""
    mem = {a: [runs[x][0] for x in R.RAND] if a == "RAND" else list(runs[a]) + third.get(a, [])
           for a in NAME if a == "RAND" or a in runs and a not in ("INIT", "SOPHON", "SCRATCH", "SOFTDROP")}
    return [(NAME[a], i, e["epoch"] + 1, f"{100 * e['val_acc']:.4f}") for a, ms in mem.items() for i, m in enumerate(ms, 1)
            for e in sorted(_read(data / f"compute/{m}.json")["epochs"], key=lambda e: e["epoch"])]


def write(R, data: pathlib.Path, runs: dict, lp_vals, ft_vals, sizes, third: dict, ssl: list) -> None:
    label_files(data)
    _csv("measurements.csv", FIELDS, measurements(R, data, runs, lp_vals, ft_vals, sizes, third, ssl))
    _csv("jetclass2_recall.csv", *recalls(R, data, runs))
    _csv("pretraining_validation.csv", ("label_set", "run", "epoch", "accuracy"), validation(data, runs, R, third))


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
    left = uncovered(text.read_text(), [*rep.summary(), *((a, b, m, s, n) for a, b, m, s, n in rep.recall_changes())])
    print(f"SUPPLEMENT: {len(FILES)} files, {out.stat().st_size} bytes; values of the paper not in it: {len(left)}")
    for v, ln in left:
        print(f"  {v:18} | {ln}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("aux", "text", "numbers", "out"):
        ap.add_argument(f"--{k}", type=pathlib.Path, required=True)
    a = ap.parse_args()
    package(a.aux, a.text, a.numbers, a.out)
