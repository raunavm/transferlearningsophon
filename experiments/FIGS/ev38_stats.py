#!/usr/bin/env python3
"""Evidence for ledger §38 (docs/REVIEW_38_final_fb0166f.md, section E): E4, E6, E7, E9 and the D cost basis, from
committed data only. Called by rev35_stats.build (and so by mlst_v2_tables.main); every number the text may quote is a
macro, prefixed Ev.

  E4  the 188-class MLP probe (tab:mlp's recipe, linprobe/fits_v5_mlp, the class-balanced JetClass-II training set of
      10^6 jets and its test set) for every label set, beside the linear probe (linprobe/fits_v5); the gaps 188 - 17
      and 188 - random grouping with sigma per SC-1 from bootstrap/l3_bs3/mlp_jc2bal_N1000000.e4.json once it exists.
  E6  the test-sample uncertainty: the per-model bootstrap SD of the accuracy (bootstrap/l3_v5, l3_fixed) for the frozen
      and fine-tuned JetClass-II and JetClass rows, against the run SD; and the counting error 1/sqrt(n) of the largest
      rejection (Rej90, X->bb vs X->cc, pairs_rej90_runs.csv) against its run SD.
  E7  linear-probe and fine-tuned accuracy per run at 10^4, 10^5 and 10^6 training jets, JetClass-II and JetClass
      (fits_v5; budget/fixed_metrics.json, with from scratch), as a CSV for Fig. 5; the missing cells listed.
  E9  the resonance benchmark for the five random groupings: the transfer heads on frozen features (xbx/<signal>, the
      nested sets' recipe, three head seeds each), and random grouping - 188 and - 17 with SC-2's analytic term.
  D   GPU-h of a pretraining run from the per-epoch compute records (compute/*.json: train + validation seconds).

    python3 experiments/FIGS/ev38_stats.py        # prints everything; --csv writes stats/e7_size_runs.csv
"""
from __future__ import annotations

import csv
import glob
import io
import json
import math
import pathlib
import statistics
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA = REPO / "experiments/FIGS/data/v2"
sys.path.insert(0, str(REPO / "experiments/FIGS"))
import rev35_stats as RV  # noqa: E402
import xbx_data as XD  # noqa: E402

NESTED = {"L188": "l188", "L162": "l162", "R42_Q1": "r42q1", "R16_Q1": "r16q1"}
OTHERS = {"L162_MASS": "l162mass", "R16_Q1_MASS": "r16q1mass", "FLAV_F0": "flavf0", "FLAV_F1": "flavf1",
          "FLAV_F1R": "flavf1r", "RAND": "rand2p"}
SIZES = (10_000, 100_000, 1_000_000)


def _arm(model: str) -> str:
    """mtx-<prefix>-sK -> label set (random groupings pooled as RAND)."""
    p = model.removeprefix("mtx-").rsplit("-", 1)[0]
    p = "rand2p" if p.startswith("rand2p") else p
    return {v: k for k, v in {**NESTED, **OTHERS}.items()}.get(p, p)


def _ms(v: list) -> tuple[float, float | None]:
    return statistics.fmean(v), (statistics.stdev(v) if len(v) > 1 else None)


# ------------------------------------------------------------------ run-level gaps (RW-D, user 2026-12-16)
def run_gap(values: dict, b: str) -> tuple[float, float]:
    """188 classes minus label set b over pretraining runs ({model: value}), in the paper's run-level convention
    (methods 3.5): nested sets have seed partners, so the SD of the same-seed differences; the random groupings have
    none, so the two sets' SDs combined in quadrature. No finite-test term (appendix B gives it separately)."""
    by = {}
    for m, v in values.items():
        arm = _arm(m)
        # A seed identifies a pair only within the nested label sets. Different
        # random groupings reuse seeds, so keep their complete model IDs.
        key = m.rsplit("-", 1)[1] if arm in NESTED else m
        by.setdefault(arm, {})[key] = v
    a_, b_ = by["L188"], by[b]
    if b in NESTED:
        if sorted(a_) != sorted(b_):
            raise SystemExit(f"FATAL: run_gap: seeds of L188 {sorted(a_)} and {b} {sorted(b_)} differ")
        d = [a_[k] - b_[k] for k in sorted(a_)]
        return statistics.fmean(d), statistics.stdev(d)
    return (statistics.fmean(a_.values()) - statistics.fmean(b_.values()),
            math.hypot(statistics.stdev(a_.values()), statistics.stdev(b_.values())))


def per_model(root: str, mlp: bool) -> dict:
    out = {}
    for f in sorted((DATA / root).glob("mtx-*.json")):
        c = json.loads(f.read_text())["cells"]["best70"]
        if "jc2bal" in c:
            out[f.stem] = c["jc2bal"]["accuracy"] if mlp else c["jc2bal"]["1000000"]["accuracy"]
    return out


# ------------------------------------------------------------------ E4
E4_BOOT = DATA / "bootstrap/l3_bs3/mlp_jc2bal_N1000000.e4.json"


def e4() -> dict:
    def per_arm(root: str, mlp: bool):
        out = {}
        for f in sorted((DATA / root).glob("mtx-*.json")):
            c = json.loads(f.read_text())["cells"]["best70"]
            if "jc2bal" not in c:
                continue
            v = c["jc2bal"]["accuracy"] if mlp else c["jc2bal"]["1000000"]["accuracy"]
            out.setdefault(_arm(f.stem), []).append(v)
        return {a: _ms(v) + (len(v),) for a, v in out.items()}
    mlp, lin = per_arm("linprobe/fits_v5_mlp", True), per_arm("linprobe/fits_v5", False)
    out = {"mlp": mlp, "linear": lin, "gaps": {}}
    for name, a, b, lin_file, lin_diff in (
            ("188-17", "L188", "R16_Q1", "l3_v5/probe_jc2bal_N1000000.json", "17-188"),
            ("188-random", "L188", "RAND", "l3_v5/probe_jc2bal_N1000000.all.json", "rand-188")):
        g = {"mlp_delta": mlp[a][0] - mlp[b][0], "linear_delta": lin[a][0] - lin[b][0]}
        x = json.loads((DATA / "bootstrap" / lin_file).read_text())["diffs"][lin_diff]["accuracy"]
        g["linear_sigma"], g["linear_z"] = x["sigma"], -x["delta"] / x["sigma"]
        if E4_BOOT.exists():
            y = json.loads(E4_BOOT.read_text())["diffs"]["r16q1-188" if b == "R16_Q1" else "rand-188"]["accuracy"]
            g["mlp_sigma"], g["mlp_z"], g["mlp_boot_delta"] = y["sigma"], -y["delta"] / y["sigma"], -y["delta"]
        out["gaps"][name] = g
    return out


# ------------------------------------------------------------------ E8
E8_BOOT = DATA / "bootstrap/l3_bs3/pooled_jc2bal_N1000000.json"
E8_REJ = DATA / "e38/pooled_rej90_bb_vs_cc.json"


def e8() -> dict | None:
    """The pooled particle tokens (after the eighth block, before class attention): 188-class linear-probe accuracy per
    label set, the gaps 188 - 17 and 188 - random (SC-1), and Rej90 for bb vs cc, beside the class token's."""
    if not (E8_BOOT.exists() and E8_REJ.exists()):
        return None
    b, r = json.loads(E8_BOOT.read_text()), json.loads(E8_REJ.read_text())
    acc, rej = {}, {}
    for m, x in b["models"].items():
        acc.setdefault(_arm(m), []).append(x["accuracy"]["value"])
    for m, x in r["models"].items():
        if m.startswith("mtx-"):
            rej.setdefault(_arm(m), []).append(x["rej90"])
    out = {"accuracy": {a: _ms(v) + (len(v),) for a, v in acc.items()},
           "rej90": {a: _ms(v) + (len(v),) for a, v in rej.items()}, "gaps": {}}
    for name, d in (("188-17", "r16q1-188"), ("188-random", "rand-188"), ("188-162", "l162-188"), ("188-43", "r42q1-188")):
        x = b["diffs"][d]["accuracy"]
        out["gaps"][name] = {"delta": -x["delta"], "sigma": x["sigma"], "z": -x["delta"] / x["sigma"]}
    return out


# ------------------------------------------------------------------ E1 for the other readouts (the e/mu sentence)
READOUTS = {"Mlp": "perclass_recall/mlp_jc2.json", "Pool": "perclass_recall/pooled_jc2.json",
            "Lin": "perclass_recall/probe_jc2.json"}
RAND_GROUPINGS = tuple(f"RAND2_p{k}" for k in range(1, 6))


def _runs_of(models) -> dict:
    """{label set: [models]} of a recall file (the random groupings each their own set, as the label maps name them)."""
    out = {}
    for m in models:
        p = m.removeprefix("mtx-").rsplit("-", 1)[0]
        a = f"RAND2_p{p[-1]}" if p.startswith("rand2p") else {v: k for k, v in NESTED.items()}.get(p)
        if a:
            out.setdefault(a, []).append(m)
    return out


def e1_readout(key: str) -> dict | None:
    """The linear probe's E1 breakdown (v2_rev38.e1: per seed, recall(set) - recall(188 classes) by merge type, mean
    over the type's classes) on another readout's per-class recalls: 43 - 188 and 17 - 188 by merge type, mean +- SD
    over seeds; and for the random groupings, each grouping against 188 classes of its seed, mean +- SD over the five."""
    f = DATA / READOUTS[key]
    if not f.exists():
        return None
    import mlst_results as M
    import v2_rev38 as V
    doc = json.loads(f.read_text())
    kind = V._kind(M, REPO)
    runs = _runs_of(doc["models"])
    rec = lambda m: 100 * np.asarray(doc["models"][m]["recall"], dtype=float)  # noqa: E731
    out = {}
    for arm, w in (("R42_Q1", "Mid"), ("R16_Q1", "Coarse")):
        types = {k: [c for c in range(188) if kind(arm, c) == k] for k in V.KINDS}
        per = {k: [float(np.mean(rec(a)[cs] - rec(b)[cs])) for a, b in V._seeds(runs, arm, "L188")]
               for k, cs in types.items() if cs}
        out[w] = {k: (len(types[k]),) + _ms(v) for k, v in per.items()}
    per = {k: [] for k in V.KINDS}
    seed = lambda m: m.rsplit("-s", 1)[1]  # noqa: E731
    ref = {seed(m): m for m in runs["L188"]}
    for g in RAND_GROUPINGS:
        (a,) = runs[g]                          # one run a grouping; against the 188-class run of its seed
        b = ref[seed(a)]
        for k in V.KINDS:
            cs = [c for c in range(188) if kind(g, c) == k]
            if cs:
                per[k].append((len(cs), float(np.mean(rec(a)[cs] - rec(b)[cs]))))
    out["Rand"] = {k: (statistics.fmean(n for n, _ in v),) + _ms([x for _, x in v]) for k, v in per.items() if v}
    return out


LEPTON_KINDS = ("Lepton", "Both")


def m3(key: str) -> dict | None:
    """Referee M3: the 188-class probe's accuracy change at 43 and 17 classes (set - 188, paired by seed, mean +- SD
    over seeds) on all classes and with the lepton-merged classes (merge types Lepton and Both of that set) left out;
    equal-weight (mean recall over the kept classes) and count-weighted (accuracy on their test jets)."""
    f = DATA / READOUTS[key]
    if not f.exists():
        return None
    import mlst_results as M
    import v2_rev38 as V
    doc = json.loads(f.read_text())
    kind = V._kind(M, REPO)
    runs = _runs_of(doc["models"])
    n = np.asarray(doc["class_counts"], dtype=float)
    rec = lambda m: 100 * np.asarray(doc["models"][m]["recall"], dtype=float)  # noqa: E731
    out = {}
    for arm, w in (("R42_Q1", "Mid"), ("R16_Q1", "Coarse")):
        ex = np.array([kind(arm, c) not in LEPTON_KINDS for c in range(188)])
        for lab, mask in (("All", np.ones(188, bool)), ("Ex", ex)):
            pairs = V._seeds(runs, arm, "L188")
            eq = [float(rec(a)[mask].mean() - rec(b)[mask].mean()) for a, b in pairs]
            cnt = [float(np.average(rec(a)[mask], weights=n[mask]) - np.average(rec(b)[mask], weights=n[mask]))
                   for a, b in pairs]
            out[w + lab] = {"n_classes": int(mask.sum()), "n_jets": int(n[mask].sum()), "Eq": _ms(eq), "Cnt": _ms(cnt)}
    return out


CONF_LINE = 0.01    # referee M8: a pair counts as confused when its baseline confusion is at least 1% of its jets


def m8() -> dict:
    """Referee M8: v2_rev38.e3's ratio (mean confusion of the pair over the random groupings that merge it, over the mean
    over those that keep it apart, half a jet added to every count), on the pairs whose baseline confusion, the mean over
    the groupings that keep them apart of (P_ij + P_ji) / 2 without the half jet, is at least CONF_LINE ("Conf"), or in
    the top quartile of all pairs ("Top"); all resonant pairs and those that differ only in quark flavor ("Heavy")."""
    import math
    import mlst_results as R
    import v2_rev38 as V
    conf = json.loads((DATA / "e38/confusion_rand.json").read_text())["models"]
    runs = _runs_of(conf)
    names, groups = V._names(REPO), R._groups(REPO)
    q, _ = R._orbits(REPO)
    res = [c for c in range(188) if not names[c].startswith("label_QCD")]
    cnt = {a: np.asarray(conf[runs[a][0]]["counts"], dtype=float) for a in R.RAND}
    v, base, heavy = [], [], []
    for x, i in enumerate(res):
        for j in res[x + 1:]:
            ni, nj = names[i], names[j]
            mg = [a for a in R.RAND if groups[a][ni] == groups[a][nj]]
            ap = [a for a in R.RAND if groups[a][ni] != groups[a][nj]]
            if not mg or not ap:
                continue
            c = {a: ((m[i, j] + V.HALF) / m[i].sum() + (m[j, i] + V.HALF) / m[j].sum()) / 2 for a, m in cnt.items()}
            v.append(math.log(float(np.mean([c[a] for a in mg])) / float(np.mean([c[a] for a in ap]))))
            base.append(float(np.mean([(cnt[a][i, j] / cnt[a][i].sum() + cnt[a][j, i] / cnt[a][j].sum()) / 2
                                       for a in ap])))
            heavy.append(ni in q and nj in q and q[ni] == q[nj])
    v, base, heavy = np.asarray(v), np.asarray(base), np.asarray(heavy)
    top = float(np.percentile(base, 75))
    out = {"n_pairs": int(v.size), "top_line": top}
    for w, keep in (("Conf", base >= CONF_LINE), ("Top", base >= top)):
        for h, sel in (("All", keep), ("Heavy", keep & heavy)):
            x = v[sel]
            out[w + h] = {"n": int(x.size), "ratio_q": [math.exp(float(np.percentile(x, k))) for k in (25, 50, 75)],
                          "log_q": [float(np.percentile(x, k)) for k in (25, 75)], "share_higher": float(np.mean(x > 0))}
    return out


# ------------------------------------------------------------------ E6
def e6() -> dict:
    out = {}
    for key, f in (("lp_jc2", "l3_v5/probe_jc2bal_N1000000.json"), ("ft_jc2", "l3_fixed/ft_jc2bal_N1000000.json"),
                   ("lp_jc1", "l3_v5/probe_jc1_N1000000.json"), ("ft_jc1", "l3_fixed/ft_jc1_N1000000.json")):
        d = json.loads((DATA / "bootstrap" / f).read_text())
        boot = [r["accuracy"]["sd"] for m, r in d["models"].items() if m.startswith("mtx-")]
        runs = {}
        for m, r in d["models"].items():
            if _arm(m) in NESTED:
                runs.setdefault(_arm(m), []).append(r["accuracy"]["value"])
        run_sd = [statistics.stdev(v) for v in runs.values() if len(v) > 1]
        out[key] = {"n_jets": d["n_jets"], "boot_sd_median": statistics.median(boot), "boot_sd_min": min(boot),
                    "boot_sd_max": max(boot), "run_sd_min": min(run_sd), "run_sd_max": max(run_sd),
                    "run_sd_median": statistics.median(run_sd)}
    rows = list(csv.DictReader(line for line in (DATA / "pairs_rej90_runs.csv").open() if not line.startswith("#")))
    rej = {}
    for r in rows:
        if r["pair"] == "bb_vs_cc" and r["label_set"] in ("L188", "L162", "R42_Q1"):
            rej.setdefault(r["label_set"], []).append((float(r["rej90"]), int(r["n_bkg_pass"])))
    count = [1 / math.sqrt(n) for v in rej.values() for _, n in v]
    run = [statistics.stdev([x for x, _ in v]) / statistics.fmean([x for x, _ in v]) for v in rej.values()]
    out["rej90_bb_cc"] = {"n_pass": sorted(n for v in rej.values() for _, n in v), "count_rel_min": min(count),
                          "count_rel_max": max(count), "run_rel": dict(zip(rej, run)),
                          "n_pass_188": [n for _, n in rej["L188"]], "run_rel_188": run[list(rej).index("L188")]}
    return out


# ------------------------------------------------------------------ E7
def e7_rows() -> tuple[list[list], list[str]]:
    rows, missing = [], []
    for f in sorted((DATA / "linprobe/fits_v5").glob("*.json")):
        c = json.loads(f.read_text())["cells"]
        ck = "best70" if f.stem.startswith("mtx-") else "init_bn"
        if ck not in c or (f.stem.startswith("mtx-") and _arm(f.stem) == "l188kin"):
            continue
        name = _arm(f.stem) if f.stem.startswith("mtx-") else "UNTRAINED"
        for task, ds in (("JetClass-II", "jc2bal"), ("JetClass", "jc1")):
            for n in SIZES:
                r = c[ck].get(ds, {}).get(str(n))
                if r is None:
                    missing.append(f"linear probe {task} {n} {f.stem}")
                    continue
                rows.append([task, "linear probe", n, name, f.stem, f"{r['accuracy']:.6f}"])
    cells = json.loads((DATA / "budget/fixed_metrics.json").read_text())["cells"]
    for task, leg in (("JetClass-II", "leg_jc2b"), ("JetClass", "leg2")):
        for k, r in sorted(cells.items()):
            lg, init, n, s = k.split("/")
            if lg != leg or int(n[1:]) not in SIZES:
                continue
            name = "SCRATCH" if init == "scratch" else _arm("mtx-" + init)
            run = f"scratch-{s}" if init == "scratch" else f"mtx-{init}"
            rows.append([task, "fine-tuned", int(n[1:]), name, run, f"{r['accuracy']:.6f}"])
    have = {(r[0], r[1], r[2], r[3]) for r in rows}
    for task in ("JetClass-II", "JetClass"):
        for n in SIZES:
            for a in (*NESTED, "SCRATCH", "RAND", "FLAV_F0", "L162_MASS"):
                if (task, "fine-tuned", n, a) not in have:
                    missing.append(f"fine-tuned {task} {n} {a}")
    return rows, missing


def e7_csv() -> str:
    rows, _ = e7_rows()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["task", "mode", "n_train", "label_set", "run", "accuracy"])
    w.writerows(rows)
    return buf.getvalue()


# ------------------------------------------------------------------ E9
def e9() -> dict:
    out = {}
    for sig in ("xbb", "xbs"):
        rand = {pathlib.Path(f).stem: RV._xbx_net(sig, pathlib.Path(f), False)
                for f in sorted(glob.glob(str(XD.path(DATA, "xbx") / f"{sig}/mtx-rand2p*-s*.json")))}
        side = lambda prefix: [RV._xbx_net(sig, pathlib.Path(f), False)  # noqa: E731
                               for f in sorted(glob.glob(str(XD.path(DATA, "xbx") / f"{sig}/{prefix}-s*.json")))]
        rows = {}
        for other, prefix in (("188", "mtx-l188"), ("17", "mtx-r16q1")):
            a, b = list(rand.values()), side(prefix)
            va, vb = [x for x, _ in a], [x for x, _ in b]
            sa, sb = statistics.stdev(va), statistics.stdev(vb)
            ta, tb = statistics.fmean(t for _, t in a), statistics.fmean(t for _, t in b)
            sig_ = math.sqrt(sa * sa + sb * sb + ta * ta + tb * tb)
            d = statistics.fmean(va) - statistics.fmean(vb)
            rows[f"random-{other}"] = {"delta": d, "sigma": sig_, "z": d / sig_, "n": (len(va), len(vb))}
        out[sig] = {"per_grouping": {m: v for m, (v, _) in rand.items()},
                    "range": (min(v for v, _ in rand.values()), max(v for v, _ in rand.values())), **rows}
    return out


# ------------------------------------------------------------------ D
def d_cost() -> dict:
    """GPU-hours of the supervised pretraining runs; the self-supervised ones (v2_ssl) are not counted."""
    import v2_ssl
    hours, ssl = {}, v2_ssl.ssl_runs(REPO)
    for f in sorted((DATA / "compute").glob("*.json")):
        if f.stem in ssl:
            continue
        d = json.loads(f.read_text())
        hours[d["run"]] = sum(e["train_seconds"] + e["val_seconds"] for e in d["epochs"]) / 3600
    paper = {r: h for r, h in hours.items() if r != "mtx-l188kin-s1"}
    v = list(paper.values())
    return {"n_runs": len(v), "mean": statistics.fmean(v), "min": min(v), "max": max(v), "total": sum(v),
            "total_with_kinematic": sum(hours.values()), "kinematic": hours.get("mtx-l188kin-s1")}


def mass_probe_settings() -> dict:
    """Read the common stopping rule and check the evaluation sample across mass fits."""
    records = [json.loads(p.read_text()) for p in (DATA / "head/atlas_res_v3").glob("mtx-*.json")]
    keys = {r["jets"]["row_alignment_sha256"] for r in records}
    fits = {(f["max_epochs"], f["patience"], f["min_gain"]) for r in records for f in [r["fits"]["mlp"]]}
    if len(keys) != 1 or len(fits) != 1 or any(r["centre"] != "global" for r in records):
        raise ValueError("Mass probes must share the test rows, global centering and stopping rule")
    epochs, patience, gain = fits.pop()
    exponent = int(math.log10(gain))
    if not math.isclose(gain, 10**exponent):
        raise ValueError("Update the mass probe tolerance format for a non-power of ten")
    return {"MassEpochs": epochs, "MassPatience": patience, "MassMinGain": rf"10^{{{exponent}}}"}


def build() -> tuple[dict, str]:
    files = {"e7_size_runs.csv": e7_csv()}
    m = ["% written by experiments/FIGS/ev38_stats.py (ledger 38)"]
    nc = lambda k, v: m.append(rf"\newcommand{{\Ev{k}}}{{{v}}}")  # noqa: E731
    pts = lambda x, p=2: f"{100 * x:.{p}f}"  # noqa: E731
    for key, val in mass_probe_settings().items():
        nc(key, val)
    a = e4()
    for k, w in (("L188", "Full"), ("R16_Q1", "Coarse"), ("RAND", "Rand"), ("R42_Q1", "Mid"), ("L162", "Res")):
        nc(f"MlpAcc{w}Pct", pts(a["mlp"][k][0], 1))
    for g, w in (("188-17", "FullCoarse"), ("188-random", "FullRand")):
        x = a["gaps"][g]
        nc(f"MlpGap{w}Pts", pts(x["mlp_delta"], 1))
        nc(f"LinGap{w}Pts", pts(x["linear_delta"], 1))
        if "mlp_z" in x:
            nc(f"MlpGap{w}Sig", f"{x['mlp_z']:.0f}")
            # RW-T 6: the gaps with their uncertainty, the build's test sigma
            # four decimals: text macros (\\T...) round them once (mlst_v2_tables.text_round)
            # signed (RW-C 4: table C3 prints the gaps with their SD; the 188 - random particle-token gap is negative)
            # RW-D (user 2026-12-16): the run-level uncertainty of methods 3.5 (run_gap), as table C1 and the text;
            # the build's 3-sigma test (L3, finite-test term included) stays in the Sig macros
            b = "R16_Q1" if w == "FullCoarse" else "RAND"
            for key, mlp in (("Mlp", True), ("Lin", False)):
                dd, sd = run_gap(per_model("linprobe/fits_v5_mlp" if mlp else "linprobe/fits_v5", mlp), b)
                nc(f"{key}Gap{w}PmPts", f"{100 * dd:.4f}" + r"\,$\pm$\," + f"{100 * sd:.4f}")
    e = e6()
    for k, w in (("lp_jc2", "LpJcTwo"), ("ft_jc2", "FtJcTwo"), ("lp_jc1", "LpJcOne"), ("ft_jc1", "FtJcOne")):
        nc(f"TestSd{w}Pts", pts(e[k]["boot_sd_median"], 2))
        nc(f"RunSd{w}LoPts", pts(e[k]["run_sd_min"], 2))
        nc(f"RunSd{w}HiPts", pts(e[k]["run_sd_max"], 2))
    # RW-D2 (user 2026-12-16): what the 0.04 points estimates, beside the unstratified binomial and the paired term
    d5 = json.loads((DATA / "bootstrap/l3_v5/probe_jc2bal_N1000000.json").read_text())
    p188 = statistics.fmean(r_["accuracy"]["value"] for m_, r_ in d5["models"].items() if _arm(m_) == "L188")
    nc("TestBinomLpJcTwoPts", f"{100 * math.sqrt(p188 * (1 - p188) / d5['n_jets']):.3f}")
    nc("TestBootDiffLpJcTwoPts", f"{100 * d5['diffs']['17-188']['accuracy']['boot_sd']:.3f}")
    nc("TestBootReplicas", str(d5["b"]))
    r = e["rej90_bb_cc"]
    nc("RejNinetyPassLo", min(r["n_pass_188"]))
    nc("RejNinetyPassHi", max(r["n_pass_188"]))
    nc("RejNinetyCountPct", f"{100 / math.sqrt(statistics.fmean(r['n_pass_188'])):.0f}")
    nc("RejNinetyRunSdPct", f"{100 * r['run_rel_188']:.0f}")
    x9 = e9()
    for sig, w in (("xbb", "Xbb"), ("xbs", "Xbs")):
        nc(f"RandEff{w}Lo", f"{x9[sig]['range'][0]:.1f}")
        nc(f"RandEff{w}Hi", f"{x9[sig]['range'][1]:.1f}")
        per = list(x9[sig]["per_grouping"].values())       # Table C5 (PI 2026-12-10): mean +- SD over the groupings
        nc(f"RandEff{w}Mean", f"{statistics.fmean(per):.2f}")
        nc(f"RandEff{w}Sd", f"{statistics.stdev(per):.2f}")
        for k, ww in (("random-188", "Full"), ("random-17", "Coarse")):
            nc(f"RandEff{w}{ww}Delta", f"{x9[sig][k]['delta']:+.1f}".replace("-", "$-$"))
            nc(f"RandEff{w}{ww}Sig", f"{x9[sig][k]['z']:+.1f}".replace("-", "$-$"))
    x8 = e8()
    if x8:
        for k, w in (("L188", "Full"), ("R16_Q1", "Coarse"), ("RAND", "Rand"), ("R42_Q1", "Mid"), ("L162", "Res")):
            nc(f"PoolAcc{w}Pct", pts(x8["accuracy"][k][0], 1))
            nc(f"PoolRej{w}", f"{x8['rej90'][k][0]:.0f}")
        for g, w in (("188-17", "FullCoarse"), ("188-random", "FullRand")):
            nc(f"PoolGap{w}Pts", pts(x8["gaps"][g]["delta"], 1).replace("-", "$-$"))
            nc(f"PoolGap{w}Sig", f"{x8['gaps'][g]['z']:.0f}")
            # referees 2026-12-15: the gap with its uncertainty, sigma = |delta| / z of the build's test (text macro source)
            pool = {m: x["accuracy"]["value"] for m, x in json.loads(E8_BOOT.read_text())["models"].items()
                    if m.startswith("mtx-")}
            _d, _sd = run_gap(pool, "R16_Q1" if w == "FullCoarse" else "RAND")      # RW-D: run-level, as above
            nc(f"PoolGap{w}PmPts", f"{100 * _d:.4f}" + r"\,$\pm$\," + f"{100 * _sd:.4f}")
    for g, w in (("188-17", "FullCoarse"), ("188-random", "FullRand")):
        nc(f"LinGap{w}Sig", f"{a['gaps'][g]['linear_z']:.0f}")
    for key in ("Mlp", "Pool"):                 # VEOne<readout><set><kind>{Mean,N}, beside v2_rev38's linear VEOne...
        r = e1_readout(key)
        for w, kinds in (r or {}).items():
            for k, (n, mean, sd) in kinds.items():
                m.append(rf"\newcommand{{\VEOne{key}{w}{k}N}}{{{round(n, 1):g}}}")
                m.append(rf"\newcommand{{\VEOne{key}{w}{k}Mean}}{{{RV.MT.fmt_pm(mean, sd) if sd else f'{mean:.1f}'}}}")
    for key in ("Lin", "Mlp", "Pool"):          # referee M3: \EvLepEx<readout><set><All|Ex><Eq|Cnt>
        for w, x in (m3(key) or {}).items():
            nc(f"LepEx{key}{w}N", x["n_classes"])
            for c in ("Eq", "Cnt"):
                nc(f"LepEx{key}{w}{c}", RV.MT.fmt_pm(*x[c]))
    e8c = m8()                                  # referee M8: \EvEThree<Conf|Top><All|Heavy>...
    nc("EThreeConfLinePct", f"{100 * CONF_LINE:.0f}")
    nc("EThreeTopLinePct", f"{100 * e8c['top_line']:.2f}")
    for w in ("Conf", "Top"):
        for h in ("All", "Heavy"):
            x = e8c[w + h]
            nc(f"EThree{w}{h}N", f"{x['n']:,}".replace(",", "{,}"))
            for k, r in zip(("LoQ", "Median", "HiQ"), x["ratio_q"]):
                nc(f"EThree{w}{h}{k}", f"{r:.2f}")
            nc(f"EThree{w}{h}Iqr", f"{x['log_q'][0]:.2f} to {x['log_q'][1]:.2f}")
            nc(f"EThree{w}{h}ShareHigher", f"{100 * x['share_higher']:.0f}")
    dc = d_cost()
    nc("PretrainGpuhMean", f"{dc['mean']:.0f}")
    nc("PretrainGpuhLo", f"{dc['min']:.0f}")
    nc("PretrainGpuhHi", f"{dc['max']:.0f}")
    nc("PretrainGpuhTotal", RV.MT._fixed(dc["total"], 0))
    return files, "\n".join(m) + "\n"


def main() -> int:
    print(json.dumps({"E4": e4(), "E6": e6(), "E8": e8(), "E9": e9(), "D": d_cost()}, indent=1, default=str))
    rows, missing = e7_rows()
    print(f"E7: {len(rows)} rows; missing: {missing}")
    if "--csv" in sys.argv:
        (DATA / "stats/e7_size_runs.csv").write_text(e7_csv())
    print(build()[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
