"""The revision checks of 2026-11-26 (external audit of draft 8f73f2d, V1-V3, A2, item 10), read through the v2 build
(experiments/FIGS/mlst_v2_tables.py calls macros(); every number here is a macro of numbers.tex).

  CS-15     the two fine-tuning checks on the 188-class run 1 (pretrained output layer kept; new output layer at the
            backbone's rate) against the same run's fine-tuned cell and linear probe (bootstrap/l3_fixed/cs15_*)
  scratch   the resonance benchmark's classifier trained from scratch, run by run, with its training curves
            (xbx_scratch_training/curves.json) and the 17-class transfer head minus it at 1% and 0.1% background
  mass      the frozen 17 + mass regression runs and the pretraining runs' own validation accuracy (compute/)
  recall    mean change of per-class recall at 43 and 17 classes by the kind of merge a class undergoes
  labels    a classifier that knows only a jet's group and guesses uniformly within it
"""
from __future__ import annotations

import csv
import json
import math
import pathlib

import numpy as np

import xbx_data as XD

CS15 = "bootstrap/l3_fixed/cs15_jc2bal_N1000000.json"
CURVES = "curves.json"      # in xbx_scratch_training
SIGMA = 3.0
WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}     # TeX macro names take no digits


def _sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def cs15(data: pathlib.Path, ft_vals: list, lp_vals: list) -> tuple[dict, list]:
    """Macros and report lines of the two CS-15 checks. ft_vals / lp_vals: the three 188-class runs' fine-tuned and
    probe accuracies as Tables 3 and 2 print them (the build stops unless the file holds the same values). A check is
    one run, so its run SD is taken as the fine-tuned 188-class row's (as is run 1's when it is one side alone);
    sigma^2 = the two sides' run SD^2 + the paired test-jet bootstrap SD^2 (SC-1)."""
    doc = json.loads((data / CS15).read_text())
    m = {k: v["accuracy"]["value"] for k, v in doc["models"].items()}
    ft = [m[f"ft-mtx-l188-s{k}"] for k in (1, 2, 3)]
    lp = [m[f"lp-mtx-l188-s{k}"] for k in (1, 2, 3)]
    # each run's value in the file within a quarter of its bootstrap SD of the one the table prints (the rule of the
    # build's "file" rows; the probes' stored probabilities are float16, so their argmax can differ on a few jets)
    for k, (what, want) in enumerate((("ft", ft_vals), ("lp", lp_vals))):
        for i, w in enumerate(want, 1):
            rec = doc["models"][f"{what}-mtx-l188-s{i}"]["accuracy"]
            if abs(rec["value"] - w) > 0.25 * rec["sd"]:
                raise SystemExit(f"FATAL: {CS15}: {what} run {i} is {rec['value']}, the table prints {w}")
    sft, slp = _sd(ft), _sd(lp)
    out, lines = {}, []
    for k, w in (("headkept", "HeadKept"), ("head1x", "HeadRate")):
        a = m[f"cs15-{k}"]
        out[f"VCs{w}Acc"] = f"{100 * a:.2f}"
        for ref, rw, sa, sb in ((f"{k}-ft1", "Ft", sft, sft), (f"{k}-lp1", "Lp", sft, slp)):
            e = doc["diffs"][ref]["accuracy"]
            sig = math.sqrt(sa ** 2 + sb ** 2 + e["boot_sd"] ** 2)
            z = e["delta"] / sig
            out[f"VDCs{w}{rw}"] = f"{100 * e['delta']:+.2f}"
            out[f"VSigCs{w}{rw}"] = f"{100 * sig:.2f}"
            out[f"VZCs{w}{rw}"] = f"{z:+.1f}"
            lines.append(f"{k} - {'run-1 fine-tuned' if rw == 'Ft' else 'run-1 probe'}: delta {100 * e['delta']:+.3f} pts, "
                         f"boot {100 * e['boot_sd']:.3f}, sigma {100 * sig:.3f}, delta/sigma {z:+.2f}")
    e = doc["diffs"]["ft1-lp1"]["accuracy"]
    sig = math.sqrt(sft ** 2 + slp ** 2 + e["boot_sd"] ** 2)
    out.update({"VCsFtOneAcc": f"{100 * ft[0]:.2f}", "VCsLpOneAcc": f"{100 * lp[0]:.2f}",
                "VDCsFtOneLp": f"{100 * e['delta']:+.2f}", "VZCsFtOneLp": f"{e['delta'] / sig:+.1f}"})
    lines.append(f"run-1 fine-tuned - run-1 probe: delta {100 * e['delta']:+.3f} pts, sigma {100 * sig:.3f}, "
                 f"delta/sigma {e['delta'] / sig:+.2f}; run SDs fine-tuned {100 * sft:.3f}, probe {100 * slp:.3f} pts")
    lines.insert(0, f"accuracy: head kept {100 * m['cs15-headkept']:.3f}%, head rate 1e-4 {100 * m['cs15-head1x']:.3f}%, "
                    f"run-1 fine-tuned {100 * ft[0]:.3f}%, run-1 probe {100 * lp[0]:.3f}%")
    return out, lines


def eps_at(rec: dict, eps_b: float) -> tuple[float, float]:
    """(signal efficiency at the stored ROC point nearest eps_b, its analytic variance): binomial on the signal jets
    plus the slope^2 term of the background jets through the cut, as mlst_results.table_tests' transfer-head rows."""
    c = rec["curve"]
    eb, s = np.array(c["eps_b"]), np.array(c["eps_s"])
    i = int(np.argmin(abs(np.log(eb) - math.log(eps_b))))
    if abs(eb[i] / eps_b - 1) > 0.01:
        raise SystemExit(f"FATAL: no stored ROC point at a background efficiency of {eps_b} (nearest {eb[i]})")
    slope = (s[i + 1] - s[i - 1]) / (eb[i + 1] - eb[i - 1])
    e = float(s[i])
    return e, e * (1 - e) / rec["n_s"] + slope ** 2 * eb[i] * (1 - eb[i]) / rec["n_b"]


def head_side(data: pathlib.Path, sig: str, model: str, eps_b: float) -> tuple[float, float]:
    """(a pretrained network's transfer-head signal efficiency at eps_b, its analytic variance): the mean over the
    network's head trainings and the mean of their variances, as mlst_results.table_tests' xbx_side
    (xbx/<signal>/<model>.json, signals.<signal>.head)."""
    heads = json.loads((XD.path(data, "xbx") / sig / f"{model}.json").read_text())["signals"][sig]["head"]
    ev = [eps_at(h, eps_b) for h in heads]
    return float(np.mean([e for e, _ in ev])), float(np.mean([v for _, v in ev]))


def scratch(data: pathlib.Path, XR, xfits: dict, scr: dict, coarse_runs: list) -> tuple[dict, list]:
    """The from-scratch resonance classifier run by run (seed, signal efficiency at 1% and 0.1% background, AUC,
    best epoch, its training record) and the 17-class transfer head minus it, sigma^2 = the two sides' run SD^2 plus
    their analytic test-sample terms (SC-2b's form, sides added)."""
    curves = json.loads((XD.path(data, "xbx_scratch_training") / CURVES).read_text())["runs"]
    out, lines = {}, []
    for sig, w in (("xbb", "Xbb"), ("xbs", "Xbs")):
        recs = scr.get(sig) or []
        if len(recs) != 3:
            raise SystemExit(f"FATAL: {sig}: {len(recs)} from-scratch runs")
        for k, r in enumerate(recs, 1):
            cv = curves[f"{sig}/s{k}"]
            if int(cv["manifest"]["ft_seed"]) != k or cv["first_nonfinite_epoch"] is not None:
                raise SystemExit(f"FATAL: {sig} s{k}: seed {cv['manifest']['ft_seed']} or a non-finite loss")
            best = cv["best_epoch"]["epoch"]
            n = cv["best_epoch"]["n_epochs"]
            # the failed-run rules of the one fine-tuning rule: no best check first or in the last 10% (FT-3), no
            # non-finite loss (FT-10); a run that breaks one is named here, never averaged in silently
            fail = best < 1 or best >= 0.9 * n
            out[f"V{w}ScratchS{WORD[k]}"] = f"{100 * eps_at(r, 0.01)[0]:.1f}"
            out[f"V{w}ScratchS{WORD[k]}Milli"] = f"{100 * eps_at(r, 0.001)[0]:.1f}"
            lines.append(f"{sig} from scratch s{k} (seed {k}): eps_S {100 * eps_at(r, 0.01)[0]:.2f}% at 1%, "
                         f"{100 * eps_at(r, 0.001)[0]:.2f}% at 0.1%; AUC {r['auc']:.4f}; best epoch {best} of {n}, "
                         f"best validation {cv['best_epoch']['metric']:.4f}, last {cv['val_metric'][-1]:.4f}; final "
                         f"train loss {cv['train_loss'][-1]:.4f}; GPU {cv['manifest']['gpu_device_name']}; "
                         f"{'FAILS the edge rule' if fail else 'passes the edge and divergence rules'}")
        for eb, ew in ((0.01, ""), (0.001, "Milli")):
            a = [head_side(data, sig, m, eb) for m in coarse_runs]
            b = [eps_at(r, eb) for r in recs]
            va, vb = [x for x, _ in a], [x for x, _ in b]
            boot = math.hypot(math.sqrt(float(np.mean([v for _, v in a]))), math.sqrt(float(np.mean([v for _, v in b]))))
            d = float(np.mean(va) - np.mean(vb))
            s = math.sqrt(_sd(va) ** 2 + _sd(vb) ** 2 + boot ** 2)
            out[f"VD{w}CoarseScratch{ew}"] = f"{100 * d:+.1f}"
            out[f"VSig{w}CoarseScratch{ew}"] = f"{100 * s:.1f}"
            out[f"VZ{w}CoarseScratch{ew}"] = f"{d / s:+.1f}"
            out[f"V{w}Scratch{ew}Pm"] = f"{100 * np.mean(vb):.2f} $\\pm$ {100 * _sd(vb):.2f}"
            lines.append(f"{sig} at {100 * eb:g}% background: 17 classes {100 * np.mean(va):.2f} +- {100 * _sd(va):.2f}, "
                         f"from scratch {100 * np.mean(vb):.2f} +- {100 * _sd(vb):.2f}; 17 - scratch {100 * d:+.2f} pts, "
                         f"sigma {100 * s:.2f} (run SDs {100 * _sd(va):.2f}, {100 * _sd(vb):.2f}; test term {100 * boot:.2f}), "
                         f"delta/sigma {d / s:+.2f}")
    return out, lines


def pretraining_val(data: pathlib.Path, run: str) -> tuple[float, float, int]:
    """(validation accuracy of the pretraining run at the epoch its checkpoint was taken (best70), at its last epoch,
    that epoch) from compute/<run>.json and ckpt_identity."""
    ep = json.loads((data / "compute" / f"{run}.json").read_text())["epochs"]
    ck = json.loads((data / "ckpt_identity/identity.json").read_text())["runs"][run]["best70"]
    e = int(ck.removeprefix("net_epoch-").removesuffix("_state.pt"))
    at = {x["epoch"]: x["val_acc"] for x in ep}
    return at[e], ep[-1]["val_acc"], e


def mass(data: pathlib.Path, lp_runs: dict) -> tuple[dict, list]:
    """The frozen JetClass-II accuracy of each run of the 17-class sets with and without the mass regression, with the
    pretraining run's own validation accuracy (on its 17 classes) at its checkpoint."""
    out, lines = {}, []
    for arm, w, runs in (("R16_Q1_MASS", "CoarseMass", lp_runs["R16_Q1_MASS"]), ("R16_Q1", "Coarse", lp_runs["R16_Q1"]),
                         ("L162_MASS", "ResMass", lp_runs["L162_MASS"]), ("L162", "Res", lp_runs["L162"])):
        for k, (m, v) in enumerate(runs, 1):
            pv, last, e = pretraining_val(data, m)
            out[f"VLpJcTwo{w}S{WORD[k]}"] = f"{100 * v:.1f}"
            out[f"VPreVal{w}S{WORD[k]}"] = f"{100 * pv:.2f}"
            lines.append(f"{arm} {m}: frozen JetClass-II accuracy {100 * v:.2f}%; pretraining validation accuracy "
                         f"{100 * pv:.3f}% at epoch {e} (the checkpoint), {100 * last:.3f}% at the last epoch")
    return out, lines


def recall_by_merge(R, root: pathlib.Path, docs: dict, runs: dict) -> tuple[dict, list]:
    """Mean over classes of the change of per-class recall (the arm's mean over runs minus 188 classes'), frozen
    JetClass-II, at 43 and 17 classes, by what the label set merges a class with: QCD classes; resonant classes merged
    with a decay that differs only in quark flavor, only in lepton flavor, with both kinds, or with neither."""
    q, lep = R._orbits(root)
    groups = R._groups(root)
    names = {int(r["jet_label"]): r["class_name"] for r in csv.DictReader((root / "configs/labelmaps/rung_label_maps.v1.csv").open())}
    ref = R.per_class_recall(docs, runs, "L188", "lp")
    out, lines = {}, []
    for arm, w in (("R42_Q1", "Mid"), ("R16_Q1", "Coarse")):
        g = groups[arm]
        rec = R.per_class_recall(docs, runs, arm, "lp")
        if len(rec) != 188 or len(ref) != 188 or any(len(v) != len(runs[arm]) for v in rec.values()):
            raise SystemExit(f"FATAL: per-class recall of {arm}: {len(rec)} classes")

        def merged(c, key_of):
            n = names[c]
            return n in key_of and any(b != n and key_of[b] == key_of[n] and g[b] == g[n] for b in key_of)
        kinds = {"Qcd": [], "Quark": [], "Lepton": [], "Both": [], "Neither": []}
        for c in rec:
            d = 100 * (float(np.mean(rec[c])) - float(np.mean(ref[c])))
            if names[c].startswith("label_QCD"):
                kinds["Qcd"].append(d)
                continue
            mq, ml = merged(c, q), merged(c, lep)
            kinds["Both" if mq and ml else "Quark" if mq else "Lepton" if ml else "Neither"].append(d)
        for k, v in kinds.items():
            out[f"VRecall{w}{k}"] = f"{float(np.mean(v)):.1f}" if v else "--"
            out[f"VRecall{w}{k}N"] = str(len(v))
        lines.append(f"{arm}: " + "; ".join(f"{k} {len(v)} classes, mean recall change {float(np.mean(v)):+.2f} pts"
                                            if v else f"{k} 0 classes" for k, v in kinds.items()))
    return out, lines


def label_only(root: pathlib.Path, maps: dict, counts: list) -> tuple[dict, list]:
    """The accuracy on the class-balanced JetClass-II test jets (counts: jets per class, by jet_label) of a classifier
    that knows each jet's group and picks one of the group's classes uniformly at random: sum over classes of
    n_c / |group(c)|, over the jets."""
    names = {int(r["jet_label"]): r["class_name"].removeprefix("label_")
             for r in csv.DictReader((root / "configs/labelmaps/rung_label_maps.v1.csv").open())}
    n = np.asarray(counts, dtype=float)
    out, lines = {}, []
    sets = [("L162", "Res"), ("R42_Q1", "Mid"), ("R16_Q1", "Coarse")] + [(c, f"RandP{WORD[int(c[-1])]}") for c in sorted(maps)
                                                                       if c.startswith("RAND2_p")]
    rand = []
    for arm, w in sets:
        g = maps[arm]
        size = {}
        for c in g.values():
            size[c] = size.get(c, 0) + 1
        acc = float(sum(n[k] / size[g[names[k]]] for k in names) / n.sum())
        out[f"VLabelOnly{w}"] = f"{100 * acc:.1f}"
        if arm.startswith("RAND2_p"):
            rand.append(acc)
        lines.append(f"{arm}: {len(size)} groups, label-only accuracy {100 * acc:.2f}% (groups/188 = {100 * len(size) / 188:.2f}%)")
    out["VLabelOnlyRand"] = f"{100 * float(np.mean(rand)):.1f}"
    lines.append(f"random groupings: mean {100 * float(np.mean(rand)):.2f}%, range {100 * min(rand):.2f}-{100 * max(rand):.2f}%")
    return out, lines


# PI 2026-11-30 (LEDGER 36): Rej50 of the pairs of Fig. 3(c), in its row order, signal = the pair's first-named side,
# background = its second (paired_bootstrap's r50 of the binary linear probe on the class-balanced test jets)
REJ50_PAIRS = (("bb_vs_cc", "Bb"), ("bc_vs_bq_cs", "Bc"), ("bbqq_vs_ccqq", "Bbqq"), ("gg_vs_qq", "Gg"),
               ("qcd_bb_vs_cc", "QcdBb"), ("qcd_b_vs_light", "QcdB"), ("qcd_c_vs_light", "QcdC"))
REJ50_SETS = (("L188", "Full"), ("L162", "Res"), ("R42_Q1", "Mid"), ("R16_Q1", "Coarse"), ("RAND_MERGED", "RandMerged"),
              ("RAND_APART", "RandApart"))
REJ50_FILE = {"gg_vs_qq": "bootstrap/l3_bs3/probe_jc2bal_pairs_gg_vs_qq.json"}
GG_EXPORT = "stats/ledger33_exports.json"
MIN_BKG_PASS = 20       # the curve families' min_bkg_pass: fewer background jets through the cut give a lower bound only


def _fmt(v: list) -> str:
    import make_tables as MT
    return MT.fmt_pm(float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else MT.fmt_one(float(v[0]))


def pairs_rej50(R, root: pathlib.Path, data: pathlib.Path, runs: dict) -> tuple[dict, str, list]:
    """(macros, the CSV for the figures, report lines) of Rej50 and AUC for each pair of Fig. 3(c) and label set: the
    four nested sets' runs, and the random groupings that merge the pair or keep it apart (mlst_results.merge_status;
    X->gg vs X->qq: the export's status), a grouping that merges part of a pair in neither. A run with fewer than
    MIN_BKG_PASS background jets through its cut (background count / Rej50) gives only Rej50 > background count /
    MIN_BKG_PASS; a cell with such a run prints that bound, and the CSV counts them (rej50_n_below_min)."""
    status = R.merge_status(root)
    gg = json.loads((data / GG_EXPORT).read_text())["gg_vs_qq"]["random_groupings"]
    out, rows, lines = {}, [], []
    # the working point, paired_bootstrap.EPS_S_R50 (the scorer of every value below), in percent
    import importlib.util
    spec = importlib.util.spec_from_file_location("paired_bootstrap", root / "experiments/STATS/paired_bootstrap.py")
    pb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pb)
    out["VRejFiftyEff"] = f"{100 * pb.EPS_S_R50:g}"
    for pair, pw in REJ50_PAIRS:
        doc = json.loads((data / REJ50_FILE.get(pair, f"bootstrap/l3_fixed/pairs_rej50_{pair}.json")).read_text())
        if sorted(doc["class_counts"]) != ["0", "1"]:
            raise SystemExit(f"FATAL: {pair}: not a binary task {doc['class_counts']}")
        bkg = int(doc["class_counts"]["0"])      # paired_bootstrap scores y == 1 as signal: the background is label 0
        floor = bkg / MIN_BKG_PASS
        st = {a: (gg[a]["status"] if pair == "gg_vs_qq" else status[a][pair]) for a in R.RAND}
        for net, sw in REJ50_SETS:
            if net.startswith("RAND_"):
                want = "merged" if net == "RAND_MERGED" else "apart"
                ms = [m for a in R.RAND if st[a] == want for m in runs[a]]
            else:
                ms = list(runs[net])
            if not ms:
                rows.append((pair, net, None, None, 0, 0, None, None, floor))
                continue
            miss = [m for m in ms if m not in doc["models"]]
            if miss:
                raise SystemExit(f"FATAL: {pair}: no Rej50 of {miss}")
            r50 = [doc["models"][m]["r50"]["value"] for m in ms]
            auc = [1 - doc["models"][m]["auc"]["one_minus_auc"] for m in ms]
            bound = sum(1 for v in r50 if bkg / v < MIN_BKG_PASS - 0.5)
            import make_tables as MT
            out[f"VRejFifty{pw}{sw}"] = f"$>${MT.fmt_int(round(floor))}" if bound else _fmt(r50)
            out[f"VRejFifty{pw}{sw}N"] = str(len(ms))
            rows.append((pair, net, float(np.mean(r50)), float(np.std(r50, ddof=1)) if len(r50) > 1 else None, len(ms),
                         bound, float(np.mean(auc)), float(np.std(auc, ddof=1)) if len(auc) > 1 else None, floor))
            lines.append(f"{pair} | {net}: Rej50 {np.mean(r50):.1f} (runs {', '.join(f'{v:.1f}' for v in r50)}), "
                         f"AUC {np.mean(auc):.5f}, {len(ms)} runs, {bound} with fewer than {MIN_BKG_PASS} background jets through the cut")
    fmt = lambda x: "" if x is None else f"{x:.6g}"  # noqa: E731
    csv_text = ("# Rej50 = 1 / (background efficiency) at 50% signal efficiency of the binary linear probe on the frozen\n"
                "# features, class-balanced JetClass-II test jets; signal = the pair's first-named side, background = its\n"
                "# second (e.g. bb_vs_cc: signal X->bb, background X->cc). Mean and SD over runs; random_merged / random_apart:\n"
                "# the random groupings that merge the pair / keep it apart, one run each. rej50_n_below_min: runs with fewer\n"
                "# than 20 background jets through the cut, whose Rej50 is only known to exceed rej50_floor (background count / 20);\n"
                "# where it is not 0, rej50_mean and rej50_sd are not measurements (use the floor). Written by the v2 build\n"
                "# (experiments/FIGS/v2_rev35.py pairs_rej50), PI 2026-11-30 (LEDGER 36).\n"
                "pair,label_set,rej50_mean,rej50_sd,n_runs,rej50_n_below_min,rej50_floor,auc_mean,auc_sd\n"
                + "".join(f"{p},{n},{fmt(a)},{fmt(b)},{c},{d},{fmt(g)},{fmt(e)},{fmt(f)}\n"
                          for p, n, a, b, c, d, e, f, g in rows))
    return out, csv_text, lines


# PI 2026-12-01 (LEDGER 37 1.3): Rej90 of the same pairs, sides and test jets (experiments/EVAL/pairs_rej90.py), mean and
# SD over runs (ddof 1); the random grouping one label set whose runs are its five groupings. The build stops if any run
# has fewer than MIN_BKG_PASS background jets through its cut (the PI's stop rule), so no Rej90 is ever a bound.
REJ90_SETS = (("L188", "Full"), ("L162", "Res"), ("R42_Q1", "Mid"), ("R16_Q1", "Coarse"), ("RAND", "Rand"))


def pairs_rej90(R, data: pathlib.Path, runs: dict) -> tuple[dict, str, str, list]:
    """(macros, the per-run CSV, the mean/SD CSV, report lines) of Rej90 for each pair of Fig. 3(c) and label set."""
    import make_tables as MT
    out, per, summ, lines = {}, [], [], []
    for pair, pw in REJ50_PAIRS:
        # pulled to pairs_rej90/<pair>.json, outside bootstrap/ (every file there is read as a bootstrap; LEDGER 37)
        doc = json.loads((data / f"pairs_rej90/{pair}.json").read_text())
        if doc["pair"] != pair or doc["eps_s"] != 0.9 or doc["signal"] != "y == 1":
            raise SystemExit(f"FATAL: pairs_rej90_{pair}.json is not this pair's Rej90 at 90%")
        for net, sw in REJ90_SETS:
            ms = [m for a in R.RAND for m in runs[a]] if net == "RAND" else list(runs[net])
            recs = [doc["models"][m] for m in ms]
            low = [(m, r["n_bkg_pass"]) for m, r in zip(ms, recs) if r["n_bkg_pass"] < MIN_BKG_PASS]
            if low:
                raise SystemExit(f"FATAL (LEDGER 37 1.3): {pair}, {net}: fewer than {MIN_BKG_PASS} background jets pass: {low}")
            v = [float(r["rej90"]) for r in recs]
            mean, sd = float(np.mean(v)), float(np.std(v, ddof=1))
            pm = MT.fmt_pm(mean, sd)
            out[f"VRejNinety{pw}{sw}"] = pm
            out[f"VRejNinetySd{pw}{sw}"] = pm.split("$\\pm$\\,")[-1]
            per += [(pair, net, m, r["rej90"], r["n_bkg_pass"]) for m, r in zip(ms, recs)]
            summ.append((pair, net, mean, sd, len(v), min(r["n_bkg_pass"] for r in recs)))
            lines.append(f"{pair} | {net}: Rej90 {mean:.4g} +- {sd:.2g} ({len(v)} runs: {', '.join(f'{x:.4g}' for x in v)}); "
                         f"background jets through the cut, min {min(r['n_bkg_pass'] for r in recs)}")
    head = ("# Rej90 = 1 / (background efficiency) at 90% signal efficiency of the binary linear probe on the frozen features,\n"
            "# class-balanced JetClass-II test jets; signal = the pair's first-named side, background = its second (e.g.\n"
            "# bb_vs_cc: signal X->bb, background X->cc). RAND: the random grouping, its runs the five groupings. Every run has at\n"
            "# least 20 background jets through its cut. Written by the v2 build (experiments/FIGS/v2_rev35.py pairs_rej90),\n"
            "# PI 2026-12-01 (LEDGER 37 1.3).\n")
    runs_csv = head + "pair,label_set,run,rej90,n_bkg_pass\n" + "".join(f"{p},{n},{m},{x:.6g},{k}\n" for p, n, m, x, k in per)
    mean_csv = (head + "# mean and SD over runs (ddof 1).\npair,label_set,rej90_mean,rej90_sd,n_runs,n_bkg_pass_min\n"
                + "".join(f"{p},{n},{a:.6g},{b:.6g},{c},{d}\n" for p, n, a, b, c, d in summ))
    return out, runs_csv, mean_csv, lines


# PI 2026-12-01 (LEDGER 37 1.11): Part E. Fine-tuned JetClass-II 1e6 accuracy of 188 and 17 classes, runs 1-3, under
# Table 3's recipe and with the new head at the backbone's rate (part_e/accuracy.json, experiments/EVAL/cell_accuracy.py);
# the 188 - 17 gap of run k pairs the two label sets' pretraining run k, as Table 3's runs; mean and SD (ddof 1) over the
# three runs, no bootstrap (LEDGER 37 item 1). The build stops unless the Table 3 cells of the file are Table 3's values.
PART_E = "part_e/accuracy.json"


def part_e(data: pathlib.Path, runs: dict, ft_vals) -> tuple[dict, list]:
    import make_tables as MT
    cells = json.loads((data / PART_E).read_text())["cells"]
    acc = {}
    for rec, rw in (("table", "Table"), ("head1x", "Head")):
        for arm, aw in (("L188", "Full"), ("R16_Q1", "Coarse")):
            ms = list(runs[arm])
            v = [cells[f"{rec}-{m}"]["accuracy"] for m in ms]
            if rec == "table":
                want = ft_vals("JetClass-II accuracy", arm)
                if not np.allclose(v, want, rtol=0, atol=2e-6):
                    raise SystemExit(f"FATAL: {PART_E}: Table 3 recipe, {arm}: {v} are not Table 3's {want}")
            if rec == "head1x" and any(cells[f"{rec}-{m}"]["recipe"]["head_lr_mult"] != "1.0" for m in ms):
                raise SystemExit(f"FATAL: {PART_E}: a head-rate cell of {arm} without the head at the backbone's rate")
            acc[(rw, aw)] = v
    out, lines = {}, []
    for (rw, aw), v in acc.items():
        out[f"VPartEAcc{rw}{aw}"] = MT.fmt_pm(100 * float(np.mean(v)), 100 * float(np.std(v, ddof=1)))
        lines.append(f"{rw} recipe, {aw}: accuracy per run {', '.join(f'{100 * x:.3f}' for x in v)}% -> "
                     f"{100 * np.mean(v):.3f} +- {100 * np.std(v, ddof=1):.3f}")
    for rw in ("Table", "Head"):
        g = [100 * (a - b) for a, b in zip(acc[(rw, "Full")], acc[(rw, "Coarse")])]
        out[f"VPartEGap{rw}"] = MT.fmt_pm(float(np.mean(g)), float(np.std(g, ddof=1)))
        lines.append(f"{rw} recipe, 188 - 17 by run: {', '.join(f'{x:.3f}' for x in g)} pts -> "
                     f"{np.mean(g):.3f} +- {np.std(g, ddof=1):.3f}")
    return out, lines


def check_names(out: dict) -> dict:
    """Every macro name a TeX command name: letters only."""
    bad = [k for k in out if not k.isalpha()]
    if bad:
        raise SystemExit(f"FATAL: macro names with other than letters: {bad}")
    return out


def macros(got: dict, maps: dict, runs: dict, lp_vals, ft_vals, root: pathlib.Path) -> tuple[dict, list]:
    """Every macro of the revision checks and the lines of their report (paper/journal/v2/tables/rev35.txt).
    lp_vals / ft_vals: f(column, arm) -> the run values Tables 2 and 3 print."""
    R = got["R"]
    data = root / "experiments/FIGS/data/v2"
    out, lines = {}, []
    o, ln = cs15(data, ft_vals("JetClass-II accuracy", "L188"), lp_vals("JetClass-II accuracy", "L188"))
    out.update(o); lines += ["## CS-15"] + ln
    xbx = got["summary_kw"].get("xbx") or {}
    o, ln = scratch(data, xbx["XR"], xbx["fits"], xbx.get("scr") or {}, runs["R16_Q1"])
    out.update(o); lines += ["## resonance benchmark from scratch"] + ln
    lp_runs = {a: list(zip(runs[a], lp_vals("JetClass-II accuracy", a))) for a in ("R16_Q1_MASS", "R16_Q1", "L162_MASS", "L162")}
    o, ln = mass(data, lp_runs)
    out.update(o); lines += ["## mass regression, frozen"] + ln
    docs = {"lp": json.loads((data / "perclass_recall/probe_jc2.json").read_text())}
    o, ln = recall_by_merge(R, root, docs, runs)
    out.update(o); lines += ["## per-class recall by merge"] + ln
    o, ln = label_only(root, maps, docs["lp"]["class_counts"])
    out.update(o); lines += ["## label-only reference"] + ln
    o, got["rej50_csv"], ln = pairs_rej50(R, root, data, runs)
    out.update(o); lines += ["## Rej50 of the Fig. 3(c) pairs"] + ln
    o, got["rej90_runs_csv"], got["rej90_csv"], ln = pairs_rej90(R, data, runs)
    out.update(o); lines += ["## Rej90 of the Fig. 3(c) pairs"] + ln
    o, ln = part_e(data, runs, ft_vals)
    out.update(o); lines += ["## Part E: the 188 - 17 gap under both fine-tuning recipes"] + ln
    import v2_rev38      # ledger 38 evidence E1, E2, E3, E10, E5: its report and CSVs into got["extra_files"]
    out.update(v2_rev38.macros(got, maps, runs, lp_vals, ft_vals, root)[0])
    return check_names(out), lines
