"""Evidence tasks of ledger 38 (review of final_fb0166f), read through the v2 build: every number a macro of numbers.tex,
the report lines in rev38.txt, two CSVs for the figures and the data release. Called by v2_rev35.macros.

  E1   per-class recall change of the 188-class linear probe by merge type, at 162, 43 and 17 classes, per seed
  E2   Rej90 of the seven pairs for every label set, the flavor-boundary groupings included; ratios to 188 classes;
       the random groupings merged against apart as ranges; a per-run CSV with each grouping's status
  E3   pair-level confusion of the 188-class probe, merged against apart, across the five random groupings
  E10  share of the class pairs the 17-class set merges that a random grouping keeps apart
  E5   per-seed paired differences between nested label sets (Tables 2 and 3), and the training-size CSV (Fig. 5)
"""
from __future__ import annotations

import ast
import csv
import json
import math
import pathlib
import re

import numpy as np

import xbx_data as XD

WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}
SETS = (("L188", "Full"), ("L162", "Res"), ("R42_Q1", "Mid"), ("R16_Q1", "Coarse"))
PAIRS = (("bb_vs_cc", "Bb"), ("bc_vs_bq_cs", "Bc"), ("bbqq_vs_ccqq", "Bbqq"), ("gg_vs_qq", "Gg"),
         ("qcd_bb_vs_cc", "QcdBb"), ("qcd_b_vs_light", "QcdB"), ("qcd_c_vs_light", "QcdC"))
HEAVY = ("bb_vs_cc", "bbqq_vs_ccqq", "qcd_bb_vs_cc", "qcd_b_vs_light")      # the brief's four heavy-flavor pairs
FLAV = (("FLAV_F0", "flavf0", "FlavZero"), ("FLAV_F1", "flavf1", "FlavOne"), ("FLAV_F1R", "flavf1r", "FlavOneR"))
KINDS = ("Qcd", "Quark", "Lepton", "Both", "Neither")


def _pm(mean: float, sd: float) -> str:
    import make_tables as MT
    return MT.fmt_pm(mean, sd)


def _names(root: pathlib.Path) -> dict:
    return {int(r["jet_label"]): r["class_name"]
            for r in csv.DictReader((root / "configs/labelmaps/rung_label_maps.v1.csv").open())}


def _kind(R, root: pathlib.Path):
    """f(arm, class index) -> its merge type under arm (mlst_results._orbits, _groups), as Fig. 3(a,b)."""
    q, lep = R._orbits(root)
    groups = R._groups(root)
    names = _names(root)

    def kind(arm, c):
        n, g = names[c], groups[arm]
        if n.startswith("label_QCD"):
            return "Qcd"
        mq = n in q and any(b != n and q[b] == q[n] and g[b] == g[n] for b in q)
        ml = n in lep and any(b != n and lep[b] == lep[n] and g[b] == g[n] for b in lep)
        return "Both" if mq and ml else "Quark" if mq else "Lepton" if ml else "Neither"
    return kind


def _seeds(runs: dict, a: str, b: str) -> list:
    """[(run of a, run of b)] of the same pretraining seed (the -s<k> suffix), as Table 3 pairs them: every run of a
    with b's run of its seed (the mass-regression sets have two seeds, their bases three)."""
    seed = lambda m: re.search(r"-s(\d+)$", m).group(1)  # noqa: E731
    sb = {seed(m): m for m in runs[b]}
    out = [(m, sb[seed(m)]) for m in runs[a] if seed(m) in sb]
    if len(out) != len(runs[a]) or len(out) < 2:
        raise SystemExit(f"FATAL: the runs of {a} and {b} do not pair by seed: {runs[a]} / {runs[b]}")
    return out


# ------------------------------------------------------------------ E1
def e1(R, root: pathlib.Path, data: pathlib.Path, runs: dict) -> tuple[dict, list]:
    """Per seed k: Delta recall_c = recall(arm, run k) - recall(188 classes, run k) for every class; per merge type its
    class count, mean Delta (mean +- SD over seeds of the per-seed mean over the type's classes), and its contribution
    to the accuracy loss, both as sum Delta / 188 (balanced classes) and as sum n_c Delta / N (the test set's own class
    counts, whose sum over types is the accuracy change itself). Also 43 -> 17 by the 17-class merge type."""
    doc = json.loads((data / "perclass_recall/probe_jc2.json").read_text())
    n = np.asarray(doc["class_counts"], dtype=float)
    kind = _kind(R, root)
    rec = lambda m: np.asarray(doc["models"][m]["recall"], dtype=float)  # noqa: E731
    acc = lambda m: float(doc["models"][m]["accuracy"])                  # noqa: E731
    out, lines = {}, []
    # 162 - 188 (ledger 38.1): the QCD classes become one label at 162 and stay one; the steps from 162 show what they
    # lose after their labels stop changing
    for arm, w, ref, rw in (("L162", "Res", "L188", "Full"), ("R42_Q1", "Mid", "L188", "Full"),
                            ("R16_Q1", "Coarse", "L188", "Full"), ("R16_Q1", "CoarseFromMid", "R42_Q1", "Mid"),
                            ("R42_Q1", "MidFromRes", "L162", "Res"), ("R16_Q1", "CoarseFromRes", "L162", "Res")):
        types = {k: [c for c in range(188) if kind(arm, c) == k] for k in KINDS}
        if ref != "L188":       # 43 -> 17: the classes the 17-class set newly merges with a quark-flavor counterpart
            qm = lambda a, c: kind(a, c) in ("Quark", "Both")  # noqa: E731
            types["QuarkNew"] = [c for c in range(188) if qm(arm, c) and not qm(ref, c)]
            types["NotQuarkNew"] = [c for c in range(188) if c not in types["QuarkNew"]]
        per = {k: [] for k in types}
        con = {k: [] for k in types}
        conw = {k: [] for k in types}
        tot, totw = [], []
        for s, (a, b) in enumerate(_seeds(runs, arm, ref)):
            d = 100 * (rec(a) - rec(b))
            for k, cs in types.items():
                per[k].append(float(np.mean(d[cs])) if cs else float("nan"))
                con[k].append(float(np.sum(d[cs]) / 188))
                conw[k].append(float(np.sum(n[cs] * d[cs]) / n.sum()))
            tot.append(float(np.sum(d) / 188))
            totw.append(float(np.sum(n * d) / n.sum()))
            if not math.isclose(totw[-1], 100 * (acc(a) - acc(b)), abs_tol=1e-5):
                raise SystemExit(f"FATAL: E1 {arm} - {ref} seed {s + 1}: recalls give {totw[-1]}, accuracies "
                                 f"{100 * (acc(a) - acc(b))}")
        for k in types:
            out[f"VEOne{w}{k}N"] = str(len(types[k]))
            if types[k]:
                out[f"VEOne{w}{k}Mean"] = _pm(float(np.mean(per[k])), float(np.std(per[k], ddof=1)))
                # four decimals, the source of the text's \\Tp macros (RW-T 6)
                out[f"VEOne{w}{k}MeanRaw"] = f"{np.mean(per[k]):.4f}" + r"\,$\pm$\," + f"{np.std(per[k], ddof=1):.4f}"
                out[f"VEOne{w}{k}Contrib"] = _pm(float(np.mean(con[k])), float(np.std(con[k], ddof=1)))
                out[f"VEOne{w}{k}ContribAcc"] = _pm(float(np.mean(conw[k])), float(np.std(conw[k], ddof=1)))
            lines.append(f"E1 {arm} - {ref} | {k}: {len(types[k])} classes; mean recall change "
                         + (f"{np.mean(per[k]):+.2f} +- {np.std(per[k], ddof=1):.2f} pts (per seed "
                            f"{', '.join(f'{x:+.2f}' for x in per[k])}); contribution sum/188 {np.mean(con[k]):+.3f} "
                            f"+- {np.std(con[k], ddof=1):.3f}, count-weighted {np.mean(conw[k]):+.3f} +- "
                            f"{np.std(conw[k], ddof=1):.3f} pts" if types[k] else "no class"))
        out[f"VEOne{w}Total"] = _pm(float(np.mean(tot)), float(np.std(tot, ddof=1)))
        out[f"VEOne{w}TotalAcc"] = _pm(float(np.mean(totw)), float(np.std(totw, ddof=1)))
        lines.append(f"E1 {arm} - {ref} | total: sum/188 {np.mean(tot):+.3f} +- {np.std(tot, ddof=1):.3f}, accuracy "
                     f"change {np.mean(totw):+.3f} +- {np.std(totw, ddof=1):.3f} pts (per seed "
                     f"{', '.join(f'{x:+.3f}' for x in totw)})")
        if arm == "R42_Q1":
            lep = [a + b for a, b in zip(con["Lepton"], con["Both"])]
            out["VEOneMidLeptonAllN"] = str(len(types["Lepton"]) + len(types["Both"]))
            out["VEOneMidLeptonAllContrib"] = _pm(float(np.mean(lep)), float(np.std(lep, ddof=1)))
            lines.append(f"E1 premise (a)/(b): classes merged with a lepton-flavor counterpart at 43 (lepton only + both): "
                         f"{len(types['Lepton']) + len(types['Both'])}; their contribution {np.mean(lep):+.3f} +- "
                         f"{np.std(lep, ddof=1):.3f} of the total {np.mean(tot):+.3f} pts (sum/188)")
    return out, lines


def column_places(all_vals: dict, out: dict) -> None:
    """RW-F 8 (user 2026-12-17): fixed decimals per column in table C2's upper block (the nested sets and the random
    groupings) and in table A3 (the flavor-boundary groupings): each pair's cells at one place, the rule of every
    other table (mlst_v2_tables.value_table: the most common PDG place of the column's rows, the larger on a tie)."""
    import mlst_v2_tables as MV
    groups = (tuple(SETS) + (("RAND", "Rand"),), tuple((a, w) for a, _, w in FLAV))
    for pw, vals in all_vals.items():
        for group in groups:
            st = {w: (float(np.mean(vals[a])), float(np.std(vals[a], ddof=1)))
                  for a, w in group if a in vals and len(vals[a]) > 1}
            got = [p for p in (MV._place(m, s) for m, s in st.values() if s) if p is not None]
            if not got:
                continue
            place = max(set(got), key=lambda p: (got.count(p), p))
            for w, (m, s) in st.items():
                out[f"VRejNinetyTab{pw}{w}"] = MV.pm_column(m, s, place)


# ------------------------------------------------------------------ E2
def _third_rej90(FT, data: pathlib.Path, pair: str, flav: dict, third: dict) -> dict:
    """{third run: its Rej90 record for pair} from its own file, which must hold that run alone and score the test jets
    of the two-run file."""
    out = {}
    for ms in third.values():
        for m in ms:
            f = FT.e38_file(data, pair, m)
            got = json.loads(f.read_text())["models"]
            if set(got) != {m}:
                raise SystemExit(f"FATAL: E2 {f} holds {sorted(got)}, not {m} alone")
            if {r["rows_sha256"] for r in flav.values()} != {got[m]["rows_sha256"]}:
                raise SystemExit(f"FATAL: E2 {f}: not the test jets of e38/rej90_flav_{pair}.json")
            out[m] = got[m]
    return out


def e2(R, root: pathlib.Path, data: pathlib.Path, runs: dict) -> tuple[dict, list, str]:
    """Rej90 for the seven pairs and every label set: the nested sets and the random groupings from pairs_rej90/, the
    flavor-boundary groupings from e38/rej90_flav_<pair>.json (runs 1 and 2), X->gg vs X->qq included (boot-e38gg,
    user 2026-12-12), and each grouping's third run from its own e38/rej90_flav_<pair>_<run>.json once flav_third finds
    every third run pulled (LEDGER 2026-12-21). Status from the label maps (mlst_results.merge_status; X->gg vs X->qq
    from the ledger 33 export, which has none for the flavor-boundary groupings: blank)."""
    import flav_third as FT
    import make_tables as MT
    third = FT.third(root, data)
    if FT.status(root, data):
        print(FT.status(root, data))
    status = R.merge_status(root)
    ggx = json.loads((data / "stats/ledger33_exports.json").read_text())["gg_vs_qq"]
    gg = {**ggx["status_of_label_sets"], **{a: r["status"] for a, r in ggx["random_groupings"].items()}}
    out, lines, rows, ratios, all_vals = {}, [], [], {}, {}
    for pair, pw in PAIRS:
        base = json.loads((data / f"pairs_rej90/{pair}.json").read_text())["models"]
        flav_f = data / f"e38/rej90_flav_{pair}.json"
        flav = json.loads(flav_f.read_text())["models"] if flav_f.exists() else None
        if third and flav is not None:
            flav = {**flav, **_third_rej90(FT, data, pair, flav, third)}
        st = lambda a: gg.get(a, "") if pair == "gg_vs_qq" else status[a][pair]  # noqa: E731
        vals = {}
        for arm, w in SETS:
            vals[arm] = [base[m]["rej90"] for m in runs[arm]]
            rows += [(pair, arm, m, st(arm), base[m]["rej90"], base[m]["n_bkg_pass"]) for m in runs[arm]]
        rand = {a: base[runs[a][0]]["rej90"] for a in R.RAND}
        rows += [(pair, a, runs[a][0], st(a), base[runs[a][0]]["rej90"], base[runs[a][0]]["n_bkg_pass"]) for a in R.RAND]
        vals["RAND"] = list(rand.values())
        for arm, _, w in FLAV:
            if flav is None:
                out[f"VRejNinetyTab{pw}{w}"] = "--"
                continue
            ms = list(runs[arm]) + third.get(arm, [])
            if not all(m in flav for m in ms):
                raise SystemExit(f"FATAL: E2 {flav_f} lacks runs of {arm}: {ms}")
            low = [(m, flav[m]["n_bkg_pass"]) for m in ms if flav[m]["n_bkg_pass"] < 20]
            if low:
                raise SystemExit(f"FATAL: E2 {pair} {arm}: fewer than 20 background jets pass: {low}")
            vals[arm] = [flav[m]["rej90"] for m in ms]
            rows += [(pair, arm, m, st(arm), flav[m]["rej90"], flav[m]["n_bkg_pass"]) for m in ms]
            out[f"VRejNinetyTab{pw}{w}"] = _pm(float(np.mean(vals[arm])), float(np.std(vals[arm], ddof=1)))
        for arm, w in SETS + (("RAND", "Rand"),):
            out[f"VRejNinetyTab{pw}{w}"] = _pm(float(np.mean(vals[arm])), float(np.std(vals[arm], ddof=1)))
        all_vals[pw] = vals
        ref = float(np.mean(vals["L188"]))
        for arm, w in SETS[1:] + (("RAND", "Rand"),) + tuple((a, w) for a, _, w in FLAV):
            if arm in vals:
                ratios[(pair, arm)] = float(np.mean(vals[arm])) / ref
                out[f"VRejNinetyRatio{pw}{w}"] = f"{ratios[(pair, arm)]:.2f}"
                # RW-C 3 (user 2026-12-15): the finest set's rejection over this set's, "falls by a factor of 14"
                out[f"VRejNinetyFactor{pw}{w}"] = f"{1 / ratios[(pair, arm)]:.0f}" if ratios[(pair, arm)] <= 0.1 else \
                    f"{1 / ratios[(pair, arm)]:.1f}"
        mg = [v for a, v in rand.items() if st(a) == "merged"]
        ap = [v for a, v in rand.items() if st(a) == "apart"]
        if pw == "Bb":      # 4.2: the groupings that merge bb with cc stay above the nested set that merges them too
            d, sigma = significance(mg, vals["R16_Q1"])
            if not d > 3 * sigma or not abs(np.mean(ap) - np.mean(mg)) < math.hypot(np.std(ap, ddof=1), np.std(mg, ddof=1)):
                raise SystemExit(f"FATAL: E2 bb vs cc: random groupings merged {mg}, apart {ap}, 17 classes {vals['R16_Q1']}")
        rng = lambda v: (f"{MT.fmt_one(min(v))}--{MT.fmt_one(max(v))}" if len(v) > 1  # noqa: E731
                         else MT.fmt_one(v[0]) if v else "--")
        out[f"VRejNinetyRand{pw}MergedRange"], out[f"VRejNinetyRand{pw}ApartRange"] = rng(mg), rng(ap)
        out[f"VRejNinetyRand{pw}MergedN"], out[f"VRejNinetyRand{pw}ApartN"] = str(len(mg)), str(len(ap))
        # RW-E a (user 2026-12-16): mean +- SD of the random groupings that merge the pair and of those that do not
        mpm = lambda v: _pm(float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else "--"  # noqa: E731
        out[f"VRejNinetyRand{pw}MergedPm"], out[f"VRejNinetyRand{pw}ApartPm"] = mpm(mg), mpm(ap)
        # RW-D: the counts as words for the text ("three of the five"; "Three ... reach")
        out[f"VRejNinetyRand{pw}MergedWord"], out[f"VRejNinetyRand{pw}ApartWord"] = MT.words(len(mg)), MT.words(len(ap))
        out[f"VRejNinetyRand{pw}MergedWordCap"] = MT.words(len(mg)).capitalize()
        lines.append(f"E2 {pair}: mean Rej90 " + ", ".join(f"{a} {np.mean(v):.4g}" for a, v in vals.items())
                     + "; ratio to 188: " + ", ".join(f"{a} {r:.3f}" for (p_, a), r in ratios.items() if p_ == pair)
                     + f"; random merged {[round(x, 1) for x in mg]}, apart {[round(x, 1) for x in ap]}, partly "
                     + f"{[round(v, 1) for a, v in rand.items() if st(a) == 'partly']}"
                     + ("; flavor-boundary runs " + ", ".join(f"{a} {[round(x, 1) for x in vals[a]]}" for a, _, _ in FLAV)
                        if flav is not None else "; MISSING: no stored probe of the flavor-boundary groupings"))
    column_places(all_vals, out)
    o, ln = rwd_factors(all_vals)
    out.update(o); lines += ln
    for arm in ("R42_Q1", "RAND"):
        r = [ratios[(p, arm)] for p in HEAVY]
        lines.append(f"E2 premise: {arm} / 188 on the four heavy-flavor pairs: {min(r):.3f}-{max(r):.3f} "
                     f"({', '.join(f'{p} {x:.3f}' for p, x in zip(HEAVY, r))})")
        out[f"VRejNinetyRatioHeavy{'Mid' if arm == 'R42_Q1' else 'Rand'}Range"] = f"{min(r):.2f}--{max(r):.2f}"
    head = ("# Rej90 per run (ledger 38, E2): 1 / background efficiency at 90% signal efficiency of the binary linear probe,\n"
            "# class-balanced JetClass-II test jets; signal = the pair's first-named side. status: whether the label set puts\n"
            "# the pair's two sides in one class (merged), in none (apart) or in part (partly); one run per random grouping.\n"
            "# Written by the v2 build (experiments/FIGS/v2_rev38.py e2).\n")
    csv_text = head + "pair,label_set,run,status,rej90,n_bkg_pass\n" + "".join(
        f"{p},{a},{m},{s},{x:.6g},{k}\n" for p, a, m, s, x, k in rows)
    return out, lines, csv_text


# RW-D (user 2026-12-16): ratios of mean Rej90 between two label sets, for the text's "a factor of"; one decimal, from
# the unrounded run values. (pair, numerator, denominator). BOTH_RUNS_ABOVE: the flavor-boundary comparisons the text
# states (the b-quark boundary above the random reassignment); the build stops if not. With two runs a grouping: both
# runs above both runs. With three (flav_third, LEDGER 2026-12-21): the difference of the means above three times its
# uncertainty (section 3.5, rule c), the uncertainty the runs' SDs (ddof 1) in quadrature, as Table E2 without a test
# sample (aux_diffs): there is no bootstrap of the flavor-boundary Rej90.
RWD_FACTORS = (("Bb", "R42_Q1", "RAND"), ("Bb", "RAND", "R16_Q1"), ("Bb", "L188", "R16_Q1"), ("Bb", "R42_Q1", "R16_Q1"),
               ("Bb", "L162", "R42_Q1"), ("QcdB", "R42_Q1", "R16_Q1"), ("QcdB", "RAND", "R16_Q1"),
               ("Bb", "FLAV_F1", "FLAV_F1R"), ("Bbqq", "FLAV_F1", "FLAV_F1R"), ("QcdBb", "FLAV_F1", "FLAV_F1R"),
               ("Bb", "FLAV_F1R", "FLAV_F0"), ("Bbqq", "FLAV_F1R", "FLAV_F0"), ("QcdBb", "FLAV_F1R", "FLAV_F0"))
RWD_WORD = {"L188": "Full", "L162": "Res", "R42_Q1": "Mid", "R16_Q1": "Coarse", "RAND": "Rand", "FLAV_F0": "FlavZero",
            "FLAV_F1": "FlavOne", "FLAV_F1R": "FlavOneR"}
BOTH_RUNS_ABOVE = (("Bb", "FLAV_F1", "FLAV_F1R"), ("Bbqq", "FLAV_F1", "FLAV_F1R"), ("QcdBb", "FLAV_F1", "FLAV_F1R"))


def rwd_factors(all_vals: dict) -> tuple[dict, list]:
    out, lines = {}, []
    for pw, a, b in RWD_FACTORS:
        f = float(np.mean(all_vals[pw][a])) / float(np.mean(all_vals[pw][b]))
        # one decimal below ten, whole numbers from ten ("a factor of 2.6", "14 times")
        out[f"VRejFactor{pw}{RWD_WORD[a]}Over{RWD_WORD[b]}"] = f"{f:.1f}" if f < 9.95 else f"{f:.0f}"
        lines.append(f"RWD factor {pw}: {a} / {b} = {f:.4f}")
    # abstract: the share of the QCD b vs light rejection lost when the QCD labels are merged (188 -> 162 classes)
    drop = 1 - float(np.mean(all_vals["QcdB"]["L162"])) / float(np.mean(all_vals["QcdB"]["L188"]))
    out["VRejDropQcdBFullResPct"] = f"{100 * drop:.0f}"
    lines.append(f"RWD drop QcdB: 1 - L162 / L188 = {drop:.4f}")
    for pw, a, b in BOTH_RUNS_ABOVE:
        va, vb = all_vals[pw][a], all_vals[pw][b]
        if len(va) == len(vb) == 2:
            if not min(va) > max(vb):
                raise SystemExit(f"FATAL: RWD {pw}: not every run of {a} {va} above every run of {b} {vb}")
            lines.append(f"RWD both runs {pw}: {a} {va} > {b} {vb}")
            continue
        d, sigma = significance(va, vb)
        if not d > 3 * sigma:
            raise SystemExit(f"FATAL: RWD {pw}: {a} - {b} = {d:.4g} +- {sigma:.3g} ({d / sigma:+.2f} sigma), not "
                             f"significantly above")
        lines.append(f"RWD {pw}: {a} - {b} = {d:.4g} +- {sigma:.3g} ({d / sigma:+.2f} sigma, {len(va)} and {len(vb)} runs)")
    return out, lines


def significance(a: list, b: list) -> tuple[float, float]:
    """(mean of a - mean of b, the runs' SDs in quadrature): two label sets' runs, unpaired."""
    return float(np.mean(a) - np.mean(b)), math.hypot(float(np.std(a, ddof=1)), float(np.std(b, ddof=1)))


def rwd_boundary(root: pathlib.Path) -> tuple[dict, list]:
    """RW-D section 3.2: what the two moves of the flavor-boundary partitions change, from the stored maps
    (configs/labelmaps/flavour_pair_map.v2.csv) and their construction record (flavour_pair.v2.json): classes moved out
    of the four-quark group and back, how many of the moved classes contain a b quark, and the pairs of four-quark
    classes that differ along one quark axis that each partition puts in different classes."""
    import ast
    import csv
    rows = list(csv.DictReader((root / "configs/labelmaps/flavour_pair_map.v2.csv").open()))
    rec = json.loads((root / "configs/labelmaps/flavour_pair.v2.json").read_text())
    q = rec["quark_axis_pairs"]
    q = ast.literal_eval(q) if isinstance(q, str) else q
    out, lines = {}, []
    for arm, w in (("FLAV_F1", "One"), ("FLAV_F1R", "OneR")):
        moved = [r for r in rows if r["FLAV_F0"] != r[arm]]
        orbit = rec["split_orbit"]
        out_ = [r for r in moved if r["orbit"] == orbit]
        back = [r for r in moved if r["orbit"] != orbit]
        nb = sum("b" in r["class_name"].removeprefix("label_X_YY_") for r in out_)
        out[f"VFlav{w}MovedN"], out[f"VFlav{w}BackN"], out[f"VFlav{w}MovedBN"] = str(len(out_)), str(len(back)), str(nb)
        sp = q["split"][arm]
        out[f"VFlav{w}SplitBc"], out[f"VFlav{w}SplitBl"], out[f"VFlav{w}SplitCl"] = (
            str(sp["b<->c"]), str(sp["b<->light"]), str(sp["c<->light"]))
        lines.append(f"RWD boundary {arm}: {len(out_)} classes of {orbit} moved ({nb} with b), {len(back)} moved back "
                     f"({sorted(r['class_name'] for r in back)}); split b-c {sp['b<->c']}, b-light {sp['b<->light']}, "
                     f"c-light {sp['c<->light']}")
    if (out["VFlavOneMovedN"], out["VFlavOneBackN"]) != (out["VFlavOneRMovedN"], out["VFlavOneRBackN"]):
        raise SystemExit("FATAL: RWD: the two boundary partitions do not move the same numbers of classes")
    back1 = {r["class_name"] for r in rows if r["FLAV_F0"] != r["FLAV_F1"] and r["orbit"] != rec["split_orbit"]}
    back2 = {r["class_name"] for r in rows if r["FLAV_F0"] != r["FLAV_F1R"] and r["orbit"] != rec["split_orbit"]}
    if back1 != back2:
        raise SystemExit("FATAL: RWD: the two boundary partitions move different classes back")
    if sum(q["split"]["FLAV_F0"].values()) != 0 or q["split"]["FLAV_F1R"]["b<->c"] != 0:
        raise SystemExit("FATAL: RWD: the no-boundary partition splits a quark-axis pair, or the random one a b-c pair")
    tol = re.search(r"^F1R_TOL = \((\d+), (\d+)\)", (root / "scripts/build_v2_arms.py").read_text(), re.M)
    out["VFlavOneRShareTol"] = f"{100 * int(tol[1]) / int(tol[2]):g}\\%"
    out["VFlavOrbitN"] = str(sum(r["orbit"] == rec["split_orbit"] for r in rows))
    # RW-D2: recount the quark-axis pairs of the split orbit from the maps (configs/labelmaps/axis_doses.v2.json rule:
    # two classes differ only along an axis when, after removing their common decay products, one side's remainder is
    # all of one kind and the other's all of the other; light = s or q) and stop on any disagreement with the record
    orbit = [r for r in rows if r["orbit"] == rec["split_orbit"]]
    toks = lambda r: list(r["class_name"].removeprefix("label_X_YY_"))   # noqa: E731  (single-letter quark tokens)
    kinds = {"b<->c": ({"b"}, {"c"}), "b<->light": ({"b"}, {"s", "q"}), "c<->light": ({"c"}, {"s", "q"})}

    def on_axis(a, b, x, y):
        ra, rb = list(a), list(b)
        for t in a:
            if t in rb:
                rb.remove(t)
                ra.remove(t)
        return bool(ra) and len(ra) == len(rb) and (set(ra) <= x and set(rb) <= y or set(ra) <= y and set(rb) <= x)
    for ax, (x, y) in kinds.items():
        pairs = [(a, b) for i, a in enumerate(orbit) for b in orbit[i + 1:] if on_axis(toks(a), toks(b), x, y)]
        if len(pairs) != q["in_split_orbit"][ax]:
            raise SystemExit(f"FATAL: RWD: {len(pairs)} {ax} pairs in the orbit, the record {q['in_split_orbit'][ax]}")
        out[f"VFlavOrbitPairs{''.join(w.capitalize() for w in ax.replace('<->', ' ').split())}"] = str(len(pairs))
        for arm in ("FLAV_F0", "FLAV_F1", "FLAV_F1R"):
            n = sum(a[arm] != b[arm] for a, b in pairs)
            if n != q["split"][arm][ax]:
                raise SystemExit(f"FATAL: RWD: {arm} splits {n} {ax} pairs, the record {q['split'][arm][ax]}")
        lines.append(f"RWD pairs {ax}: {len(pairs)} in the orbit; split F0 {q['split']['FLAV_F0'][ax]}, "
                     f"F1 {q['split']['FLAV_F1'][ax]}, F1R {q['split']['FLAV_F1R'][ax]} (recounted)")
    # the moved groups' realised shares of the training jets before and after (configs/labelmaps/realised_native_shares)
    sh = json.loads((root / "configs/labelmaps/realised_native_shares.v2.json").read_text())
    share = dict(zip(sh["class_name"], sh["share"]))
    src, dst = str(rec["group_A"]), str(rec["group_B"])
    for arm, w in (("FLAV_F0", "Zero"), ("FLAV_F1", "One"), ("FLAV_F1R", "OneR")):
        for g, gw in ((src, "Src"), (dst, "Dst")):
            v = 100 * sum(share[r["class_name"]] for r in rows if r[arm] == g)
            out[f"VFlav{w}Share{gw}Pct"] = f"{v:.2f}"
            out[f"VFlav{w}Classes{gw}"] = str(sum(r[arm] == g for r in rows))
        lines.append(f"RWD shares {arm}: group {src} {out[f'VFlav{w}ShareSrcPct']}% ({out[f'VFlav{w}ClassesSrc']} classes), "
                     f"group {dst} {out[f'VFlav{w}ShareDstPct']}% ({out[f'VFlav{w}ClassesDst']} classes)")
    gg = sorted(r["class_name"] for r in rows if "gg" in r["class_name"] and r["class_name"].startswith("label_X_YY_")
                and any(r[a] in (src, dst) for a in ("FLAV_F0", "FLAV_F1", "FLAV_F1R")))
    lines.append(f"RWD gluon four-parton classes in the moved groups: {gg}")
    return out, lines


def rwd_steps(lp_vals) -> tuple[dict, list]:
    """RW-D: the linear-probe accuracy on the 188 classes, step by step down the nested sets (finer minus coarser,
    same seed), mean +- SD of the per-seed differences in points (four decimals for the text macros)."""
    col, out, lines = "JetClass-II accuracy", {}, []
    for a, b, w in (("L188", "L162", "FullRes"), ("L162", "R42_Q1", "ResMid"), ("R42_Q1", "R16_Q1", "MidCoarse")):
        d = [100 * (x - y) for x, y in zip(lp_vals(col, a), lp_vals(col, b))]
        out[f"VStepLpJcTwo{w}Raw"] = f"{np.mean(d):.4f}" + r"\,$\pm$\," + f"{np.std(d, ddof=1):.4f}"
        lines.append(f"RWD step {a} - {b}: {np.mean(d):+.3f} +- {np.std(d, ddof=1):.3f} pts")
    # random schemes minus the 43-class scheme: no seed partners, so the two sets' SDs combined in quadrature
    rnd = [100 * x for x in lp_vals(col, "RAND")]
    mid = [100 * x for x in lp_vals(col, "R42_Q1")]
    d, sd = np.mean(rnd) - np.mean(mid), float(np.hypot(np.std(rnd, ddof=1), np.std(mid, ddof=1)))
    out["VDiffLpJcTwoRandMidRaw"] = f"{d:.4f}" + r"\,$\pm$\," + f"{sd:.4f}"
    lines.append(f"RWD random - 43: {d:+.3f} +- {sd:.3f} pts; random runs {[round(x, 2) for x in rnd]}, "
                 f"43 runs {[round(x, 2) for x in mid]}")
    return out, lines


# ------------------------------------------------------------------ E2 fine-tuned (user 2026-12-15, RW-T 5)
FT_PAIRS_DIR = "curves_v2/pairs188_ft"      # experiments/FT/roc_points.py pairs188 --mode ft (job pairs188-ft-raunav)
FT_SCRATCH = ("scratch-s1", "scratch-s2", "scratch-s3")


def e2ft(R, data: pathlib.Path, runs: dict) -> tuple[dict, list]:
    """Rej90 of the seven pairs after fine-tuning on 10^6 JetClass-II jets: each run's 188-way output on the
    class-balanced test jets of the probes, g_a/(g_a+g_b) of a side's summed softmax, read at 90% signal efficiency off
    its curve. A run where fewer than 20 background jets pass gives only the limit n_background/20, and the cell then
    prints '>' the smallest such limit, without a spread (the lower-bound rule of the pair figures)."""
    d = data / FT_PAIRS_DIR
    docs = {f.stem: json.loads(f.read_text()) for f in d.glob("*.json")}
    arms = SETS + (("RAND", "Rand"),) + (("SCRATCH", "Scratch"),)
    members = {**{a: list(runs[a]) for a, _ in SETS}, "RAND": [runs[a][0] for a in R.RAND], "SCRATCH": list(FT_SCRATCH)}
    lack = sorted(m for ms in members.values() for m in ms if m not in docs)
    if lack:
        raise SystemExit(f"FATAL: {d} lacks {lack}")
    if len({json.dumps(x["eps_grid"]) for x in docs.values()}) != 1:
        raise SystemExit(f"FATAL: {d}: the docs differ in eps_grid")
    out, lines = {}, []
    for pair, pw in PAIRS:
        have = [pair in docs[m]["curves"] for ms in members.values() for m in ms]
        if not any(have):           # a pair the fine-tuned read-out does not score (X->gg vs X->qq): a dash
            out.update({f"VRejNinetyFt{pw}{w}": "--" for _, w in arms})
            lines.append(f"E2ft {pair}: not in {FT_PAIRS_DIR}, printed --")
            continue
        if not all(have):
            raise SystemExit(f"FATAL: {d} {pair}: in some docs only")
        if len({docs[m]["curves"][pair]["label_sha256"] for ms in members.values() for m in ms}) != 1:
            raise SystemExit(f"FATAL: {d} {pair}: not one set of test jets")
        for arm, w in arms:
            got = []
            for m in members[arm]:
                c, g = docs[m]["curves"][pair], docs[m]["eps_grid"]
                i = min(range(len(g)), key=lambda k: abs(g[k] - 0.9))
                if abs(g[i] - 0.9) > 1e-9:
                    raise SystemExit(f"FATAL: {d}/{m}: no 0.9 in eps_grid")
                r, n = c["rejection"][i], c["n_bkg_pass"][i]
                got.append((r if r is not None and n >= 20 else None, c["n_background"] / 20))
            if all(r is not None for r, _ in got):
                v = [r for r, _ in got]
                out[f"VRejNinetyFt{pw}{w}"] = _pm(float(np.mean(v)), float(np.std(v, ddof=1)))
            else:
                out[f"VRejNinetyFt{pw}{w}"] = f"$>${min(lim for _, lim in got):.0f}"
            lines.append(f"E2ft {pair} {arm}: " + ", ".join("limit" if r is None else f"{r:.4g}" for r, _ in got)
                         + f" -> {out[f'VRejNinetyFt{pw}{w}']}")
    return out, lines


# RW-C 1a (user 2026-12-15): both modes with one read-out on the same class-balanced test jets: the 188-way output of the
# linear probe on the frozen features and of the fine-tuned network, g_a/(g_a+g_b) of a side's summed softmax
# (experiments/FT/roc_points.py pairs188, job pairs188-rwc-raunav). Per pair and label set: the signal efficiency at 1%
# background efficiency, which no model saturates, and Rej90 only where every run has at least 20 background jets passing.
SAME_DIRS = {"Lp": "curves_v2/pairs188_probe_rwc", "Ft": "curves_v2/pairs188_ft_rwc"}
EFF_KEY = "eps_s_at_eps_b_0.01"


def e2same(R, data: pathlib.Path, runs: dict) -> tuple[dict, list]:
    arms = SETS + (("RAND", "Rand"),)
    members = {**{a: list(runs[a]) for a, _ in SETS}, "RAND": [runs[a][0] for a in R.RAND]}
    out, lines, sha = {}, [], {}
    for mode, rel in SAME_DIRS.items():
        d = data / rel
        if not (d / "DONE").exists():        # a preview build before the read-out lands; the text cites none of these yet
            lines.append(f"E2same: {d} not in yet")
            continue
        docs = {f.stem: json.loads(f.read_text()) for f in d.glob("*.json")}
        mem = {**members, **({"SCRATCH": list(FT_SCRATCH)} if mode == "Ft" else {})}
        lack = sorted(m for ms in mem.values() for m in ms if m not in docs)
        if lack:
            raise SystemExit(f"FATAL: {d} lacks {lack}")
        for pair, pw in PAIRS:
            if len({docs[m]["curves"][pair]["label_sha256"] for ms in mem.values() for m in ms}) != 1:
                raise SystemExit(f"FATAL: {d} {pair}: not one set of test jets")
            sha.setdefault(pair, set()).add(docs[mem["L188"][0]]["curves"][pair]["label_sha256"])
            for arm, w in arms + ((("SCRATCH", "Scratch"),) if mode == "Ft" else ()):
                cs = [(docs[m]["curves"][pair], docs[m]["eps_grid"]) for m in mem[arm]]
                eff = [100 * c[EFF_KEY] for c, _ in cs]
                out[f"VEffOne{mode}{pw}{w}"] = rf"{np.mean(eff):.1f}\,$\pm$\,{np.std(eff, ddof=1):.1f}"
                rej = []
                for c, g in cs:
                    i = min(range(len(g)), key=lambda k: abs(g[k] - 0.9))
                    rej.append(c["rejection"][i] if c["rejection"][i] is not None and c["n_bkg_pass"][i] >= 20 else None)
                ok = all(r is not None for r in rej)
                out[f"VRejSame{mode}{pw}{w}"] = _pm(float(np.mean(rej)), float(np.std(rej, ddof=1))) if ok else "--"
                lines.append(f"E2same {mode} {pair} {arm}: eps_s(1%) {', '.join(f'{x:.2f}' for x in eff)}; Rej90 "
                             + ", ".join("<20 pass" if r is None else f"{r:.4g}" for r in rej))
    bad = [p for p, v in sha.items() if len(v) != 1]
    if bad:
        raise SystemExit(f"FATAL: E2same: the probe and fine-tuned read-outs score different jets for {bad}")
    if all((data / rel / "DONE").exists() for rel in SAME_DIRS.values()):
        o, ln = e2same_diffs(data, runs)
        out.update(o)
        lines += ln
    return out, lines


# The same read-out for the self-supervised model's linear probe on the mean particle token (--mode pooled), for the
# attentive probe (roc_points.py pairs188 --mode attn, every label set, the random groupings,
# the untrained network and the self-supervised model) and for the self-supervised model fine-tuned on 10^6 JetClass-II
# jets (pairs188 --mode ft into pairs188_ft_ssl): macros VEffOne<mode><pair><row> and VRejSame<mode><pair><row> as
# e2same's, mode Lp, Attn or Ft, row Ssl for the self-supervised model, Init for the untrained network (a row only when
# every run of it is in). ssl: the self-supervised runs (v2_ssl.ssl_runs by default); with none, the attentive probe alone.
# A family not pulled is left out.
MORE_DIRS = (("Lp", "curves_v2/pairs188_pooled"), ("Attn", "curves_v2/pairs188_attn"), ("Ft", "curves_v2/pairs188_ft_ssl"))


def e2more(R, root: pathlib.Path, data: pathlib.Path, runs: dict, ssl: list | None = None) -> tuple[dict, list]:
    import v2_ssl
    ssl = v2_ssl.ssl_runs(root) if ssl is None else ssl
    out, lines = {}, []
    for mode, rel in MORE_DIRS:
        if mode != "Attn" and not ssl:
            continue
        d = data / rel
        docs = {f.stem: json.loads(f.read_text()) for f in d.glob("*.json")}
        if not docs:
            continue
        mem = {"SSL": ssl} if mode != "Attn" else {**{a: list(runs[a]) for a, _ in SETS},
                                                   "RAND": [runs[a][0] for a in R.RAND]}
        lack = sorted(m for ms in mem.values() for m in ms if m not in docs)
        if lack:
            raise SystemExit(f"FATAL: {d} lacks {lack}")
        if mode == "Attn":
            mem.update({k: ms for k, ms in (("SSL", ssl), ("INIT", list(R.INIT_BN_MODELS)))
                        if ms and all(m in docs for m in ms)})
        ref = json.loads((data / SAME_DIRS["Lp"] / "mtx-l188-s1.json").read_text())["curves"]
        words = {**dict(SETS), "RAND": "Rand", "SSL": "Ssl", "INIT": "Init"}
        for pair, pw in PAIRS:
            if {docs[m]["curves"][pair]["label_sha256"] for ms in mem.values() for m in ms} != {ref[pair]["label_sha256"]}:
                raise SystemExit(f"FATAL: {d} {pair}: not the test jets of {SAME_DIRS['Lp']}")
            for arm, ms in mem.items():
                cs = [(docs[m]["curves"][pair], docs[m]["eps_grid"]) for m in ms]
                eff = [100 * c[EFF_KEY] for c, _ in cs]
                out[f"VEffOne{mode}{pw}{words[arm]}"] = rf"{np.mean(eff):.1f}\,$\pm$\,{np.std(eff, ddof=1):.1f}"
                rej = []
                for c, g in cs:
                    i = min(range(len(g)), key=lambda k: abs(g[k] - 0.9))
                    rej.append(c["rejection"][i] if c["rejection"][i] is not None and c["n_bkg_pass"][i] >= 20 else None)
                ok = all(r is not None for r in rej)
                out[f"VRejSame{mode}{pw}{words[arm]}"] = _pm(float(np.mean(rej)), float(np.std(rej, ddof=1))) if ok else "--"
                lines.append(f"E2 {rel} {pair} {arm}: eps_s(1%) {', '.join(f'{x:.2f}' for x in eff)}; Rej90 "
                             + ", ".join("<20 pass" if r is None else f"{r:.4g}" for r in rej))
    return out, lines


# the differences section 4.2 states: (mode, pair, label set) significant (|mean| > 3 SD of the per-seed differences)
SAME_SIGNIFICANT = {("Lp", p, w) for p in ("Bb", "Bbqq", "QcdBb") for w in ("Coarse",)} | \
                   {("Ft", p, w) for p in ("Bb", "Bbqq", "QcdBb") for w in ("Coarse",)}
SAME_NOT_SIGNIFICANT = {("Ft", p, "Mid") for p in ("Bb", "Bbqq", "QcdBb")}


def e2same_diffs(data: pathlib.Path, runs: dict) -> tuple[dict, list]:
    """Per seed, the 43- and 17-class models' signal efficiency at 1% background minus the 188-class model's, both
    modes; mean +- SD over seeds in points, four decimals for the text macros. The build stops when a difference the
    text calls significant (SAME_SIGNIFICANT) is not, or one it calls level (SAME_NOT_SIGNIFICANT) is."""
    out, lines = {}, []
    for mode, rel in SAME_DIRS.items():
        eff = lambda m, pair: 100 * json.loads((data / rel / f"{m}.json").read_text())["curves"][pair][EFF_KEY]  # noqa: E731
        for pair, pw in PAIRS:
            for arm, w in (("R42_Q1", "Mid"), ("R16_Q1", "Coarse")):
                d = [eff(a, pair) - eff(b, pair) for a, b in zip(runs[arm], runs["L188"])]
                m, sd = float(np.mean(d)), float(np.std(d, ddof=1))
                out[f"VEffOneDiff{mode}{pw}{w}Raw"] = f"{m:.4f}" + r"\,$\pm$\," + f"{sd:.4f}"
                sig = abs(m) > 3 * sd
                if (mode, pw, w) in SAME_SIGNIFICANT and not sig or (mode, pw, w) in SAME_NOT_SIGNIFICANT and sig:
                    raise SystemExit(f"FATAL: E2same {mode} {pair} {w} - 188: {m:+.3f} +- {sd:.3f} contradicts the text")
                lines.append(f"E2same diff {mode} {pair} {w}-188: {m:+.3f} +- {sd:.3f} pts ({'significant' if sig else 'not'})")
    return out, lines


# ------------------------------------------------------------------ E3, E10
HALF = 0.5      # E3: half a jet added to every confusion count, so that a pair no jet confuses has a finite log ratio


def e3(R, root: pathlib.Path, data: pathlib.Path, runs: dict) -> tuple[dict, list]:
    """For each random grouping g (each its own pretraining seed) and resonant pair (i, j) of the 188-class probe on the
    frozen features: c_g(i, j) = (P_ij + P_ji) / 2, P_ij = (n_ij + 1/2) / n_i the share of class i's test jets assigned
    to class j (argmax), half a jet added to every count. A pair merged in at least one grouping and apart in at least
    one is its own control: log of the mean c over the groupings that merge it over the mean c over those that keep it
    apart. Median and interquartile range over pairs; all resonant pairs, those that differ only in quark flavor (one
    orbit of flavour_pair_map.v2.csv), and those with at least one confused jet in some grouping."""
    f = data / "e38/confusion_rand.json"
    if not f.exists():
        raise SystemExit(f"FATAL: E3 needs {f}")
    conf = json.loads(f.read_text())["models"]
    names = _names(root)
    groups = R._groups(root)
    q, _ = R._orbits(root)
    res = [c for c in range(188) if not names[c].startswith("label_QCD")]
    cnt = {a: np.asarray(conf[runs[a][0]]["counts"], dtype=float) for a in R.RAND}
    sets = {"All": [], "Heavy": [], "Seen": []}
    for x, i in enumerate(res):
        for j in res[x + 1:]:
            ni, nj = names[i], names[j]
            mg = [a for a in R.RAND if groups[a][ni] == groups[a][nj]]
            ap = [a for a in R.RAND if groups[a][ni] != groups[a][nj]]
            if not mg or not ap:
                continue
            c = {a: ((m[i, j] + HALF) / m[i].sum() + (m[j, i] + HALF) / m[j].sum()) / 2 for a, m in cnt.items()}
            v = math.log(float(np.mean([c[a] for a in mg])) / float(np.mean([c[a] for a in ap])))
            sets["All"].append(v)
            if ni in q and nj in q and q[ni] == q[nj]:
                sets["Heavy"].append(v)
            if any(m[i, j] + m[j, i] > 0 for m in cnt.values()):
                sets["Seen"].append(v)
    out, lines = {}, []
    for w, v in sets.items():
        p25, p50, p75 = (float(np.percentile(v, p)) for p in (25, 50, 75))
        out[f"VEThree{w}N"] = f"{len(v):,}".replace(",", "{,}")
        out[f"VEThree{w}Median"] = f"{p50:.2f}"
        out[f"VEThree{w}Iqr"] = f"{p25:.2f} to {p75:.2f}"
        out[f"VEThree{w}MedianRatio"] = f"{math.exp(p50):.2f}"
        out[f"VEThree{w}ShareHigher"] = f"{100 * float(np.mean(np.asarray(v) > 0)):.0f}"
        lines.append(f"E3 {w}: {len(v)} pairs merged in at least one random grouping and apart in another; median "
                     f"log(merged/apart) {p50:+.3f} (ratio {math.exp(p50):.2f}), IQR {p25:+.3f} to {p75:+.3f}; more "
                     f"confusion when merged in {100 * np.mean(np.asarray(v) > 0):.1f}% of pairs")
    # E10: the resonant pairs the 17-class set merges, and the share each random grouping keeps apart
    merged17 = [(names[i], names[j]) for x, i in enumerate(res) for j in res[x + 1:]
                if groups["R16_Q1"][names[i]] == groups["R16_Q1"][names[j]]]
    shares = []
    for k, a in enumerate(R.RAND, 1):
        s = float(np.mean([groups[a][u] != groups[a][v] for u, v in merged17]))
        shares.append(s)
        out[f"VETenShareP{WORD[k]}"] = f"{100 * s:.0f}"
    out["VETenPairs"] = f"{len(merged17):,}".replace(",", "{,}")
    out["VETenShareMean"] = f"{100 * float(np.mean(shares)):.0f}"
    out["VETenShareRange"] = f"{100 * min(shares):.0f}--{100 * max(shares):.0f}"
    lines.append(f"E10: {len(merged17)} resonant pairs merged by the 17-class set; share in different random groups "
                 f"{', '.join(f'{100 * s:.1f}%' for s in shares)}, mean {100 * np.mean(shares):.1f}%")
    return out, lines


# ------------------------------------------------------------------ E5
COLS = (("JetClass-II accuracy", "JcTwoAcc", 100), ("JetClass accuracy", "JcOneAcc", 100), ("top accuracy", "TopAcc", 100),
        ("top Rej30%", "TopRej", 1), ("quark/gluon accuracy", "QgAcc", 100), ("quark/gluon Rej30%", "QgRej", 1))
DIFFS = (("L162", "L188", "ResFull"), ("R42_Q1", "L188", "MidFull"), ("R16_Q1", "L188", "CoarseFull"),
         ("R42_Q1", "L162", "MidRes"), ("R16_Q1", "R42_Q1", "CoarseMid"), ("L162_MASS", "L162", "ResMassRes"),
         ("R16_Q1_MASS", "R16_Q1", "CoarseMassCoarse"))


def e5(R, got: dict, runs: dict, lp_vals, ft_vals) -> tuple[dict, list, str]:
    """Differences between label sets taken between runs of the same pretraining seed, mean +- SD (ddof 1) over the seed
    pairs; accuracies in points. lp_vals / ft_vals return the runs in runs[arm]'s order. The training-size figure's
    per-run CSV: fine-tuned JetClass-II and JetClass accuracy at each training size, each run beside the 188-class run of
    its seed."""
    out, lines = {}, []
    for mode, get in (("Lp", lp_vals), ("Ft", ft_vals)):
        for col, cw, scale in COLS:
            for a, b, dw in DIFFS:
                try:
                    va, vb = dict(zip(runs[a], get(col, a))), dict(zip(runs[b], get(col, b)))
                except (SystemExit, KeyError) as e:
                    lines.append(f"E5 {mode} {col} {a} - {b}: MISSING ({e})")
                    continue
                d = [scale * (va[x] - vb[y]) for x, y in _seeds(runs, a, b)]
                out[f"VPd{mode}{cw}{dw}"] = _pm(float(np.mean(d)), float(np.std(d, ddof=1)))
                lines.append(f"E5 {mode} {col} {a} - {b}: per seed {', '.join(f'{x:+.4g}' for x in d)} -> "
                             f"{np.mean(d):+.4g} +- {np.std(d, ddof=1):.2g}")
    per = got["summary"][3]
    rows = []
    for key, task, kw in (("jc2", "JetClass-II", "JcTwo"), ("jc1", "JetClass", "JcOne")):
        for n in R._sizes(per, key):
            g = R.summary_ft(per, key, n, "accuracy")
            for arm, w in SETS:
                pairs = _seeds(runs, arm, "L188")
                v = {m: g(m) for m in runs[arm] + runs["L188"]}
                if None in v.values():
                    lines.append(f"E5 size {task} n={n} {arm}: MISSING runs "
                                 f"{[m for m, x in v.items() if x is None]}")
                    continue
                d = [100 * (v[x] - v[y]) for x, y in pairs]
                rows += [(task, n, arm, x, 100 * v[x], dx) for (x, _), dx in zip(pairs, d)]
                if arm != "L188":
                    out[f"VPdSize{kw}{w}Full{_nword(n)}"] = _pm(float(np.mean(d)), float(np.std(d, ddof=1)))
                    lines.append(f"E5 size {task} n={n} {arm} - L188: per seed {', '.join(f'{x:+.3f}' for x in d)} -> "
                                 f"{np.mean(d):+.3f} +- {np.std(d, ddof=1):.3f} pts")
    head = ("# Fine-tuned accuracy (%) against the number of training jets, per run (ledger 38, E5): diff_to_188_same_seed =\n"
            "# this run minus the 188-class run of the same pretraining seed, in points. Written by the v2 build\n"
            "# (experiments/FIGS/v2_rev38.py e5).\n")
    csv_text = head + "task,n_train,label_set,run,accuracy,diff_to_188_same_seed\n" + "".join(
        f"{t},{n},{a},{m},{x:.6g},{d:.6g}\n" for t, n, a, m, x, d in rows)
    return out, lines, csv_text


def _nword(n: int) -> str:
    """A training size in letters: its digits before the trailing zeros (omitted for a lone one), E and the number of
    trailing zeros; 10_000 -> EFour, 300_000 -> ThreeEFive, 1_200_000 -> OneTwoEFive."""
    words = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
    s = str(n).rstrip("0")
    return ("" if s == "1" else "".join(words[int(c)] for c in s)) + "E" + words[len(str(n)) - len(s)]


def captions(data: pathlib.Path, runs: dict, rand: tuple) -> tuple[dict, list]:
    """Caption facts (ledger 38, coordinator): the jets in the mass window of the resonance benchmark, from every stored
    benchmark output (one value each, or the build stops), and the validation accuracy on their own classes of the
    17-class models and the random groupings, each run's best among its last ten epochs (its checkpoint), mean over runs."""
    seen = {"qcd": set(), "xbb": set(), "xbs": set()}
    for sig in ("xbb", "xbs"):
        for p in sorted((XD.path(data, "xbx") / sig).glob("*.json")):
            rec = json.loads(p.read_text()).get("signals", {}).get(sig)
            if rec:
                seen["qcd"].add(int(rec["n_qcd_in_window"]))
                seen[sig].add(int(rec["n_sig_in_window"]))
    for k, v in seen.items():
        if len(v) != 1:
            raise SystemExit(f"FATAL: mass-window count {k}: {sorted(v)} (expected one value in every benchmark output)")
    fmt = lambda n: f"{n:,}".replace(",", "{,}")  # noqa: E731
    out = {"VXbxNQcdWindow": fmt(seen["qcd"].pop()), "VXbbNSigWindow": fmt(seen["xbb"].pop()),
           "VXbsNSigWindow": fmt(seen["xbs"].pop())}

    def val(m):
        p = data / "compute" / f"{m}.json"
        if not p.is_file():
            raise SystemExit(f"FATAL: no compute record {p.name} for the validation accuracy")
        acc = [e["val_acc"] for e in json.loads(p.read_text())["epochs"] if "val_acc" in e]
        if len(acc) < 10:
            raise SystemExit(f"FATAL: {p.name}: fewer than ten epochs with a validation accuracy")
        return max(acc[-10:])
    coarse = [val(m) for m in runs["R16_Q1"]]
    rnd = [val(m) for a in rand for m in runs[a]]
    out["VValAccCoarsePct"] = f"{100 * float(np.mean(coarse)):.0f}"
    out["VValAccRandPct"] = f"{100 * float(np.mean(rnd)):.0f}"
    lines = [f"captions: mass window QCD {out['VXbxNQcdWindow']}, X->bb {out['VXbbNSigWindow']}, X->bs "
             f"{out['VXbsNSigWindow']}; validation accuracy on own classes, 17 classes {[round(100 * x, 2) for x in coarse]}, "
             f"random groupings {[round(100 * x, 2) for x in rnd]}"]
    return out, lines


def one_decimal(pm: str) -> str:
    """The mean of a "mean\\,$\\pm$\\,sd" macro value at one decimal (prose beside one-decimal neighbours)."""
    return f"{float(pm.split(chr(92) + ',')[0]):.1f}"


def diff_pts(vals, col: str, a: str, b: str) -> str:
    """mean(a) - mean(b) of a column of run values (fractions), in points at one decimal."""
    return f"{100 * (float(np.mean(vals(col, a))) - float(np.mean(vals(col, b)))):.1f}"


def bc_pairs(classes: list) -> list:
    """Pairs of resonant classes that differ only by exchanging bottom and charm quarks (X->bb, X->cc; X->YY->bbqq,
    X->YY->ccqq; ...): the same decay prefix, and the final token's letters equal after b <-> c."""
    sw = str.maketrans("bc", "cb")
    part = lambda n: n.rpartition("_")[::2]          # noqa: E731
    res = [c for c in classes if c.startswith("X_")]
    return [(a, b) for i, a in enumerate(res) for b in res[i + 1:]
            if part(a)[0] == part(b)[0] and sorted(part(a)[1].translate(sw)) == sorted(part(b)[1])]


def bc_share(maps: dict) -> tuple[dict, list]:
    """Ledger 38 F round 1 (B5): the share of the bottom-charm pairs that each label set keeps in different classes."""
    pairs = bc_pairs(list(maps["L188"]))
    if not pairs:
        raise SystemExit("FATAL: no bottom-charm pairs found in the class map")
    share = {a: 100 * sum(m[x] != m[y] for x, y in pairs) / len(pairs) for a, m in maps.items()}
    rnd = sorted(round(share[a]) for a in maps if a.startswith("RAND2_p"))
    out = {"VBcPairsN": str(len(pairs)), "VBcShareMidPct": f"{share['R42_Q1']:.0f}",
           "VBcShareCoarsePct": f"{share['R16_Q1']:.0f}", "VBcShareRandRangePct": f"{rnd[0]}--{rnd[-1]}"}
    for a, w in (("FLAV_F0", "FlavZero"), ("FLAV_F1", "FlavOne"), ("FLAV_F1R", "FlavOneR")):
        if a in share:
            out[f"VBcShare{w}Pct"] = f"{share[a]:.0f}"
    return out, [f"bc pairs {len(pairs)}; share kept apart (%): " + ", ".join(f"{a} {v:.1f}" for a, v in share.items())]


PAIR_TITLES = (("bb_vs_cc", r"$X\to b\bar b$ vs $c\bar c$"), ("bbqq_vs_ccqq", r"$X\to b\bar bqq$ vs $c\bar cqq$"),
               ("bc_vs_bq_cs", r"$X\to bc$ vs $bq$, $cs$"), ("gg_vs_qq", r"$X\to gg$ vs $q\bar q$"),
               ("qcd_bb_vs_cc", r"QCD $b\bar b$ vs $c\bar c$"), ("qcd_b_vs_light", r"QCD with $b$ vs light"),
               ("qcd_c_vs_light", r"QCD with $c$ vs light"))


def rand_table(csv_text: str) -> str:
    """Ledger 38 F round 1 (A2): Rej90 of each random grouping for the seven pairs, each cell marked by whether the
    grouping merges the pair (m), keeps it apart (a) or merges part of it (p); below, the E3 summary (macros)."""
    rows = [r for r in csv.reader(ln for ln in csv_text.splitlines() if ln and not ln.startswith("#"))][1:]
    cell = {}
    for pair, arm, run, status, rej, _n in rows:
        if arm.startswith("RAND2_p"):
            x = float(rej)
            cell[(pair, arm)] = (f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}") + "\\," + {"merged": "m", "apart": "a",
                                                                                   "partly": "p"}[status]
    arms = sorted({a for _, a in cell})
    if len(arms) != 5 or any((p, a) not in cell for p, _ in PAIR_TITLES for a in arms):
        raise SystemExit("FATAL: the per-grouping Rej90 table lacks a cell")
    head = " & " + " & ".join(f"grouping {a[-1]}" for a in arms) + r" \\"
    body = [t + " & " + " & ".join(cell[(p, a)] for a in arms) + r" \\" for p, t in PAIR_TITLES]
    return "\n".join([
        r"\begin{table}[htbp]\centering",
        r"\caption{Background rejection at 90\% signal efficiency of binary linear probes on the features of each random "
        r"grouping (one run each), with the pair merged (m), kept apart (a) or partly merged (p) by that grouping. Below: "
        r"for pairs of resonant classes that some groupings merge and others keep apart, the ratio of how often a linear "
        r"probe for the \Kfull{} classes confuses the two classes in the groupings that merge them to how often it does "
        r"in those that keep them apart, with half a jet added to every confusion count so that a pair no jet confuses has "
        r"a ratio of one; median over pairs, the interquartile range of its logarithm, and the share of "
        r"pairs confused more when merged. The last rows keep only the pairs whose baseline confusion, the mean over the "
        r"groupings that keep the pair apart of the share of each class's test jets the probe assigns to the other, is at "
        r"least \EvEThreeConfLinePct\%.}\label{tab:randpairs}",
        r"\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", head, r"\midrule",
        *body, r"\bottomrule", r"\end{tabular}\par\medskip",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r"pairs & number & median ratio & IQR of log ratio & confused more when merged \\", r"\midrule",
        r"differ only in quark flavor & \VEThreeHeavyN & \VEThreeHeavyMedianRatio & \VEThreeHeavyIqr & \VEThreeHeavyShareHigher\% \\",
        r"all resonant pairs & \VEThreeAllN & \VEThreeAllMedianRatio & \VEThreeAllIqr & \VEThreeAllShareHigher\% \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\textit{pairs confused in at least \EvEThreeConfLinePct\% of their jets}} \\",
        r"differ only in quark flavor & \EvEThreeConfHeavyN & \EvEThreeConfHeavyMedian & \EvEThreeConfHeavyIqr & \EvEThreeConfHeavyShareHigher\% \\",
        r"all resonant pairs & \EvEThreeConfAllN & \EvEThreeConfAllMedian & \EvEThreeConfAllIqr & \EvEThreeConfAllShareHigher\% \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


# user 2026-12-12 (B2): the four-model ablation of the auxiliary mass regression, models as columns; the with-against-
# without runs are paired (same seed, same initial trunk, same training jets in the same order: docs/ops/pair_check_1212)
AUX_COLS = (("162 classes", "L162"), ("162 classes + mass regression", "L162_MASS"), ("17 classes", "R16_Q1"),
            ("17 classes + mass regression", "R16_Q1_MASS"))
AUX_PAIRS = (("162 classes", "L162_MASS", "L162"), ("17 classes", "R16_Q1_MASS", "R16_Q1"))
# one decimal place per row, the place its source table prints (user 2026-12-12; Tables 2, 3, C5, E1); a cell whose
# spread rounds to zero there gets the digits of its spread (pm_digits). Rej90: "pdg", Table C3's formatter (fmt_pm;
# user 2026-12-13, review of ab0efa32, item 2).
AUX_PLACES = {"validation accuracy, own classes (\\%)": 2, "linear probe, accuracy on 188 classes (\\%)": 2,
              "mass resolution, MLP probe (\\%)": 1, "fine-tuned accuracy, \\FtSizeESix{} jets (\\%)": 2,
              "$X\\to b\\bar b$ vs $X\\to c\\bar c$, Rej$_{90\\%}$, binary probe": "pdg",
              "$X\\to b\\bar b$, signal efficiency (\\%)": 2, "$X\\to bs$, signal efficiency (\\%)": 2,
              "linear probe, accuracy (\\%)": 2, ("Top tagging", "linear probe, Rej$_{30\\%}$"): 0,
              ("Top tagging", "fine-tuned, full set, Rej$_{30\\%}$"): 0,
              ("Quark/gluon", "linear probe, Rej$_{30\\%}$"): 1,
              ("Quark/gluon", "fine-tuned, full set, Rej$_{30\\%}$"): 1}


def _places(group: str, row: str) -> int:
    p = AUX_PLACES.get((group, row), AUX_PLACES.get(row))
    if p is None:
        raise SystemExit(f"FATAL: Table 4, {group} / {row}: no decimal place set")
    return p


def _seed(model: str) -> int:
    return int(re.search(r"-s(\d+)$", model).group(1))


def aux_rows(R, got: dict, runs: dict, lp_vals, ft_vals, data: pathlib.Path) -> list:
    """[(group, row, {arm: {seed: value}}, source)] for Table 4, each value the one its source table prints per run."""
    arms = [a for _, a in AUX_COLS]
    per = lambda arm, vs: dict(zip((_seed(m) for m in runs[arm]), vs))      # noqa: E731

    def val_acc(arm):
        out = {}
        for m in runs[arm]:
            ep = sorted(json.loads((data / f"compute/{m}.json").read_text())["epochs"], key=lambda e: e["epoch"])
            out[_seed(m)] = 100 * max(ep[-10:], key=lambda e: e["val_acc"])["val_acc"]     # the first maximum
        return out
    atlas = R._load(data / R.MASS_RES)
    group = R.MASS_GROUPS[0][0]

    def mass(arm):
        v = [R._ares(atlas, m, "mlp", group, "resolution") for m in runs[arm]]
        if None in v:
            raise SystemExit(f"FATAL: Table 4, mass resolution, {arm}: a run without its value")
        return per(arm, [100 * x for x in v])
    xbx = got["summary_kw"].get("xbx") or {}
    XR, xfits = xbx.get("XR"), xbx.get("fits") or {}

    def eff(sig):
        def f(arm):
            v = [XR.readout(xfits.get(m, {}).get(sig, {}), "head") if XR else None for m in runs[arm]]
            if None in v:
                raise SystemExit(f"FATAL: Table 4, {sig}, {arm}: a run without its transfer head")
            return per(arm, [100 * r["eps_s_at_star"] for r in v])
        return f
    base = json.loads((data / "pairs_rej90/bb_vs_cc.json").read_text())["models"]
    mass_rej = json.loads((data / "e38/rej90_mass_bb_vs_cc.json").read_text())["models"]

    def rej90(arm):
        src = mass_rej if "MASS" in arm else base
        if any(m not in src for m in runs[arm]):
            raise SystemExit(f"FATAL: Table 4, bb vs cc Rej90, {arm}: a run without its value")
        return per(arm, [src[m]["rej90"] for m in runs[arm]])
    pct = lambda get, col: (lambda arm: per(arm, [100 * x for x in get(col, arm)]))     # noqa: E731
    raw = lambda get, col: (lambda arm: per(arm, list(get(col, arm))))                  # noqa: E731
    spec = [
        ("JetClass-II", "validation accuracy, own classes (\\%)", val_acc,
         "compute/<run>.json, best of the last ten epochs (Fig. B1)"),
        ("JetClass-II", "linear probe, accuracy on 188 classes (\\%)", pct(lp_vals, "JetClass-II accuracy"),
         "linear-probe fits, Table 2's JetClass-II column"),
        ("JetClass-II", "mass resolution, MLP probe (\\%)", mass, "head/atlas_res_v3 (Table E1, MLP probe)"),
        ("JetClass-II", "fine-tuned accuracy, \\FtSizeESix{} jets (\\%)", pct(ft_vals, "JetClass-II accuracy"),
         "fine-tuning read-out, Table 3's JetClass-II column"),
        ("JetClass-II", "$X\\to b\\bar b$ vs $X\\to c\\bar c$, Rej$_{90\\%}$, binary probe", rej90,
         "pairs_rej90/bb_vs_cc.json (Table C3); e38/rej90_mass_bb_vs_cc.json for the mass regression"),
        ("Resonance benchmark", "$X\\to b\\bar b$, signal efficiency (\\%)", eff("xbb"), "xbx_v5/xbb (Table C5)"),
        ("Resonance benchmark", "$X\\to bs$, signal efficiency (\\%)", eff("xbs"), "xbx_v5/xbs (Table C5)"),
        ("JetClass", "linear probe, accuracy (\\%)", pct(lp_vals, "JetClass accuracy"), "Table 2's JetClass column"),
        ("JetClass", "fine-tuned accuracy, \\FtSizeESix{} jets (\\%)", pct(ft_vals, "JetClass accuracy"),
         "Table 3's JetClass column"),
        ("Top tagging", "linear probe, Rej$_{30\\%}$", raw(lp_vals, "top Rej30%"), "Table 2's top Rej30 column"),
        ("Top tagging", "fine-tuned, full set, Rej$_{30\\%}$", raw(ft_vals, "top Rej30%"), "Table 3's top Rej30 column"),
        ("Quark/gluon", "linear probe, Rej$_{30\\%}$", raw(lp_vals, "quark/gluon Rej30%"),
         "Table 2's quark/gluon Rej30 column"),
        ("Quark/gluon", "fine-tuned, full set, Rej$_{30\\%}$", raw(ft_vals, "quark/gluon Rej30%"),
         "Table 3's quark/gluon Rej30 column")]
    return [(g, row, {a: f(a) for a in arms}, src) for g, row, f, src in spec]


def _pm_cell(mean: float, sd: float, places) -> str:
    import mlst_v2_tables as MV
    import make_tables as MT
    return MT.fmt_pm(mean, sd) if places == "pdg" else MV.pm_digits(mean, sd, places)


def _mean_sd(v: list, places) -> str:
    return _pm_cell(float(np.mean(v)), float(np.std(v, ddof=1)), places)


def _grouped(rows: list, cells, ncol: int) -> list:
    body, last = [], None
    for g, row, vals, _src in rows:
        if g != last:
            body += ([r"\midrule"] if last else []) + [rf"\multicolumn{{{ncol + 1}}}{{@{{}}l}}{{\textit{{{g}}}}} \\"]
            last = g
        body.append(rf"\quad {row} & " + " & ".join(cells(vals, _places(g, row))) + r" \\")
    return body


# User 29 Dec: the main text's table 3, one row per model, three of the comparison's quantities (the full one, tab:auxmass, in
# appendix E): (group, row of aux_rows, two heading lines, which direction is better)
AUX_MAIN = (("JetClass-II", "mass resolution, MLP probe (\\%)"), ("JetClass-II", "fine-tuned accuracy, \\FtSizeESix{} jets (\\%)"),
            ("JetClass", "fine-tuned accuracy, \\FtSizeESix{} jets (\\%)"),
            ("JetClass-II", "$X\\to b\\bar b$ vs $X\\to c\\bar c$, Rej$_{90\\%}$, binary probe"))
AUX_MAIN_CAPTION = (
    r"\textbf{Effect of a jet-mass target during pretraining.} Rows give the labels used in pretraining on JetClass-II and "
    r"whether the network also learned the jet mass. \Kres{} classes merge all QCD jets. \Kcoarse{} classes also ignore quark flavor "
    r"and give $X\to b\bar b$ and $X\to c\bar c$ one label. The mass resolution is half the central 68\% range of the estimated over the "
    r"true jet mass, relative to its median, for a small network that reads the class token of the frozen network. Fine-tuning trains the "
    r"whole network on \VProbeNTrain{} labeled jets of JetClass-II with \Kfull{} classes or on \FtSizeESix{} of JetClass with ten classes. "
    r"The rejection is the inverse of the share of $X\to c\bar c$ jets kept with 90\% of the $X\to b\bar b$ jets, for a linear probe on the "
    r"frozen class token that is trained on these two decays alone. Entries give the mean $\pm$ one standard deviation over @without@ seeds without and @with@ with the mass target.")


def aux_table_main(rows: list) -> str:
    """Table 3: the models with and without the mass target (AUX_COLS) by AUX_MAIN's quantities, mean +- SD over runs."""
    at = {(g, row): vals for g, row, vals, _src in rows}
    lack = [k for k in AUX_MAIN if k not in at]
    if lack:
        raise SystemExit(f"FATAL: table 3: no row {lack}")
    n = {word: {len(v[a]) for v in (at[k] for k in AUX_MAIN) for name, a in AUX_COLS if ("mass" in name) == word}
         for word in (False, True)}
    if any(len(x) != 1 for x in n.values()):
        raise SystemExit(f"FATAL: table 3: unequal runs {n}")
    body = [" & ".join([name, *(_mean_sd(list(at[k][arm].values()), _places(*k)) for k in AUX_MAIN)]) + r" \\"
            for name, arm in AUX_COLS]
    cap = AUX_MAIN_CAPTION
    for word, x in (("@without@", n[False]), ("@with@", n[True])):
        cap = cap.replace(word, WORD[x.pop()].lower())
    return "\n".join([
        r"\begin{table}[t]\centering", rf"\caption{{{cap}}}\label{{tab:mass3}}",
        r"\fontsize{9}{11}\selectfont", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}", r"\toprule",
        r" & Mass resolution (\%) & \multicolumn{2}{c}{Accuracy (\%)} & Rejection of $X\to c\bar c$ \\",
        r" & frozen network & \multicolumn{2}{c}{fine-tuned} & binary linear probe \\ \cmidrule(lr){3-4}",
        r"Pretraining & JetClass-II & JetClass-II & JetClass & JetClass-II \\",
        r" & \textit{lower is better} & \multicolumn{2}{c}{\textit{higher is better}} & \textit{higher is better} \\", r"\midrule",
        *body[:2], r"\midrule", *body[2:], r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""])


def aux_table(rows: list, diffs: list) -> str:
    """Table 3 (user 2026-12-15, RW-T 4): per label set the models without and with the regression, mean +- SD over the
    runs (three seeds without, two with), and the difference with minus without +- its uncertainty (aux_diffs: the
    difference of the column means and the build test's combined standard deviation)."""
    import make_tables as MT
    dd = {(g, row): d for g, row, d, _k in diffs}
    if [(g, row) for g, row, *_ in rows] != [(g, row) for g, row, *_ in diffs]:
        raise SystemExit("FATAL: Table 3: rows and differences out of step")
    def cells(vals, p, g, row):
        out = []
        for name, w, wo in AUX_PAIRS:
            out += [_mean_sd(list(vals[wo].values()), p), _mean_sd(list(vals[w].values()), p),
                    MT.text_minus(_pm_cell(*dd[(g, row)][name], p))]
        return out
    body, last = [], None
    for g, row, vals, _src in rows:
        if g != last:
            body += ([r"\midrule"] if last else []) + [rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{g}}}}} \\"]
            last = g
        body.append(rf"\quad {row} & " + " & ".join(cells(vals, _places(g, row), g, row)) + r" \\")
    head = (r" & \multicolumn{3}{c}{162 classes} & \multicolumn{3}{c}{17 classes} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}"
            r" & without & with & difference & without & with & difference \\")
    return "\n".join([
        r"\begin{table}[t]\centering",
        r"\caption{\textbf{Effect of a jet-mass target during pretraining in all tests made with these models.} The networks are pretrained on JetClass-II with \Kres{} classes, "
        r"which merge all QCD jets, or with \Kcoarse{}, which also ignore quark flavor, without or with the jet mass as a second target. "
        r"The mass resolution is half the central 68\% range of the estimated over the true mass relative to its median, for a small network (MLP) on the "
        r"frozen class token, and lower is better. In all other rows higher is better. Rej$_{x\%}$ is the inverse of the share of background jets kept at $x\%$ signal "
        r"efficiency, and the resonance rows give the share of signal jets kept when \VXbxEpsB\% of the QCD jets pass. Linear and MLP probes leave the network frozen. "
        r"The \FtSizeESix{} jets are \VProbeNTrain{} for JetClass-II. Entries are the mean $\pm$ one standard deviation over \VRunsWord{} pretraining seeds without "
        r"and \VMassRunsWord{} with the target. The difference is with minus without, and its uncertainty combines both standard deviations and the test "
        r"sample.}\label{tab:auxmass}",
        r"\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{3pt}", r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule", head,
        r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""])


# user 2026-12-13 (review of ab0efa32, 1a-b): Table E2 is with minus without, the difference of Table 4's column means,
# +- the combined standard deviation of the build's test (both models' run spreads and, where stored, the test-jet
# bootstrap); the validation accuracy has no test sample and is tested on the run spreads alone. Each row: (tested
# heading, factor to the row's units, macro key); the heading None is the run-spread test made here.
def aux_tests(R) -> dict:
    lp, ft = R.HEADING["lp"], R.HEADING["ft"]
    six = R._power("1e+06") + " training jets, mass regression and from scratch"
    full = lambda t, m: rf"{t}, $R_{{30}}$, {R.HEADING[m]}, full training set, mass regression"       # noqa: E731
    xbx = {sig: rf"{h}, signal efficiency (\%), " + R.XBX_HEAD for sig, h in R.SUMMARY_XBX}
    return {
        ("JetClass-II", "validation accuracy, own classes (\\%)"): (None, 1, "Val"),
        ("JetClass-II", "linear probe, accuracy on 188 classes (\\%)"): (f"JetClass-II, accuracy, {lp}", 100, "LpJcTwo"),
        ("JetClass-II", "mass resolution, MLP probe (\\%)"):
            ("jet mass, resolution, multilayer-perceptron probe on the frozen features", 100, "MassRes"),
        ("JetClass-II", "fine-tuned accuracy, \\FtSizeESix{} jets (\\%)"): (f"JetClass-II, accuracy, {ft}, {six}", 100, "FtJcTwo"),
        ("JetClass-II", "$X\\to b\\bar b$ vs $X\\to c\\bar c$, Rej$_{90\\%}$, binary probe"):
            (rf"$X\to b\bar b$ vs $X\to c\bar c$, Rej$_{{90\%}}$, {lp}, mass regression", 1, "RejNinety"),
        ("Resonance benchmark", "$X\\to b\\bar b$, signal efficiency (\\%)"): (xbx["xbb"], 1, "Xbb"),
        ("Resonance benchmark", "$X\\to bs$, signal efficiency (\\%)"): (xbx["xbs"], 1, "Xbs"),
        ("JetClass", "linear probe, accuracy (\\%)"): (f"JetClass, accuracy, {lp}, label sets", 100, "LpJcOne"),
        ("JetClass", "fine-tuned accuracy, \\FtSizeESix{} jets (\\%)"): (f"JetClass, accuracy, {ft}, {six}", 100, "FtJcOne"),
        ("Top tagging", "linear probe, Rej$_{30\\%}$"): (full("top tagging", "lp"), 1, "TopLp"),
        ("Top tagging", "fine-tuned, full set, Rej$_{30\\%}$"): (full("top tagging", "ft"), 1, "TopFt"),
        ("Quark/gluon", "linear probe, Rej$_{30\\%}$"): (full("quark/gluon tagging (Pythia)", "lp"), 1, "QgLp"),
        ("Quark/gluon", "fine-tuned, full set, Rej$_{30\\%}$"): (full("quark/gluon tagging (Pythia)", "ft"), 1, "QgFt")}


# the cells section 4.7 states as resolved; the build stops if the tests say otherwise (every other cell: not resolved)
AUX_RESOLVED = {("MassRes", "Res"), ("MassRes", "Coarse"), ("FtJcTwo", "Coarse"), ("FtJcOne", "Coarse"),
                ("Val", "Coarse")}
AUX_SET_KEY = {"162 classes": "Res", "17 classes": "Coarse"}


def aux_diffs(R, rows: list, tested: dict) -> list:
    """[(group, row, {label set: (delta, sigma)})], delta the difference of Table 4's column means in the row's units and
    sigma the test's combined standard deviation; the tested delta must agree with Table 4's to a quarter of sigma."""
    spec, out = aux_tests(R), []
    for g, row, vals, _src in rows:
        if (g, row) not in spec:
            raise SystemExit(f"FATAL: Table E2, {g} / {row}: no test named")
        head, scale, _key = spec[(g, row)]
        d = {}
        for name, w, wo in AUX_PAIRS:
            a, b = list(vals[w].values()), list(vals[wo].values())
            delta = float(np.mean(a) - np.mean(b))
            if head is None:        # no test sample: the run spreads alone
                sigma = math.hypot(float(np.std(a, ddof=1)), float(np.std(b, ddof=1)))
            else:
                t = tested.get((head, w, wo))
                if not isinstance(t, tuple):
                    raise SystemExit(f"FATAL: Table E2, {row}, {w} - {wo}: no tested difference under '{head}' ({t})")
                sigma = scale * t[4]
                if abs(scale * t[0] - delta) > 0.25 * sigma:
                    raise SystemExit(f"FATAL: Table E2, {row}, {w} - {wo}: tested {scale * t[0]:.6g} against Table 4's "
                                     f"{delta:.6g}, more than a quarter of sigma {sigma:.3g} apart")
            d[name] = (delta, sigma)
        out.append((g, row, d, spec[(g, row)][2]))
    return out


def check_resolved(diffs: list) -> None:
    """The cells resolved (|delta| > 3 sigma) must be the ones section 4.7 states (AUX_RESOLVED)."""
    got = {(k, AUX_SET_KEY[n]) for _g, _r, d, k in diffs for n, (x, sg) in d.items() if abs(x) > 3 * sg}
    if got != AUX_RESOLVED:
        raise SystemExit(f"FATAL: Table E2: resolved {sorted(got)}, the text states {sorted(AUX_RESOLVED)}")


def aux_diff_macros(diffs: list) -> dict:
    """VEtwo<row><label set>: Table E2's cell as printed, for the text of section 4.7."""
    import make_tables as MT
    out = {}
    for g, row, d, key in diffs:
        for name, (x, sg) in d.items():
            out[f"VEtwo{key}{AUX_SET_KEY[name]}"] = MT.text_minus(_pm_cell(x, sg, _places(g, row)))
    return out


# user 2026-12-13 (decisions on the 01:40 report, 1): Fig. E2 draws every row of Table E2 as a relative change, positive
# = better; lower is better only for the mass resolution. The read-out each row comes from, for a split by mode.
AUX_LOWER_BETTER = {"MassRes"}
AUX_MODE = {"Val": "pretraining", "LpJcTwo": "frozen", "MassRes": "frozen", "RejNinety": "frozen", "Xbb": "frozen",
            "Xbs": "frozen", "LpJcOne": "frozen", "TopLp": "frozen", "QgLp": "frozen", "FtJcTwo": "fine-tuned",
            "FtJcOne": "fine-tuned", "TopFt": "fine-tuned", "QgFt": "fine-tuned"}


def aux_rel_csv(rows: list, diffs: list) -> str:
    """Fig. E2's data, one line per row of Table 4 and label set, in Table 4's order: the relative change with the
    regression in percent of the mean without it, signed so that positive is better, and its bar, the combined SD of
    Table E2 over the same mean (the mean without taken as exact: its run spread is already in the SD)."""
    out = ["# Fig. E2 data (v2_rev38.aux_rel_csv): rel_pct = sign * 100 * delta / without; rel_sd_pct = 100 * sigma / "
           "|without|; sign -1 where lower is better (mass resolution); resolved = |delta| > 3 sigma (Table E2)",
           "group,row,key,mode,label_set,without,with,delta,sigma,sign,rel_pct,rel_sd_pct,resolved"]
    for (g, row, vals, _src), (_g, _r, d, key) in zip(rows, diffs):
        sign = -1 if key in AUX_LOWER_BETTER else 1
        for name, w, wo in AUX_PAIRS:
            a, b = float(np.mean(list(vals[w].values()))), float(np.mean(list(vals[wo].values())))
            delta, sigma = d[name]
            cells = [g, row, key, AUX_MODE[key], name, f"{b:.8g}", f"{a:.8g}", f"{delta:.8g}", f"{sigma:.8g}", str(sign),
                     f"{sign * 100 * delta / b:.6g}", f"{100 * sigma / abs(b):.6g}", str(abs(delta) > 3 * sigma)]
            out.append(",".join(f'"{c}"' if "," in c else c for c in cells))
    return "\n".join(out) + "\n"


def aux_diff_table(diffs: list) -> str:
    """The appendix table (tab:massft): with minus without for every row of Table 4, +- the test's standard deviation."""
    import make_tables as MT
    cells = lambda d, p: [MT.text_minus(_pm_cell(*d[n], p)) for n, _, _ in AUX_PAIRS]      # noqa: E731
    body = _grouped([(g, row, d, None) for g, row, d, _k in diffs], cells, 2)
    return "\n".join([
        r"\begin{table}[htbp]\centering",
        r"\caption{Pretrained with the mass regression minus without, for every row of Table~\ref{tab:auxmass}: the "
        r"difference of its column means $\pm$ the combined standard deviation of section~\ref{sec:uncertainties} (the "
        r"validation accuracy, which has no test sample, from the run spreads alone), in the row's units. "
        r"Figure~\ref{fig:massdiff} shows them relative to the value without the regression.}\label{tab:massft}",
        r"\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
        r" & 162 classes & 17 classes \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
        r"\end{table}", ""])


def aux_lines(rows: list) -> list:
    """The report: every cell's source and its runs' values."""
    out = []
    for g, row, vals, src in rows:
        out.append(f"{g} | {row} | {src}")
        for _, a in AUX_COLS:
            out.append(f"    {a}: " + ", ".join(f"s{s} {v:.6g}" for s, v in sorted(vals[a].items())))
    return out


def _pow10(x: float) -> str:
    e = round(math.log10(x))
    if not math.isclose(x, 10.0 ** e):
        raise SystemExit(f"FATAL: {x} is not a power of ten")
    return f"$10^{{{e}}}$"


def mlp_settings(root: pathlib.Path) -> dict:
    """Referee round 1 (M2): the MLP probe's settings, read from the code that fits it (experiments/EVAL/probe.py)."""
    src = (root / "experiments/EVAL/probe.py").read_text()
    tree = ast.parse(src)
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("MLP_SCHEDULE", "MLP_SEEDS"):
                consts[node.targets[0].id] = ast.literal_eval(node.value)
    head = re.search(r"MLPHead\(\[(\d+)\], dropout ([\d.]+)\)", src)
    wd = re.search(r"AdamW\(net\.parameters\(\), lr=S\[\"lr\"\], weight_decay=([0-9.e-]+)\)", src)
    batch = re.search(r"range\(0, tr\.shape\[0\], (\d+)\)", src)
    if not (head and wd and batch and len(consts) == 2):
        raise SystemExit("FATAL: the MLP probe settings were not found in probe.py")
    S = consts["MLP_SCHEDULE"]
    return {"VMlpHidden": head.group(1), "VMlpDropout": head.group(2), "VMlpLr": _pow10(S["lr"]),
            "VMlpWd": _pow10(float(wd.group(1))), "VMlpBatch": f"{int(batch.group(1)):,}".replace(",", "{,}"),
            "VMlpLrFactor": f"{S['lr_factor']:g}", "VMlpLrPatience": str(S["lr_patience"]),
            "VMlpStopPatience": str(S["stop_patience"]), "VMlpMinGainPct": f"{100 * S['min_rel_gain']:g}",
            "VMlpSeedsWord": _nword_small(len(consts["MLP_SEEDS"]))}


def _nword_small(n: int) -> str:
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    return words[n] if n < len(words) else str(n)


def check_names(out: dict) -> dict:
    bad = [k for k in out if not k.isalpha()]
    if bad:
        raise SystemExit(f"FATAL: macro names with other than letters: {bad}")
    return out


def macros(got: dict, maps: dict, runs: dict, lp_vals, ft_vals, root: pathlib.Path) -> tuple[dict, list]:
    R = got["R"]
    data = root / "experiments/FIGS/data/v2"
    out, lines = {}, []
    o, ln = e1(R, root, data, runs)
    out.update(o); lines += ["## E1"] + ln
    o, ln, got.setdefault("extra_files", {})["pairs_rej90_runs_status.csv"] = e2(R, root, data, runs)
    out.update(o); lines += ["## E2"] + ln
    o, ln = e2ft(R, data, runs)
    out.update(o); lines += ["## E2, fine-tuned"] + ln
    o, ln = e2same(R, data, runs)
    out.update(o); lines += ["## E2, both modes on the same jets (RW-C 1a)"] + ln
    import v2_ssl
    o, ln = e2more(R, root, data, runs, v2_ssl.shown(root, data))
    out.update(o); lines += ["## E2, attentive probe and self-supervised model on the same jets"] + ln if ln else []
    import v2_readouts
    arms = [a for a, _ in v2_readouts.SETS]
    own, own_jc = ({w: {a: [100 * x for x in vals(f"{task} accuracy", a)] for a in arms} for w, vals in (("Lin", lp_vals), ("Ft", ft_vals))}
                   for task in ("JetClass-II", "JetClass"))
    o, ln, got["extra_files"]["table_readouts.tex"] = v2_readouts.macros(R, data, runs, own, v2_ssl.shown(root, data), own_jc)
    out.update(o); lines += ["## the read-outs side by side (table C3)"] + ln
    got["extra_files"]["table_randpairs.tex"] = rand_table(got["extra_files"]["pairs_rej90_runs_status.csv"])
    rows = aux_rows(R, got, runs, lp_vals, ft_vals, data)
    diffs = aux_diffs(R, rows, got["tested"])
    check_resolved(diffs)
    got["extra_files"]["table_auxmass.tex"], got["extra_files"]["table_massft.tex"] = aux_table(rows, diffs), aux_diff_table(diffs)
    got["extra_files"]["table3.tex"] = aux_table_main(rows)
    out.update(aux_diff_macros(diffs))
    got["extra_files"]["massdiff_rel.csv"] = aux_rel_csv(rows, diffs)
    lines += ["## Table 4 (auxiliary mass regression): source and runs of every cell"] + aux_lines(rows)
    out["VEOneMidQuarkMeanOneDec"] = one_decimal(out["VEOneMidQuarkMean"])
    out["VDLpJcTwoRandMid"] = diff_pts(lp_vals, "JetClass-II accuracy", "RAND", "R42_Q1")
    o, ln = rwd_boundary(root)
    out.update(o); lines += ["## RW-D boundary partitions"] + ln
    o, ln = rwd_steps(lp_vals)
    out.update(o); lines += ["## RW-D steps"] + ln
    out.update(mlp_settings(root))
    o, ln = bc_share(maps)
    out.update(o); lines += ["## b-c pairs"] + ln
    o, ln = e3(R, root, data, runs)
    out.update(o); lines += ["## E3, E10"] + ln
    o, ln, got["extra_files"]["size_runs_paired.csv"] = e5(R, got, runs, lp_vals, ft_vals)
    out.update(o); lines += ["## E5"] + ln
    o, ln = captions(data, runs, tuple(R.RAND))
    out.update(o); lines += ["## captions"] + ln
    got["extra_files"]["rev38.txt"] = "\n".join(lines) + "\n"
    return check_names(out), lines
