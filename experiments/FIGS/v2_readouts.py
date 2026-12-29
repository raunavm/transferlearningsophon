"""The 188-class accuracy and the signal efficiencies of one set of networks under each way of reading them out: the
linear probe on the class token, the MLP on the class token, the linear probe on the mean particle token, the attentive
probe on the particle tokens (experiments/EVAL/attentive_probe.py) and fine-tuning on 10^6 JetClass-II jets. Beside the
188-class accuracy, the accuracy with the scores of decays that differ only by e <-> mu summed
(experiments/EVAL/merged_accuracy.py: no refit, the same scores and test jets).

  merged_accuracy/<read-out>__<model>.json   {"188 classes", "e and mu merged", "quark flavor merged"}: accuracy in %
  meantoken/{jc1,xbx/xbb,xbx/xbs}/<model>.json   the mean particle token's linear probes on JetClass and on the resonance
      benchmark (scripts/build_meantoken_jobs.py), shown once every nested and random model has them
  attn/<model>.json, curves_v2/pairs188_attn/<model>.json   the attentive probe
  small_pairs/<model>.json   the class token's 188-class and binary probes trained on 1,000 and 10,000 jets
      (experiments/EVAL/small_sample_pairs.py)

Nested label sets are paired by seed (mean +- SD of the differences); the random groupings have no seed partners, so the
two sets' SDs are combined in quadrature."""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np

import xbx_data as XD

READOUTS = (("class_token", "Lin"), ("mean_token", "Pool"), ("attentive", "Attn"), ("fine-tuned", "Ft"))
SETS = (("L188", "Full"), ("L162", "Res"), ("R42_Q1", "Mid"), ("R16_Q1", "Coarse"), ("RAND", "Rand"))
STEPS = (("L188", "L162", "FullRes"), ("L162", "R42_Q1", "ResMid"), ("R42_Q1", "R16_Q1", "MidCoarse"),
         ("L188", "R16_Q1", "FullCoarse"), ("L188", "R42_Q1", "FullMid"), ("RAND", "R42_Q1", "RandMid"),
         ("L188", "RAND", "FullRand"))
SCORES = (("188 classes", ""), ("e and mu merged", "Lep"))
EFF_DIRS = {"Lin": "curves_v2/pairs188_probe_rwc", "Attn": "curves_v2/pairs188_attn", "Ft": "curves_v2/pairs188_ft_rwc"}
EFF_PAIRS = (("bb_vs_cc", "Bb"), ("qcd_b_vs_light", "QcdB"))
EFF_KEY = "eps_s_at_eps_b_0.01"
ACC_TOL = 0.02          # points: the stored float16 logits against the read-out's own accuracy


def raw(m: float, sd: float) -> str:
    """mean +- sd, four decimals: the source of a text macro (mlst_v2_tables.text_round rounds it once)."""
    return f"{m:.4f}" + r"\,$\pm$\," + f"{sd:.4f}"


def cell(v) -> str:
    return rf"{np.mean(v):.2f}\,$\pm$\,{np.std(v, ddof=1):.2f}"


def members(R, runs: dict) -> dict:
    return {**{a: list(runs[a]) for a, _ in SETS[:-1]}, "RAND": [runs[a][0] for a in R.RAND]}


def gap(v: dict, a: str, b: str) -> tuple[float, float]:
    """mean and SD of a - b, values {label set: runs in seed order}."""
    if "RAND" in (a, b):
        return float(np.mean(v[a]) - np.mean(v[b])), float(np.hypot(np.std(v[a], ddof=1), np.std(v[b], ddof=1)))
    d = np.subtract(v[a], v[b])
    return float(d.mean()), float(d.std(ddof=1))


def accuracies(data: pathlib.Path, mem: dict) -> dict:
    """{read-out: {scores: {label set: accuracy of each run, %}}}."""
    out = {}
    for name, w in READOUTS:
        docs = {a: [json.loads((data / f"merged_accuracy/{name}__{m}.json").read_text()) for m in ms]
                for a, ms in mem.items()}
        out[w] = {s: {a: [d[key] for d in ds] for a, ds in docs.items()} for key, s in SCORES}
    return out


def efficiencies(data: pathlib.Path, mem: dict) -> dict:
    """{(read-out, pair): {label set: each run's signal efficiency at 1% background efficiency, %}}, one set of jets."""
    out, sha = {}, {}
    for w, rel in EFF_DIRS.items():
        for pair, _ in EFF_PAIRS:
            cs = {a: [json.loads((data / rel / f"{m}.json").read_text())["curves"][pair] for m in ms]
                  for a, ms in mem.items()}
            sha.setdefault(pair, set()).update(c["label_sha256"] for v in cs.values() for c in v)
            out[w, pair] = {a: [100 * c[EFF_KEY] for c in v] for a, v in cs.items()}
    if any(len(s) != 1 for s in sha.values()):
        raise SystemExit("FATAL: v2_readouts: the read-outs score different test jets")
    return out


def check(acc: dict, own: dict) -> None:
    """The accuracy from the stored scores against the read-out's own: {read-out: {label set: runs, %}}."""
    for w, sets in own.items():
        for a, v in sets.items():
            if not np.allclose(acc[w][""][a], v, atol=ACC_TOL, rtol=0):
                raise SystemExit(f"FATAL: v2_readouts {w} {a}: {acc[w][''][a]} from the scores, {v} from the read-out")


# what the text says of the read-outs: (read-out, scores, difference) above or not above three times its uncertainty
ABOVE = {(w, s, "FullCoarse") for w in ("Lin", "Attn", "Ft") for _, s in SCORES} | {("Pool", "Lep", "FullCoarse")}
EFF_ABOVE = {(w, "Bb", d) for w in ("Lin", "Attn", "Ft") for d in ("FullCoarse", "MidCoarse")}


def guard(diffs: dict, effs: dict) -> None:
    """The build stops when a clause of sections 4.1-4.3 on the read-outs no longer holds."""
    z = lambda x: x[0] / x[1]                               # noqa: E731
    bad = [k for k in ABOVE if not z(diffs[k]) > 3] + [k for k in EFF_ABOVE if not z(effs[k]) > 3]
    # 4.1: the linear probe's largest step is 162 -> 43 classes, with e and mu counted together 43 -> 17
    for s, last in (("", "ResMid"), ("Lep", "MidCoarse")):
        d = {k: diffs["Lin", s, k][0] for k in ("FullRes", "ResMid", "MidCoarse")}
        bad += [] if max(d, key=d.get) == last else [("Lin", s, "largest step", d)]
    for w in ("Lin", "Attn", "Ft"):
        d = {s: effs[w, "Bb", s][0] for s in ("FullRes", "ResMid", "MidCoarse")}
        bad += [] if max(d, key=d.get) == "MidCoarse" else [(w, "Bb", "largest step", d)]
    # 4.2: the random groupings above 43 classes in accuracy (frozen read-outs), below them in bottom-charm (each)
    bad += [(w, "RandMid") for w in ("Lin", "Attn") if not diffs[w, "", "RandMid"][0] > 0]
    bad += [(w, "Bb", "RandMid") for w in ("Lin", "Attn", "Ft") if not effs[w, "Bb", "RandMid"][0] < 0]
    # 4.1: the QCD labels cost less than one point of efficiency; abstract: a third of the class token's loss is e <-> mu
    bad += [(w, "QcdB", "FullRes") for w in ("Lin", "Attn", "Ft") if not effs[w, "QcdB", "FullRes"][0] < 1]
    share = 1 - diffs["Lin", "Lep", "FullCoarse"][0] / diffs["Lin", "", "FullCoarse"][0]
    bad += [] if 0.30 < share < 0.367 else [("Lin", "e-mu share", share)]
    if bad:
        raise SystemExit(f"FATAL: v2_readouts: the text's statements on the read-outs do not hold: {bad}")


def meantoken(data: pathlib.Path, mem: dict, part: str) -> dict:
    """{label set: each run's document} of the mean particle token's fits (meantoken/<part>); {} until all are in."""
    d = data / "meantoken/jc1" if part == "jc1" else XD.path(data, "meantoken/xbx") / part.removeprefix("xbx/")
    files = {a: [d / f"{m}.json" for m in ms] for a, ms in mem.items()}
    if not all(p.exists() for ps in files.values() for p in ps):
        return {}
    docs = {a: [json.loads(p.read_text()) for p in ps] for a, ps in files.items()}
    bad = [p.name for a, ps in files.items() for p, d in zip(ps, docs[a])
           if d["model"] != p.stem or not str(d.get("readout")).startswith("pooled")]
    if bad:
        raise SystemExit(f"FATAL: meantoken/{part}: not the mean particle token of the run in the name: {bad}")
    return docs


def meantoken_eff(data: pathlib.Path, mem: dict, sig: str) -> dict:
    """{label set: each run's signal efficiency at 1% QCD acceptance, %}, on the class token's jets and mass window."""
    import v2_ssl as SS
    ref = SS._resonance_setup(json.loads((XD.path(data, "xbx_v5") / f"{sig}/mtx-l188-s1.json").read_text()), sig)
    docs = meantoken(data, mem, f"xbx/{sig}")
    if any(SS._resonance_setup(d, sig) != ref for v in docs.values() for d in v):
        raise SystemExit(f"FATAL: meantoken/xbx/{sig}: other jets or another window than the class token's fits")
    return {a: [100 * d["signals"][sig]["linear"]["eps_s_at_star"] for d in v] for a, v in docs.items()}


def jetclass(data: pathlib.Path, mem: dict, own: dict) -> dict:
    """{read-out: {label set: runs, %}} on JetClass: table 2's two and the mean particle token; {} until that is in."""
    docs = meantoken(data, mem, "jc1")
    return {**own, "Pool": {a: [100 * d["cells"]["best70"]["jc1"]["1000000"]["accuracy"] for d in v]
                            for a, v in docs.items()}} if docs else {}


def ssl_values(R, data: pathlib.Path, ssl: list) -> dict:
    """{read-out: the self-supervised runs' accuracies, %} for its row of table C3; {} while it is not shown."""
    import v2_ssl as SS
    if not ssl:
        return {}
    pool, attn, ft = SS.pooled_accuracy(data), SS.attn_accuracy(data), SS.ssl_ft(R, data)
    return {"Pool": [100 * pool[m] for m in ssl], "Attn": [100 * attn[m] for m in ssl],
            "Ft": [100 * R._ft(ft, "jc2", m, 1_000_000, "accuracy") for m in ssl]}


def ssl_jetclass(R, data: pathlib.Path, ssl: list) -> dict:
    """{read-out: the self-supervised runs' accuracies on JetClass, %}: the mean particle token's probe and fine-tuning."""
    import v2_ssl as SS
    docs = meantoken(data, {"SSL": ssl}, "jc1") if ssl else {}
    if not docs:
        return {}
    ft = SS.ssl_ft(R, data)
    return {"Pool": [100 * d["cells"]["best70"]["jc1"]["1000000"]["accuracy"] for d in docs["SSL"]],
            "Ft": [100 * R._ft(ft, "jc1", m, 1_000_000, "accuracy") for m in ssl]}


def ssl_mean_token(ssl: list, sets: dict, where: str) -> None:
    """Section 4.6: with the mean particle token's linear probe the self-supervised model is significantly below every label
    set. The runs' SDs only: the test sample adds less than 0.1 point."""
    bad = [a for a, v in sets.items() if np.mean(ssl) - np.mean(v) > -3 * np.hypot(np.std(ssl, ddof=1), np.std(v, ddof=1))]
    if bad:
        raise SystemExit(f"FATAL: v2_readouts: {where}: the self-supervised model's mean-token probe is not below {bad}")


def macros(R, data: pathlib.Path, runs: dict, own: dict, ssl: list = (), own_jc: dict | None = None) -> tuple[dict, list, str]:
    """({macro: value}, report lines, table C3). Macros: VRead<read-out><Lep>Acc<set> (mean, one decimal),
    VReadGap<read-out><Lep><difference>Raw, VReadEff<read-out><pair><difference>Raw, VReadClosed{Acc,Bb}Pct (the share
    of the 188 - 17 gap of the class token's linear probe that the attentive probe closes)."""
    mem = members(R, runs)
    acc, eff = accuracies(data, mem), efficiencies(data, mem)
    own = {**own, "Attn": {a: [100 * json.loads((data / f"attn/{m}.json").read_text())["test_accuracy"] for m in ms]
                           for a, ms in mem.items()}}
    check(acc, own)
    acc["Attn"][""] = own["Attn"]      # the accuracy at full precision: ties in the stored float16 scores move the last digit
    diffs = {(w, s, d): gap(acc[w][s], a, b) for w in acc for _, s in SCORES for a, b, d in STEPS}
    effs = {(w, dict(EFF_PAIRS)[p], d): gap(v, a, b) for (w, p), v in eff.items() for a, b, d in STEPS}
    guard(diffs, effs)
    out, lines = {}, []
    for w in acc:
        for _, s in SCORES:
            for a, aw in SETS:
                out[f"VRead{w}{s}Acc{aw}"] = f"{np.mean(acc[w][s][a]):.1f}"
                lines.append(f"READOUT {w}{s} {a}: " + ", ".join(f"{x:.3f}" for x in acc[w][s][a]))
    for (w, s, d), v in diffs.items():
        out[f"VReadGap{w}{s}{d}Raw"] = raw(*v)
        lines.append(f"READOUT gap {w}{s} {d}: {v[0]:+.3f} +- {v[1]:.3f} pts")
    for (w, p, d), v in effs.items():
        out[f"VReadEff{w}{p}{d}Raw"] = raw(*v)
        lines.append(f"READOUT eff {w} {p} {d}: {v[0]:+.3f} +- {v[1]:.3f} pts")
    share = lambda x, k: 100 * (1 - x[("Attn",) + k][0] / x[("Lin",) + k][0])        # noqa: E731
    out["VReadClosedAccPct"] = f"{share(diffs, ('', 'FullCoarse')):.0f}"
    out["VReadClosedLepAccPct"] = f"{share(diffs, ('Lep', 'FullCoarse')):.0f}"
    out["VReadLeptonShareWord"] = "a third"                 # guard()
    out["VReadClosedBbPct"] = f"{share(effs, ('Bb', 'FullCoarse')):.0f}"
    out.update(attentive_settings(data, [m for ms in mem.values() for m in ms] + list(R.INIT_BN_MODELS)))
    out.update(flavor(data, runs))
    out["VXbsNearFull"] = closest_class(data, runs["L188"])
    out.update(split_overlaps(data))
    out.update(test_spread(data, effs))
    out.update(big_pairs(data, ssl))
    out.update(big_range(data))
    lines += big_flavor(data)
    big_claims(data)
    out.update(big_sizes(data))
    out.update(big_random(data, [a for a in R.RAND], R.merge_status(pathlib.Path(__file__).resolve().parents[2])))
    out["VFrozenGpuHours"] = frozen_gpu_hours(data)
    out.update(small_sample(small_values(data, mem)))
    init = [100 * json.loads((data / f"attn/{m}.json").read_text())["test_accuracy"] for m in R.INIT_BN_MODELS]
    out["VReadAttnAccInit"] = f"{np.mean(init):.1f}"
    bb = lambda ms: np.mean([100 * json.loads((data / EFF_DIRS["Attn"] / f"{m}.json").read_text())["curves"]["bb_vs_cc"][EFF_KEY]
                             for m in ms])                                               # noqa: E731
    out["VReadEffAttnBbInit"], out["VReadEffAttnBbCoarse"] = f"{bb(R.INIT_BN_MODELS):.1f}", f"{bb(mem['R16_Q1']):.1f}"
    out["VReadEffAttnBbFull"], out["VReadEffFtBbCoarse"], out["VReadEffFtBbFull"] = (f"{np.mean(eff[w, 'bb_vs_cc'][a]):.1f}" for w, a in
                                                            (("Attn", "L188"), ("Ft", "R16_Q1"), ("Ft", "L188")))
    scratch = [json.loads((data / EFF_DIRS["Ft"] / f"scratch-s{k}.json").read_text()) for k in (1, 2, 3)]
    out["VReadEffFtBbScratch"] = f"{np.mean([100 * d['curves']['bb_vs_cc'][EFF_KEY] for d in scratch]):.1f}"
    out.update(lepton_pairs())
    out.update(rate_shift(data))
    own_ssl, jc, jc_ssl = ssl_values(R, data, ssl), jetclass(data, mem, own_jc or {}), ssl_jetclass(R, data, ssl)
    if own_ssl:
        ssl_mean_token(own_ssl["Pool"], acc["Pool"][""], "JetClass-II")
    if jc and jc_ssl:
        ssl_mean_token(jc_ssl["Pool"], jc["Pool"], "JetClass")
    return out, lines, table(data, mem, acc, diffs, R, own_ssl, jc, jc_ssl)


def attentive_settings(data: pathlib.Path, models: list) -> dict:
    """The attentive probe's size and training, from every model's metrics.json; one recipe for all."""
    docs = [json.loads((data / f"attn/{m}.json").read_text()) for m in models]
    got = {json.dumps([d["recipe"], d["probe_parameters"], d["n_read"]], sort_keys=True) for d in docs}
    if len(got) != 1:
        raise SystemExit(f"FATAL: v2_readouts: {len(got)} recipes of the attentive probe")
    r = docs[0]["recipe"]
    num = lambda x: f"{x:,}".replace(",", "{,}")                                      # noqa: E731
    power = lambda x: rf"\ensuremath{{10^{{{round(np.log10(x))}}}}}"                   # noqa: E731
    return {"VAttnParams": num(docs[0]["probe_parameters"]), "VAttnBatch": num(r["batch_size"]), "VAttnEpochs": str(r["epochs"]),
            "VAttnHeads": re.search(r"one (\d+)-head cross-attention", docs[0]["readout"])[1],
            "VAttnLr": power(r["lr"]), "VAttnWd": power(r["weight_decay"])}


def flavor(data: pathlib.Path, runs: dict) -> dict:
    """The signal efficiency at 1% background of the three flavor-boundary groupings with the attentive probe and after
    fine-tuning, for every pair of table C3, mean +- SD; the build stops unless they score the 188-class model's test jets."""
    import flav_third
    from v2_rev38 import PAIRS
    third = flav_third.third(pathlib.Path(__file__).resolve().parents[2], data)
    out = {}
    for r in ("Attn", "Ft"):
        curves = lambda m, d=data / EFF_DIRS[r]: json.loads((d / f"{m}.json").read_text())["curves"]      # noqa: E731
        ref = curves("mtx-l188-s1")
        for arm, w in (("FLAV_F0", "FlavZero"), ("FLAV_F1R", "FlavOneR"), ("FLAV_F1", "FlavOne")):
            docs = [curves(m) for m in [*runs[arm], *third.get(arm, [])]]
            for pair, pw in PAIRS:
                if {d[pair]["label_sha256"] for d in docs} != {ref[pair]["label_sha256"]}:
                    raise SystemExit(f"FATAL: v2_readouts: {r} {arm} {pair}: not the test jets of the 188-class model")
                v = [100 * d[pair][EFF_KEY] for d in docs]
                out[f"VEffOne{r}{pw}{w}"] = rf"{np.mean(v):.1f}\,$\pm$\,{np.std(v, ddof=1):.1f}"
    return out


def lepton_pairs() -> dict:
    """The pairs of classes that differ only by e <-> mu, and how many of them a random grouping labels differently, on
    average; the 43- and 17-class sets separate none (else the build stops)."""
    import csv
    maps = pathlib.Path(__file__).resolve().parents[2] / "configs/labelmaps"
    rows = {}
    for f in ("rung_label_maps.v1.csv", "rand_label_map.v2.csv"):
        for r in csv.DictReader((maps / f).open()):
            rows.setdefault(r["class_name"], {}).update(r)
    pairs = [(n.replace("m", "e"), n) for n in rows if "m" in n]                  # an m in a class name is a muon
    if any(a not in rows for a, _ in pairs):
        raise SystemExit("FATAL: v2_readouts: a class with a muon has no electron partner")
    split = {c: sum(rows[a][c] != rows[b][c] for a, b in pairs)
             for c in ("R42_Q1", "R16_Q1", *(f"RAND2_p{k}" for k in range(1, 6)))}
    if split["R42_Q1"] or split["R16_Q1"]:
        raise SystemExit(f"FATAL: v2_readouts: a nested set below 162 classes separates e from mu: {split}")
    return {"VLeptonPairs": str(len(pairs)),
            "VLeptonPairsRand": f"{np.mean([v for c, v in split.items() if c.startswith('RAND')]):.0f}"}


def rate_shift(data: pathlib.Path) -> dict:
    """How much the 188 - 17 difference in validation accuracy (points, JetClass-II, run 1) would change with each of the
    two models at its own best rate instead of the row's common one: the largest over the sizes, and at 10^6 jets."""
    import importlib.util
    import v2_sizes as SZ
    spec = importlib.util.spec_from_file_location("rate_search", SZ.REPO / "experiments/FT/rate_search.py")
    RS = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RS)
    b, cells, shift = SZ.builder(), json.loads((data / "budget/rate_search.json").read_text())["cells"], {}
    new = b.SIZES_NEW["jc2b"]
    for plan, sizes in ((b.sizes_search_plan(), True), (b.fixed_search_plan(), False)):
        for (task, n, kind), rates in plan.items():
            if (task, kind) != ("jc2b", "pre") or (n in new) != sizes:
                continue
            sched, row, gain = (b.sizes_steps(n), b.sizes_check(n)) if sizes else None, SZ.rate_cell(b, task, n, kind), {}
            for m in ("l188-s1", "r16q1-s1"):
                v = {lr: RS.cell_state(cells.get(RS._rel(d)), lr, n, b, sched)[0]
                     for lr, dirs in rates.items() for d in dirs if m in str(d)}
                if not all(isinstance(x, float) for x in v.values()):
                    raise SystemExit(f"FATAL: v2_readouts: rate search {task} {n} {m}: {v}")
                gain[m] = max(v.values()) - v[row]
            shift[n] = 100 * (gain["l188-s1"] - gain["r16q1-s1"])
    return {"VFtRateShiftMax": f"{max(map(abs, shift.values())):.1f}", "VFtRateShiftFull": f"{abs(shift[1_000_000]):.1f}"}


def split_overlaps(data: pathlib.Path) -> dict:
    """Jets that two samples share (experiments/EVAL/check_split_jets.py). A reconstructed downstream jet in a pretraining
    file, or a test jet with a generated jet of one, stops the build, and so does a control set (drawn from pretraining
    files) that is not found in full. VSplitTwinPct: the JetClass-II training jets at 10^6
    whose generated jet is also in a pretraining file; VSplitTopPct: the top-tagging test jets also in its training sample."""
    d = json.loads((data / "checks/split_jets.json").read_text())
    for name, s in d["sets"].items():
        if name.startswith("CONTROL"):
            if s["in_pretraining"]["B"] != (0 if name.endswith("/val") else s["jets"]):
                raise SystemExit(f"FATAL: v2_readouts: {name}: {s['in_pretraining']['B']} of {s['jets']} found")
            continue
        hit = {k: n for k, n in s["in_pretraining"].items() if n and (k in "ABD" or (k in "GE" and s["kind"] == "test"))}
        if hit:
            raise SystemExit(f"FATAL: v2_readouts: {name} shares jets with pretraining: {hit}")
    twin, top = d["sets"]["jc2_bal/train_N1000000_s1"], d["top_test_jets_in_training"]
    pair = d["sets"]["jc2_bal/pairs_train"]
    return {"VSplitTwinPct": f"{100 * twin['in_pretraining']['G'] / twin['jets']:.1f}",
            "VSplitTwinPairPct": f"{100 * pair['in_pretraining']['G'] / pair['jets']:.1f}",
            "VSplitTopPct": f"{100 * np.mean(list(top.values())) / d['sets']['top/test']['jets']:.1f}"}


SMALL_N = 1000          # the training size of section 4.2's comparison


def small_values(data: pathlib.Path, mem: dict) -> dict:
    """{quantity: {label set: each run's value}} of the class token's probes trained on SMALL_N jets: the 188-class
    accuracy (%) and the binary X->bb vs X->cc probe's rejection at 90%, the mean over its training samples."""
    out = {"accuracy": {}, "rejection": {}, "draws": set()}
    for a, ms in mem.items():
        docs = [json.loads((data / f"small_pairs/{m}.json").read_text()) for m in ms]
        if [d["model"] for d in docs] != list(ms):
            raise SystemExit(f"FATAL: v2_readouts: small_pairs of {a}: another run than the name says")
        cells = [d["binary"]["bb_vs_cc"][str(SMALL_N)]["rejection90"] for d in docs]
        out["accuracy"][a] = [100 * d["output188"][str(SMALL_N)]["accuracy"] for d in docs]
        out["rejection"][a] = [float(np.mean(c)) for c in cells]
        out["draws"] |= {len(c) for c in cells}
    return out


def small_sample(v: dict) -> dict:
    """Section 4.2: at SMALL_N jets the random groupings are above the 188-class model in accuracy and below it in charm
    rejection; the build stops when either no longer holds."""
    acc, rej = gap(v["accuracy"], "RAND", "L188"), gap(v["rejection"], "L188", "RAND")
    if not (acc[0] > 0 and rej[0] > 3 * rej[1] and len(v["draws"]) == 1):
        raise SystemExit(f"FATAL: v2_readouts: at {SMALL_N} jets random - 188 classes: accuracy {acc}, 188 - random rejection {rej}")
    out = {"VSmallN": f"{SMALL_N:,}".replace(",", "{,}"), "VSmallDrawsWord": {5: "five"}[v["draws"].pop()]}
    for q, w in (("accuracy", "Acc"), ("rejection", "Rej")):
        for a, aw in (("L188", "Full"), ("RAND", "Rand")):
            out[f"VSmall{w}{aw}Raw"] = raw(np.mean(v[q][a]), np.std(v[q][a], ddof=1))
    return out


BIG = {"Lin": "linear", "Attn": "attentive", "Ft": "fine-tuned"}
BIG_SETS = {"Full": "188", "Res": "162", "Mid": "43", "Coarse": "17", "Rand": "random"}
# drawn on the same samples later; each is read only once rejection.json holds it
BIG_MORE = {"FlavZero": "flavf0", "FlavOneR": "flavf1r", "FlavOne": "flavf1", "Init": "untrained"}
BIG_PAIRS = (("Bb", "bb_vs_cc"), ("Qb", "qcd_b_vs_light"))
BIG_ONE_RATIO = {("Lin", "Bb"): (("MidRand", "43/random"), ("FlavOneROne", "flavf1/flavf1r")),
                 ("Attn", "Bb"): (("MidRand", "43/random"),),
                 ("Ft", "Bb"): (("CoarseScratch", "17/scratch"), ("MidRand", "43/random")), ("Ft", "Qb"): (("FullRes", "188/162"),)}


def big_sets(data: pathlib.Path, pair: str, w: str, ssl: list = ()) -> dict:
    """{macro suffix: its record (rejection per run, mean, sd)} of one pair and readout: the label sets, after fine-tuning
    the networks trained from scratch, the flavor-boundary groupings and the untrained network where they are scored
    (BIG_MORE), and the self-supervised model (ssl: its runs) with the readouts it has."""
    names = {**BIG_SETS, **({"Scratch": "scratch"} if w == "Ft" else {})}
    got = json.loads((data / "large_pairs/rejection.json").read_text())[pair][BIG[w]]["0.9"]["sets"]
    out = {a: got[k] for a, k in names.items()} | {a: got[k] for a, k in BIG_MORE.items() if k in got}
    if ssl and w != "Lin":
        import v2_ssl
        out["Ssl"] = v2_ssl.big_rejection(data, pair, BIG[w])
    return out


def big_cell(mean: float, sd: float) -> str:
    """A rejection of the large samples as table C2 prints its rejections: whole numbers."""
    return " ".join(f"{x:,.0f}".replace(",", "{,}") for x in (mean, sd)).replace(" ", r"\,$\pm$\,")


def big_table(data: pathlib.Path, ssl: list = ()) -> str:
    """The table of the rejections behind figure 2's middle and right columns, and the ratio of the 188- to the nested
    17-class model; a row of BIG_MORE or of the self-supervised model only when it is scored."""
    cols = [(p, pair, w) for p, pair in BIG_PAIRS for w in BIG]
    sets = {(p, w): big_sets(data, pair, w, ssl) for p, pair, w in cols}
    rows = [(rf"\K{a.lower()}{{}} classes", a) for a in BIG_SETS if a != "Rand"] + [(r"\Kcoarse{} classes (random)", "Rand")]
    rows += [(r"\quad in one label", "FlavZero"), (r"\quad split at random", "FlavOneR"), (r"\quad split by $b$ quarks", "FlavOne"),
             (r"\VSslName{}", "Ssl"), ("untrained network", "Init"), ("trained from scratch", "Scratch")]
    rows = [(name, a) for name, a in rows if any(a in s for s in sets.values())]
    cell = lambda p, w, a: big_cell(sets[p, w][a]["mean"], sets[p, w][a]["sd"]) if a in sets[p, w] else "--"      # noqa: E731
    over = {"FlavZero": r"\multicolumn{7}{@{}l}{\Kcoarse{}-class groupings that treat the four-quark decays differently} \\" + "\n"}       # the block's heading
    body = [over.get(a, "") + f"{name} & " + " & ".join(cell(p, w, a) for p, _, w in cols) + r" \\" for name, a in rows]
    ratio = r"\Kfull{} / \Kcoarse{} classes & " + " & ".join(rf"\VBigRatio{w}{p}FullCoarse" for p, _, w in cols) + r" \\"
    return "\n".join((
        r"\begin{table}\centering",
        r"\caption{\textbf{Background rejection at 90\% signal efficiency for every pretrained model.} The rejection is the inverse of the "
        r"share of background jets kept, so higher is better. The signal is named first. All tests learn the \Kfull{} classes of JetClass-II "
        r"from \VProbeNTrain{} labeled jets and use the output probabilities. The linear probe reads the class token of the frozen network, "
        r"the attentive probe its particle tokens, and fine-tuning trains the whole network. Rows give the labels used in pretraining on JetClass-II. "
        r"\CapNested{} \CapRandom\CapSsl{} \CapFlavor{} The untrained network keeps its random weights. " +
        (r"The class token of the self-supervised model is not trained, so this model has no linear probe. " if ssl else "") +
        r"\CapLight{} The test samples hold \VBigNSigBb{} $X\to b\bar b$, \VBigNBkgBb{} $X\to c\bar c$, \VBigNSigQb{} QCD jets with a $b$ quark "
        r"and \VBigNBkgQb{} light ones. Entries are the mean $\pm$ one standard deviation over \CapRunsRandom. The last row is the ratio of the first to the "
        r"fourth row. Its uncertainty combines the standard errors of both means with that of the test sample.}\label{tab:bigrejection}",
        r"\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{$X\to b\bar b$ against $X\to c\bar c$} & \multicolumn{3}{c}{QCD with $b$ against light QCD} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        " & " + " & ".join(["linear probe & attentive probe & fine-tuned"] * 2) + r" \\", r"\midrule", *body,
        r"\midrule", ratio, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""))


def big_pairs(data: pathlib.Path, ssl: list = ()) -> dict:
    """The rejection at 90% signal efficiency of the 188-class scores on the large pair samples (experiments/EVAL/
    large_pair_rejection.py), mean and spread of the runs; the ratios of the 188- to the nested 17-class model with the
    runs' and the test sample's uncertainty in quadrature. The build stops when an order the text states does not hold."""
    doc, out, bad = json.loads((data / "large_pairs/rejection.json").read_text()), {}, []
    for w, readout in BIG.items():
        for p, pair in BIG_PAIRS:
            d = doc[pair][readout]["0.9"]
            s = d["sets"]
            out.update({f"VBig{w}{p}{a}": raw(x["mean"], x["sd"]) for a, x in big_sets(data, pair, w, ssl).items()})
            for a, k in (("FullCoarse", "188/17"), ("MidCoarse", "43/17"), ("RandCoarse", "random/17"), ("FullRand", "188/random")):
                r = d["ratios"][k]
                err = float(np.hypot(r["sd_of_means"], r["test"]))
                out[f"VBigRatio{w}{p}{a}"] = rf"{r['ratio']:.1f}\,$\pm$\,{err:.1f}"
                if not r["ratio"] - 1 > 3 * err:
                    bad.append((w, p, k, r["ratio"], err))
            for a, k in BIG_ONE_RATIO.get((w, p), ()):                                   # sections 4.1, 4.2, the mean ratio alone
                r = d["ratios"][k]
                out[f"VBigRatio{w}{p}{a}"] = f"{r['ratio']:.1f}"
                if not r["ratio"] - 1 > 3 * np.hypot(r["sd_of_means"], r["test"]):
                    bad.append((w, p, k, r["ratio"]))
            step = [s[x]["mean"] / s[y]["mean"] for x, y in (("188", "162"), ("162", "43"), ("43", "17"))]
            if p == "Bb" and not (max(step) == step[2] and s["43"]["mean"] > s["random"]["mean"]):
                bad.append((w, p, "largest step", step))
        out[f"VBigTest{w}"] = f"{100 * max(x['test'] / x['mean'] for x in doc['bb_vs_cc'][readout]['0.9']['sets'].values()):.0f}"
    x = doc["bb_vs_cc"]["fine-tuned"]["0.9"]["sets"]["188"]                              # section 3.6: counting against runs
    out["VBigCountFt"] = f"{100 / np.sqrt(np.mean(x['passing'])):.0f}"
    out["VBigRunSdFt"] = f"{100 * x['sd'] / x['mean']:.0f}"
    jets = json.loads((data / "large_pairs/jets.json").read_text())
    for p, pair in BIG_PAIRS:
        x = doc[pair]["fine-tuned"]["0.9"]["sets"]["188"]
        if round(x["rejection"][0] * x["passing"][0]) != jets[pair]["background"]:
            bad.append((pair, "background jets", jets[pair]))
        out |= {f"VBigN{s}{p}": f"{jets[pair][k]:,}".replace(",", "{,}") for s, k in (("Sig", "signal"), ("Bkg", "background"))}
    if bad:
        raise SystemExit(f"FATAL: v2_readouts: the text's statements on the large samples do not hold: {bad}")
    return out


def big_range(data: pathlib.Path) -> dict:
    """Section 4.1: how many times as much charm the fine-tuned nested 17-class model accepts as the 188-class one at the
    bottom efficiencies from 80% to 99% (the smallest and the largest ratio of the mean rejections of the stored curves),
    and section 3.4: the charm jets that pass the 188-class model at 90% and 80%, to the nearest ten. The build stops
    unless the difference is significant at every point (section 3.6: the runs' SDs, and the counting of the charm jets of
    each mean, in quadrature)."""
    curves = {}
    for a, stem in (("188", "mtx-l188"), ("17", "mtx-r16q1")):
        docs = [json.loads((data / f"curves_v2/large_ft/{stem}-s{k}.json").read_text()) for k in (1, 2, 3)]
        eps = np.asarray(docs[0]["eps_grid"], float)
        keep = (eps > 0.8 - 1e-9) & (eps < 0.99 + 1e-9)
        curves[a] = np.array([d["curves"]["bb_vs_cc"]["rejection"] for d in docs], object)[:, keep].astype(float)
        n = docs[0]["curves"]["bb_vs_cc"]["n_background"]
    mean, sd = ({a: f(c) for a, c in curves.items()} for f in (lambda c: c.mean(axis=0), lambda c: c.std(axis=0, ddof=1)))
    count = {a: m * np.sqrt(m / n) for a, m in mean.items()}                 # the same jets in every run: not reduced by them
    err = np.sqrt(sum(x[a] ** 2 for x in (sd, count) for a in mean))
    if not (mean["188"] - mean["17"] > 3 * err).all():
        raise SystemExit(f"FATAL: v2_readouts: section 4.1, 80% to 99% efficiency: {mean}, {err}")
    ratio, sets = mean["188"] / mean["17"], json.loads((data / "large_pairs/rejection.json").read_text())["bb_vs_cc"]["fine-tuned"]
    passing = {e: round(float(np.mean(sets[e]["sets"]["188"]["passing"])), -1) for e in ("0.9", "0.8")}
    return {"VBigRangeLo": f"{ratio.min():.1f}", "VBigRangeHi": f"{ratio.max():.1f}",
            "VBigPassFull": f"{passing['0.9']:.0f}", "VBigPassFullEighty": f"{passing['0.8']:.0f}"}


def ratio_table(data: pathlib.Path) -> str:
    """The charm rejection of the fine-tuned 188- and nested 17-class models and its ratio, after fine-tuning on 10^4 and
    10^5 jets at 90% bottom efficiency (big_sizes' source) and on the largest sample at 80% to 99% (big_range's curves). The
    ratio's uncertainty: the standard errors of the two means and the counting of the charm jets that pass; for the smaller
    samples the stored bootstrap of the test sample. The build stops unless the 90% row prints table C2's rejections and ratio."""
    fmt = lambda m, s: rf"{m:.1f}\,$\pm$\,{s:.1f}" if m < 100 else big_cell(m, s)                      # noqa: E731
    line = lambda n, e, a, b, r, err: f"{n} & {e} & {fmt(*a)} & {fmt(*b)} & " + rf"{r:.1f}\,$\pm$\,{err:.1f} \\"      # noqa: E731
    d = json.loads((data / "large_pairs/sizes.json").read_text())["bb_vs_cc"]["fine-tuned"]["0.9"]
    body = []
    for n in (10_000, 100_000):
        a, b, r = d["sets"][f"188_N{n}"], d["sets"][f"17_N{n}"], d["ratios"][f"188_N{n}/17_N{n}"]
        body.append(line(f"{n:,}".replace(",", "{,}"), 90, (a["mean"], a["sd"]), (b["mean"], b["sd"]), r["ratio"],
                         np.hypot(r["sd_of_means"], r["test"])))
    stat = {}
    for a, stem in (("188", "mtx-l188"), ("17", "mtx-r16q1")):
        docs = [json.loads((data / f"curves_v2/large_ft/{stem}-s{k}.json").read_text()) for k in (1, 2, 3)]
        eps, n_bkg = np.asarray(docs[0]["eps_grid"], float), docs[0]["curves"]["bb_vs_cc"]["n_background"]
        for e in (80, 85, 90, 95, 99):
            i = int(np.argmin(np.abs(eps - e / 100)))
            if abs(eps[i] - e / 100) > 1e-9:
                raise SystemExit(f"FATAL: v2_readouts: the curves have no point at {e}%")
            v = np.array([x["curves"]["bb_vs_cc"]["rejection"][i] for x in docs], float)
            stat[a, e] = v.mean(), v.std(ddof=1), n_bkg
    big = big_pairs(data)
    for e in (80, 85, 90, 95, 99):
        (m, s, n), (m2, s2, n2) = stat["188", e], stat["17", e]
        rel = np.sqrt((s / m) ** 2 / 3 + (s2 / m2) ** 2 / 3 + m / n + m2 / n2)
        body.append(line(r"\VProbeNTrain{}" if e == 80 else "", e, (m, s), (m2, s2), m / m2, m / m2 * rel))
        if e == 90 and not (rf"{m / m2:.1f}\,$\pm$\,{m / m2 * rel:.1f}" == big["VBigRatioFtBbFullCoarse"] and
                            [raw(m, s), raw(m2, s2)] == [big["VBigFtBbFull"], big["VBigFtBbCoarse"]]):
            raise SystemExit(f"FATAL: v2_readouts: the ratio table at 90%: {body[-1]}, table C2 {big['VBigRatioFtBbFullCoarse']}")
    return "\n".join((
        r"\begin{table}\centering",
        r"\caption{\textbf{Charm rejection after detailed and after coarse pretraining, at other sample sizes and efficiencies.} The networks are "
        r"pretrained on JetClass-II with \Kfull{} classes or with \Kcoarse{} classes, which ignore quark flavor and give $X\to b\bar b$ and "
        r"$X\to c\bar c$ one label. They are then fine-tuned on the given number of labeled jets to recognize the \Kfull{} classes. The bottom "
        r"efficiency is the share of $X\to b\bar b$ jets kept, and the rejection is the inverse of the share of $X\to c\bar c$ jets kept, so "
        r"higher is better. The ratio says how many times as many charm jets pass after pretraining on \Kcoarse{} classes. Rejections are the mean $\pm$ one standard "
        r"deviation over \CapRuns. The uncertainty of the ratio combines the standard errors of both means with that of the "
        r"test sample.}\label{tab:charmratio}",
        r"\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{@{}rcccc@{}}", r"\toprule",
        r"Labeled & Bottom & \multicolumn{2}{c}{Rejection of $X\to c\bar c$, pretrained with} & \\ \cmidrule(lr){3-4}",
        r"jets & efficiency (\%) & \Kfull{} classes & \Kcoarse{} classes & Ratio \\", r"\midrule", *body[:2], r"\midrule", *body[2:],
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""))


FLAVOR_ABOVE = {(w, "flavf1", b) for w in ("Lin", "Attn") for b in ("flavf1r", "flavf0")}      # section 4.2, significant


def big_flavor(data: pathlib.Path) -> list:
    """Section 4.2 on the flavor-boundary groupings, charm rejection at 90% bottom efficiency: with the frozen readouts the
    b-quark boundary is significantly above the other two, and no other difference is significant (section 3.6: three times
    the runs' SDs and the test sample's uncertainty of the difference in quadrature). The build stops when that no longer
    holds. Returns the log lines; none while a grouping has two runs."""
    doc, lines, bad = json.loads((data / "large_pairs/rejection.json").read_text())["bb_vs_cc"], [], []
    for w, readout in BIG.items():
        d = doc[readout]["0.9"]
        for a, b in (("flavf1", "flavf1r"), ("flavf1", "flavf0"), ("flavf1r", "flavf0")):
            if any(d["sets"].get(x, {"runs": 0})["runs"] < 3 for x in (a, b)):
                return []
            r = d["ratios"][f"{a}/{b}"]
            err = float(np.sqrt(d["sets"][a]["sd"] ** 2 + d["sets"][b]["sd"] ** 2 + r["test_difference"] ** 2))
            lines.append(f"FLAVOR {w} {a} - {b}: {r['difference']:.0f} +- {err:.0f}")
            if (r["difference"] > 3 * err) != ((w, a, b) in FLAVOR_ABOVE):
                bad.append(lines[-1])
    if bad:
        raise SystemExit(f"FATAL: v2_readouts: section 4.2 on the flavor-boundary groupings does not hold: {bad}")
    return lines


# sections 4.1 and 4.2: which model is significantly above which (True) or not (False) at 90% bottom efficiency, by readout
BIG_CLAIMS = [("bb_vs_cc", w, a, b, s) for a, b, ws in (("188", "17", (1, 1, 1)), ("random", "17", (1, 1, 0))) for w, s in zip(BIG, ws)]
BIG_CLAIMS += [("bb_vs_cc", "Ft", "17", "scratch", 1), ("qcd_b_vs_light", "Ft", "188", "162", 1), ("qcd_b_vs_light", "Ft", "17", "scratch", 0)]
BIG_CLAIMS += [("qcd_b_vs_light", w, a, b, s) for w in BIG for a, b, s in (("43", "17", 1), ("flavf1", "flavf1r", 0))]


def big_claims(data: pathlib.Path) -> None:
    """The build stops when a statement of BIG_CLAIMS no longer holds (section 3.6, as in big_flavor)."""
    doc, bad = json.loads((data / "large_pairs/rejection.json").read_text()), []
    for pair, w, a, b, above in BIG_CLAIMS:
        d = doc[pair][BIG[w]]["0.9"]
        r = d["ratios"][f"{a}/{b}"]
        err = float(np.sqrt(d["sets"][a]["sd"] ** 2 + d["sets"][b]["sd"] ** 2 + r["test_difference"] ** 2))
        if (r["difference"] > 3 * err) != bool(above) or r["difference"] < -3 * err:
            bad.append(f"{pair} {w} {a} - {b}: {r['difference']:.0f} +- {err:.0f}")
    if bad:
        raise SystemExit(f"FATAL: v2_readouts: sections 4.1 and 4.2 on the large samples do not hold: {bad}")


def big_random(data: pathlib.Path, arms: list, status: dict) -> dict:
    """Section 4.2: the charm rejection of the random groupings that merge X->bb with X->cc and of those that do not. The
    build stops when the linear probe's two means differ by more than their spreads, or when the merged ones are not above
    the nested 17-class model."""
    doc, out = json.loads((data / "large_pairs/rejection.json").read_text())["bb_vs_cc"], {}
    for w, readout in BIG.items():
        s = doc[readout]["0.9"]["sets"]
        v = {k: [x for a, x in zip(arms, s["random"]["rejection"], strict=True) if status[a]["bb_vs_cc"] == k]
             for k in ("merged", "apart")}
        m = {k: (float(np.mean(x)), float(np.std(x, ddof=1))) for k, x in v.items()}
        out |= {f"VBig{w}BbMerged": raw(*m["merged"]), f"VBig{w}BbApart": raw(*m["apart"])}
        spread = np.hypot(m["merged"][1], m["apart"][1])
        if w == "Lin" and not (abs(m["merged"][0] - m["apart"][0]) < spread and
                               m["merged"][0] - s["17"]["mean"] > 3 * np.hypot(m["merged"][1], s["17"]["sd"])):
            raise SystemExit(f"FATAL: v2_readouts: random groupings, linear probe: {v}, 17 classes {s['17']['mean']}")
    return out


def big_sizes(data: pathlib.Path) -> dict:
    """Section 4.3: the charm rejection at 90% bottom efficiency after fine-tuning on fewer jets (large_pair_rejection.py
    --sizes), and the ratio of the 188- to the nested 17-class model, its uncertainty as in big_pairs."""
    d, out = json.loads((data / "large_pairs/sizes.json").read_text())["bb_vs_cc"]["fine-tuned"]["0.9"], {}
    for w, n in (("EFour", 10_000), ("EFive", 100_000)):
        for a, k in (("Full", "188"), ("Mid", "43"), ("Coarse", "17")):
            out[f"VBig{w}{a}"] = raw(d["sets"][f"{k}_N{n}"]["mean"], d["sets"][f"{k}_N{n}"]["sd"])
        out[f"VBigN{w}"] = f"{n:,}".replace(",", "{,}")
        r = d["ratios"][f"188_N{n}/17_N{n}"]
        out[f"VBigRatio{w}"] = rf"{r['ratio']:.1f}\,$\pm$\,{np.hypot(r['sd_of_means'], r['test']):.1f}"
    out["VBigTestSizes"] = f"{100 * max(x['test'] / x['mean'] for x in d['sets'].values()):.0f}"
    x = d["sets"]["188_N100000"]
    out["VBigNSizes"] = f"{round(x['rejection'][0] * x['passing'][0]):,}".replace(",", "{,}")
    return out


def test_spread(data: pathlib.Path, effs: dict) -> dict:
    """Appendix B.5: the test sample's share of the X->bb efficiency at 1% X->cc (experiments/EVAL/eff_test_spread.py,
    bootstrap). The build stops when its means are not figure 2's, or when a difference the text states between nested
    sets is not above three times the runs' and the test sample's spread in quadrature."""
    doc = json.loads((data / "checks/eff_test_spread.json").read_text())
    out, bad = {}, []
    for w in EFF_DIRS:
        d = doc[w]["bb_vs_cc"]
        for a, b, step in STEPS:
            if f"{a}-{b}" in d["differences"] and "RAND" not in (a, b):
                m, sd = effs[w, "Bb", step]
                t = d["differences"][f"{a}-{b}"]
                if abs(m - t["mean"]) > 1e-3:
                    raise SystemExit(f"FATAL: v2_readouts: {w} {a}-{b}: {m} in figure 2, {t['mean']} resampled")
                if step in ("FullCoarse", "MidCoarse") and not m > 3 * np.hypot(sd, t["sd_test"]):
                    bad.append((w, step, m, sd, t["sd_test"]))
        out[f"VEffTestDiff{w}"] = f"{d['differences']['L188-R16_Q1']['sd_test']:.1f}"
    if bad:
        raise SystemExit(f"FATAL: v2_readouts: bottom efficiency differences within the test sample's spread: {bad}")
    d = doc["Attn"]["bb_vs_cc"]
    flav = {f"{d['sets'][a]['sd_test']:.1f}" for a in ("FLAV_F0", "FLAV_F1R", "FLAV_F1")}
    out["VEffTestFlav"] = " to ".join(sorted(flav)[::max(len(flav) - 1, 1)])
    if d["n_signal"] != d["n_background"]:
        raise SystemExit("FATAL: v2_readouts: X->bb vs X->cc test sides differ")
    out["VEffTestNSide"] = f"{d['n_signal']:,}".replace(",", "{,}")
    out["VEffTestNPass"] = f"{d['n_background'] / 100:.0f}"
    return out


FROZEN_GPU_HOURS = 340      # extraction and resonance fits, docs/ops/probe_gpuh_1214.txt; before the attentive probes
MEAN_TOKEN_GPU_HOURS = 28   # the mean particle token's extraction, from the pods' times (21-22 Dec 2026)
FLAVOR_THIRD_GPU_HOURS = 6.5    # the third flavor-boundary runs' extraction, from the pods' times (21-25 Dec 2026)
FIRST_XBX_GPU_HOURS = 13.4      # of FROZEN_GPU_HOURS: signal features and fits of the first resonance study (rows A7, A8)
XBX_GPU_HOURS = None            # the present study's feature extraction, from the pods' times: to be metered when it ends


def frozen_gpu_hours(data: pathlib.Path) -> str:
    """The frozen-feature evaluations' GPU hours to ten hours: those above and the attentive probes' own."""
    import flav_third
    s = sum(json.loads(p.read_text())["timing"]["total_s"] for p in sorted((data / "attn").glob("*.json")))
    h = FROZEN_GPU_HOURS + MEAN_TOKEN_GPU_HOURS + s / 3600
    if flav_third.third(pathlib.Path(__file__).resolve().parents[2], data):
        h += FLAVOR_THIRD_GPU_HOURS
    if XD.new(data):
        if XBX_GPU_HOURS is None:
            return r"\pending{to be measured}"
        h += XBX_GPU_HOURS - FIRST_XBX_GPU_HOURS
    return f"{round(h, -1):.0f}"


def closest_class(data: pathlib.Path, runs: list) -> str:
    """X->bs at 1% QCD acceptance from the pretrained X->bq output of the 188-class model (fit_xbx's zero_shot_xbq)."""
    v = [100 * json.loads((XD.path(data, "xbx") / f"xbs/{m}.json").read_text())["signals"]["xbs"]["zero_shot_xbq"]["eps_s_at_star"]
         for m in runs]
    return f"{np.mean(v):.1f}"


def table(data: pathlib.Path, mem: dict, acc: dict, diffs: dict, R, ssl: dict | None = None, jc: dict | None = None,
          jc_ssl: dict | None = None) -> str:
    """Table C3: the 188-class accuracy per read-out, the same with e and mu counted together, and the gaps. ssl: the
    self-supervised model's row (ssl_values), beside the label sets' mean-token probes; its class token is untrained.
    jc: the same read-outs on JetClass (jetclass), a third block; jc_ssl: the self-supervised row there (ssl_jetclass)."""
    mlp = lambda m, d="fits_v5_mlp": 100 * json.loads((data / f"linprobe/{d}/{m}.json").read_text())[     # noqa: E731
        "cells"]["best70"]["jc2bal"]["accuracy"]
    m188 = {a: [mlp(m) for m in ms] for a, ms in mem.items()}
    init = [100 * json.loads((data / f"attn/{m}.json").read_text())["test_accuracy"] for m in R.INIT_BN_MODELS]
    cells = lambda d, k: json.loads((data / f"linprobe/{d}/init-s{k}.json").read_text())["cells"]["init_bn"]["jc2bal"]  # noqa: E731
    lin0 = [100 * cells("fits_v5", k)["1000000"]["accuracy"] for k in (1, 2, 3)]
    mlp0 = [100 * cells("fits_v5_mlp", k)["accuracy"] for k in (1, 2, 3)]
    name = {a: rf"\K{w.lower()}{{}} classes" for a, w in SETS[:-1]} | {"RAND": r"\Kcoarse{} classes (random)"}
    cols = ("Lin", "Mlp", "Pool", "Attn", "Ft")

    def val(w: str, s: str, a: str) -> str:
        if w == "Mlp":
            return "--" if s else cell(m188[a])
        return cell(acc[w][s][a])

    def diff(w: str, s: str, d: tuple) -> str:
        if w == "Mlp":
            return "--" if s else rf"${gap(m188, *d[:2])[0]:.2f}$\,$\pm$\,{gap(m188, *d[:2])[1]:.2f}"
        return rf"${diffs[w, s, d[2]][0]:.2f}$\,$\pm$\,{diffs[w, s, d[2]][1]:.2f}"
    gaps = ((r"\Kfull{} $-$ \Kcoarse{} classes", ("L188", "R16_Q1", "FullCoarse")),
            (r"random $-$ \Kmid{} classes", ("RAND", "R42_Q1", "RandMid")))
    body = []
    for s, head in (("", r"\Kfull{} classes of JetClass-II"), ("Lep", r"\Kfull{} classes of JetClass-II, with electron and muon decays counted as one class")):
        body.append(rf"\midrule \multicolumn{{6}}{{@{{}}l}}{{\textit{{{head}}}}} \\")
        body += [f"{name[a]} & " + " & ".join(val(w, s, a) for w in cols) + r" \\" for a, _ in SETS]
        if ssl and not s:
            import v2_ssl
            body.append(f"{v2_ssl.SSL_LABEL} & " + " & ".join(cell(ssl[w]) if w in ssl else "--" for w in cols) + r" \\")
        if not s:
            body.append("untrained network & " + " & ".join([cell(lin0), cell(mlp0), "--", cell(init), "--"]) + r" \\")
        body += [f"{t} & " + " & ".join(diff(w, s, d) for w in cols) + r" \\" for t, d in gaps]
    if jc:
        diff_jc = lambda v, a, b: rf"${gap(v, a, b)[0]:.2f}$\,$\pm$\,{gap(v, a, b)[1]:.2f}"      # noqa: E731
        body.append(r"\midrule \multicolumn{6}{@{}l}{\textit{Ten classes of JetClass}} \\")
        body += [f"{name[a]} & " + " & ".join(cell(jc[w][a]) if w in jc else "--" for w in cols) + r" \\" for a, _ in SETS]
        if jc_ssl:
            import v2_ssl
            body.append(f"{v2_ssl.SSL_LABEL} & " + " & ".join(cell(jc_ssl[w]) if w in jc_ssl else "--" for w in cols) + r" \\")
        body += [f"{t} & " + " & ".join(diff_jc(jc[w], *d[:2]) if w in jc else "--" for w in cols) + r" \\" for t, d in gaps]
    return "\n".join((
        r"\begin{table}\centering",
        r"\caption{\textbf{Accuracy (\%) of the same networks in five tests.} Rows give the labels used in pretraining on JetClass-II. \CapNested{} \CapRandom" +
        (r"\CapSsl" if ssl else "") + r"{} The untrained network keeps its random weights. The column heads name what each test reads. The linear probe, the MLP probe with one hidden layer and the "
        r"attentive probe leave the network frozen, and fine-tuning trains it as a whole. All tests use \VProbeNTrain{} labeled jets of JetClass-II" +
        (r" or \FtSizeESix{} of JetClass" if jc else "") + r". The second block adds the scores of classes that differ only by exchanging electrons and muons. "
        r"Higher is better. " + (r"The class token of the self-supervised model is not trained, so it has no value there. " if ssl else "") +
        r"Entries are the mean $\pm$ one standard deviation over \CapRunsRandom. Rows with a minus sign give differences in percentage points, "
        r"for the nested sets between networks with the same seed.}"
        r"\label{tab:mlpgap}",
        r"\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{class token} & mean particle token & particle tokens & whole network \\",
        r" & linear probe & MLP probe & linear probe & attentive probe & fine-tuned \\", *body,
        r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""))
