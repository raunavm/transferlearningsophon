"""The self-supervised model (masked particle modeling following MPMv2; PIs 18 Dec 2026, LEDGER 2026-12-18) and the
attentive probe in the v2 build. Tables and macros name either only when shown() returns the runs: SHOW is on and every
product below is pulled for all three runs; otherwise the build is the one without them, unchanged. The runs are listed
in configs/arms/v2_ssl_runs.txt, never in v2_paper_runs.txt, so the model is no arm of mlst_results._paper().

  budget/ssl_metrics.json     fine-tuning, experiments/FT/budget_metrics.py --expect-ssl (job-budget-readout-ssl)
  linprobe/pooled/<run>.json  the linear probe on the mean particle token, experiments/EVAL/pooled_probe.py (the
                              self-supervised model's class token is untrained)
  attn/<model>.json           the attentive probe's metrics.json, experiments/EVAL/attentive_probe.py
  curves_v2/<CURVES>/<run>.json  the 188-class read-outs on the class pairs, experiments/FT/roc_points.py pairs188
  xbx_ssl_v5/{xbb,xbs}/<run>.json  the resonance benchmark's linear probe on the mean particle token,
                              experiments/XBS/fit_xbx.py (build_xbx_jobs.py --ssl-tag)
  bootstrap_ssl/<file>.json   the paired test-jet bootstraps (build_boot_tests_jobs.py --ssl); eff_test_spread.json, when
                              it is there, the X->bb efficiency's (EVAL/eff_test_spread.py's format, set SSL)
  large_pairs/rejection_ssl.json  the rejections at 90% signal efficiency on the large pair samples: large_pair_rejection.py
                              --ssl, sets "ssl" (the runs in SSL_RUNS' order), "17" and "188", ratios "ssl/17", "188/ssl"
  compute/<run>.json, budget/ft_attempts_ssl.json  the GPU hours of their pretraining and of every fine-tuning attempt
  large_pairs/jets_ssl.json   jets.json's records of the jets scored, and "networks": {<frozen|ft>__<run>: checkpoint_sha256}
                              from large_pair_scores.py's <network>.json
"""
from __future__ import annotations

import json
import math
import pathlib
import re

import numpy as np

import xbx_data as XD
from v2_readouts import ACC_TOL

# the switch: off until the user decides where the model stands in the paper and what it is called (SSL_LABEL, the row
# name of every table, is provisional)
SHOW = True
SSL, SSL_LABEL, SSL_RUNS = "MPM", "self-supervised", "configs/arms/v2_ssl_runs.txt"
SSL_SPEC = "experiments/MTX/k8s/v2/job-mtx2-mpmcfm-s1-raunav.yaml"
SSL_FT, SSL_POOLED, ATTN = "budget/ssl_metrics.json", "linprobe/pooled", "attn"
ATTEMPTS = "ft_attempts_ssl.json"
BIG, BIG_JETS = "large_pairs/rejection_ssl.json", "large_pairs/jets_ssl.json"
XBX, SIGNALS, BOOT = "xbx_ssl_v5", ("xbb", "xbs"), "bootstrap_ssl"
CURVES = ("curves_v2/pairs188_pooled", "curves_v2/pairs188_attn", "curves_v2/pairs188_ft_ssl")
# {bootstrap: the supervised one on the same test jets} (scripts/build_boot_tests_jobs.py ssl_inputs)
BOOT_PAIRS = "pooled_jc2bal_pairs_bb_vs_cc.json"
BOOTS = {**{f: "bootstrap/l3_v5/probe_jc2bal_N1000000.json" for f in
            ("pooled_jc2bal_N1000000.json", "attn_jc2bal_N1000000.json", "ft_jc2bal_N1000000.json")},
         BOOT_PAIRS: "bootstrap/l3_v5/probe_jc2bal_pairs_bb_vs_cc.json"}
FAMILIES = {CURVES[0]: "pairs188_pooled", CURVES[1]: "pairs188_attn", CURVES[2]: "pairs188_ft"}     # as roc_points.py pairs188 writes them
HEAD_LR = 5e-3      # the head's learning rate in every fine-tuning cell of a pretrained network (table B2)
# files of ssl_test_numbers.py carry this key; such numbers are built only into a paper with the words on every page
TEST_MARK, CHECKPOINT = "TEST NUMBERS", "paper/journal/v2/checkpoint.tex"
TIES = ACC_TOL / 100     # a fraction (ACC_TOL is in points): a probe's own accuracy against that of its float16 scores, which the
#                          bootstrap reads and where two can tie; at most 7.3e-5 attentive, 1.8e-5 mean token (22 Dec)
SAME_ACC = 5e-5     # half the last printed digit; the supervised fits and their bootstraps agree to 2.7e-5


def _load(d: pathlib.Path) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))} if d.is_dir() else {}


def ssl_runs(root: pathlib.Path) -> list:
    """['mtx-mpmcfm-s1', ...]: the self-supervised runs (SSL_RUNS), run 1 first."""
    return [ln.strip() for ln in (root / SSL_RUNS).read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def settings(root: pathlib.Path) -> dict:
    """The settings the Methods paragraph and appendix_ssl.tex quote, from the training code and run 1's job."""
    code = {f: (root / "experiments/MTX" / f).read_text() for f in ("mpm.py", "mpm_cfm.py")}
    num = lambda f, k: float(re.search(rf"^{k} = ([\d.]+)", code[f], re.M)[1])                      # noqa: E731
    lr = float(re.search(r"--start-lr[ =]+([\d.e-]+)", (root / SSL_SPEC).read_text())[1])
    exp = math.floor(math.log10(lr))
    dec = {k: int(num("mpm.py", f"DEFAULT_DEC_{k}")) for k in ("LAYERS", "HEADS", "DIM")}      # run 1's job sets none of them
    classes = len(re.search(r"^ID_CLASSES = \((.*?)\)", code["mpm.py"], re.M | re.S)[1].split(","))
    word = {2: "two", 3: "three", 4: "four", 6: "six", 8: "eight"}
    return {"VSslDecLayersWord": word[dec["LAYERS"]], "VSslDecHeadsWord": word[dec["HEADS"]], "VSslDecDim": str(dec["DIM"]),
            "VSslFlowLayersWord": word[int(num("mpm_cfm.py", "N_BLOCKS"))], "VSslIdClassesWord": word[classes],
            "VSslMaskPct": f"{100 * num('mpm.py', 'DEFAULT_MASK_RATE'):g}", "VSslIdWeight": f"{num('mpm_cfm.py', 'ID_WEIGHT'):g}",
            "VSslSmoothing": f"{num('mpm_cfm.py', 'ID_LABEL_SMOOTHING'):g}", "VSslHidden": f"{num('mpm_cfm.py', 'HIDDEN'):g}",
            "VSslLr": rf"\ensuremath{{{lr / 10 ** exp:g}\times10^{{{exp}}}}}"}


def products(data: pathlib.Path, run: str) -> list:
    """What the tables read of one run."""
    return [data / SSL_POOLED / f"{run}.json", data / ATTN / f"{run}.json", *(data / d / f"{run}.json" for d in CURVES),
            *(XD.path(data, XBX) / s / f"{run}.json" for s in SIGNALS)]


def shown(root: pathlib.Path, data: pathlib.Path) -> list:
    """The self-supervised runs when SHOW is on and any has a product, else []. A missing product of any run or one on
    other jets than the label sets' (check) stops the build."""
    runs = ssl_runs(root)
    if not SHOW or not any(any(p.exists() for p in products(data, m)) for m in runs):
        return []
    need = [p for m in runs for p in products(data, m)] + [data / SSL_FT, data / BIG, data / BIG_JETS] + [
        data / BOOT / f for f in BOOTS] + [data / f"compute/{m}.json" for m in runs] + [data / "budget" / ATTEMPTS]
    lack = [str(p.relative_to(data)) for p in need if not p.exists()]
    if lack:
        raise SystemExit(f"FATAL: the self-supervised runs are pulled without {lack}")
    if any(TEST_MARK in p.read_text() for p in need) and TEST_MARK not in (root / CHECKPOINT).read_text():
        raise SystemExit(f"FATAL: {TEST_MARK} in a paper that does not say so on its pages")
    check(data, runs)
    return runs


def status(root: pathlib.Path, data: pathlib.Path) -> str | None:
    """A line for the build log when SHOW is on and a run has no product yet, else None."""
    return None if not SHOW or shown(root, data) else \
        "self-supervised model left out: no product pulled for " + ", ".join(
            m for m in ssl_runs(root) if not any(p.exists() for p in products(data, m)))


def check(data: pathlib.Path, runs: list) -> None:
    """Each product scores the test jets of the label sets it is printed beside, and the bootstraps the same fits and
    cells; every difference stops the build. The curves' and the attentive probe's jets are checked where they are read
    (v2_rev38.e2more, attn_accuracy)."""
    read = lambda rel: json.loads((data / rel).read_text())      # noqa: E731
    bad = []
    boots = {f: read(f"{BOOT}/{f}") for f in BOOTS}
    for f, ref in BOOTS.items():
        if boots[f]["jets_sha256"] != read(ref)["jets_sha256"]:
            bad.append(f"{BOOT}/{f}: not the test jets of {ref}")
        bad += [f"{BOOT}/{f}: no {m}" for m in runs if m not in boots[f]["models"]]
    ft, fixed, pooled = read(SSL_FT)["cells"], read("budget/fixed_metrics.json")["cells"], pooled_accuracy(data)
    # both probes' files of these runs also hold the accuracy of the float16 scores; fine-tuning keeps one array for both
    attn = {m: read(f"{ATTN}/{m}.json").get("test_accuracy_stored", float("nan")) for m in runs}
    mean = {m: read(f"{SSL_POOLED}/{m}.json")["cells"]["best70"]["jc2bal"]["1000000"].get("accuracy_stored", float("nan")) for m in runs}
    for d, own, kept in ((ATTN, attn_accuracy(data), attn), (SSL_POOLED, pooled, mean)):
        bad += [f"{d}/{m}: accuracy {own[m]}, its stored scores' {kept[m]}" for m in runs if not abs(own[m] - kept[m]) < TIES]
    acc = lambda f, m: boots[f]["models"].get(m, {}).get("accuracy", {}).get("value", float("nan"))     # noqa: E731
    for m in runs:
        for f, a in (("pooled_jc2bal_N1000000.json", mean[m]), ("attn_jc2bal_N1000000.json", attn[m]),
                     ("ft_jc2bal_N1000000.json", ft[f"leg_jc2b/{m.removeprefix('mtx-')}/N1000000/s1"]["accuracy"])):
            if not abs(acc(f, m) - a) < SAME_ACC:
                bad.append(f"{BOOT}/{f} {m}: accuracy {acc(f, m)}, the read-out's {a}")
        bad += identity(data, m, {k: c for k, c in ft.items() if k.split("/")[1] == m.removeprefix("mtx-")})
    bad += large_pairs(data, runs)
    # fine-tuning: the number of test jets of each task (and, top and quark-gluon, their labels) as the label sets' cells
    jets = lambda c: (c.get("n_jets"), c.get("label188_sha256"))      # noqa: E731
    want = {t: jets(c) for k, c in fixed.items() for t in [k.split("/")[0]]}
    bad += [f"{SSL_FT} {k}: test jets {jets(c)}, the label sets' {want.get(k.split('/')[0])}" for k, c in ft.items()
            if jets(c) != want.get(k.split("/")[0])]
    # the resonance benchmark: the grid, the mass window and the jets of the 188-class model's linear probe
    for s in SIGNALS:
        ref = _resonance_setup(json.loads((XD.path(data, "xbx_v5") / s / "mtx-l188-s1.json").read_text()), s)
        for m in runs:
            d = json.loads((XD.path(data, XBX) / s / f"{m}.json").read_text())
            if d["model"] != m or not str(d.get("readout")).startswith("pooled") or _resonance_setup(d, s) != ref:
                bad.append(f"{XBX}/{s}/{m}.json: {d['model']}, read-out {d.get('readout')}, {_resonance_setup(d, s)}; "
                           f"the label sets' {ref}")
    if bad:
        raise SystemExit("FATAL: self-supervised products:\n" + "\n".join(bad))


def large_pairs(data: pathlib.Path, runs: list) -> list:
    """What is wrong with the rejections on the large pair samples: other jets than the label sets', another network than
    the runs' own, or a record that is not of all runs."""
    read = lambda rel: json.loads((data / rel).read_text())      # noqa: E731
    doc, ref, own, bad = read(BIG), read("large_pairs/jets.json"), read(BIG_JETS), []
    nets = own.get("networks", {})
    if set(nets) != {f"{f}__{m}" for f in ("frozen", "ft") for m in runs} or not all(nets.values()):
        bad.append(f"{BIG_JETS}: networks {sorted(nets)}")
    bad += [f"{BIG_JETS}: frozen {m} is not the attentive probe's checkpoint" for m in runs
            if nets.get(f"frozen__{m}") != read(f"{ATTN}/{m}.json")["checkpoint_sha256"]]
    for pair, jets in ref.items():
        if own.get(pair) != jets:
            bad.append(f"{BIG_JETS} {pair}: {own.get(pair)}, the label sets' {jets}")
        for readout in ("attentive", "fine-tuned"):
            x = doc[pair][readout]["0.9"]["sets"]["ssl"]
            sup = read("large_pairs/rejection.json")[pair][readout]["0.9"]["sets"]
            for a, k in (("ssl/17", "17"), ("188/ssl", "188")):
                own_k, r = doc[pair][readout]["0.9"]["sets"][k], doc[pair][readout]["0.9"]["ratios"][a]
                if own_k["passing"] != sup[k]["passing"]:
                    bad.append(f"{BIG} {pair} {readout}: the {k}-class runs pass {own_k['passing']}, not {sup[k]['passing']}")
                if not math.isclose(abs(r["difference"]), abs(x["mean"] - own_k["mean"]), rel_tol=1e-6):
                    bad.append(f"{BIG} {pair} {readout} {a}: difference {r['difference']}, not of these sets")
            if x["runs"] != len(runs) or [round(r * n) for r, n in zip(x["rejection"], x["passing"])] != [jets["background"]] * len(runs):
                bad.append(f"{BIG} {pair} {readout}: {x['runs']} runs, not {jets['background']} background jets each")
    return bad


def identity(data: pathlib.Path, run: str, ft: dict) -> list:
    """What does not come from this run's checkpoint (audit 21 Dec, 1e): every product names the run and, where it records
    it, the one checkpoint (the epoch of lowest validation loss among the last ten); the attentive probe is trained as
    the label sets'; every fine-tuning cell's head trains at HEAD_LR."""
    read = lambda rel: json.loads((data / rel).read_text())      # noqa: E731
    a, ref, p = read(f"{ATTN}/{run}.json"), read(f"{ATTN}/mtx-l188-s1.json"), read(f"{SSL_POOLED}/{run}.json")
    sha, bad = a["checkpoint_sha256"], []
    want = lambda what, got, w: bad.append(f"{run} {what}: {got}, not {w}") if got != w else None      # noqa: E731
    want("attentive probe", (a["model"], pathlib.Path(a["run_dir"]).name, a["checkpoint_tag"]), (run, run, "best70"))
    want("attentive probe's training", (a["n_read"], a["recipe"]), (ref["n_read"], ref["recipe"]))
    want("mean-token probe", (p["model"], p.get("checkpoint_sha256")), (run, sha))
    for rel, family in FAMILIES.items():
        d = read(f"{rel}/{run}.json")
        want(rel, (d["model"], d["family"]), (run, family))
    for s in SIGNALS:
        x = json.loads((XD.path(data, XBX) / s / f"{run}.json").read_text())
        want(f"{XBX}/{s} checkpoint", (x["checkpoint"], x.get("checkpoint_sha256")), ("best70", sha))
    for k, c in ft.items():
        ic = c.get("init_checkpoint") or {}
        want(f"fine-tuning {k} start", (pathlib.Path(ic.get("run_dir", "")).name, ic.get("metric"), ic.get("sha256")),
             (run, "-val.loss", sha))
        lr = float(c["recipe"]["lr"]) * float(c["recipe"].get("head_lr_mult") or "nan")
        if not math.isclose(lr, HEAD_LR, rel_tol=1e-6):
            bad.append(f"{run} fine-tuning {k}: head rate {lr}, not {HEAD_LR}")
    return bad


def _resonance_setup(d: dict, s: str) -> dict:
    v = d["signals"][s]
    return {**{k: d[k] for k in ("window", "mx", "grid")},
            **{k: v[k] for k in ("n_train_per_class", "n_val", "n_sig_in_window", "n_qcd_in_window", "eps_b_star")},
            **{k: v["linear"][k] for k in ("n_s", "n_b")}}


def resonance(data: pathlib.Path, runs: list, s: str) -> list:
    """Each run's signal efficiency in percent at the working point, linear probe on the mean particle token."""
    return [100 * json.loads((XD.path(data, XBX) / s / f"{m}.json").read_text())["signals"][s]["linear"]["eps_s_at_star"]
            for m in runs]


def big_rejection(data: pathlib.Path, pair: str, readout: str) -> dict:
    """The runs' rejection at 90% signal efficiency on the large pair samples (large_pair_rejection.py's record)."""
    return json.loads((data / BIG).read_text())[pair][readout]["0.9"]["sets"]["ssl"]


def bb_rej90(data: pathlib.Path, runs: list) -> list:
    """Each run's X->bb rejection of X->cc at 90% signal efficiency, binary linear probe on the mean particle token."""
    d = json.loads((data / BOOT / BOOT_PAIRS).read_text())["models"]
    return [d[m]["r90"]["value"] for m in runs]


def ssl_ft(R, data: pathlib.Path) -> dict:
    """{task key: {init (mpmcfm-s<k>): {N: [record]}}} of the self-supervised model's fine-tuning, as mlst_results.load_ft's
    per (R: mlst_results); {} until SSL_FT is pulled. The read-out is written only complete
    (build_ft_budget_jobs.ssl_readout_spec); each cell must be the builder's folder for its run (ssl_readout_cells) and,
    on JetClass-II and JetClass, have run at its row's recorded rate (SSL_ROW_RATE) and schedule; else the build stops."""
    path = data / SSL_FT
    if not path.exists():
        return {}
    doc, b = json.loads(path.read_text()), R._rate_builder()
    want = b.ssl_readout_cells()
    if doc.get("missing") or set(doc["cells"]) != set(want):
        raise SystemExit(f"FATAL: {path}: missing {doc.get('missing')}, cells {sorted(set(doc['cells']) ^ set(want))[:5]} "
                         "differ from build_ft_budget_jobs.ssl_readout_cells; used complete or not at all")
    rows = {f"{b.TASKS[c['task']][4]}/{c['init']}/N{c['n']}/s1": c for c in b.ssl_row_cells(with_search=True)}
    for k, rec in doc["cells"].items():
        got, c = rec.get("recipe") or {}, rows.get(k)
        if rec.get("dir") != want[k] or c is not None and (
                float(got.get("lr", "nan")) != float(c["lr"]) or str(got.get("max_epochs")) != str(c["epochs"])
                or str(got.get("steps_per_epoch")) != str(c["spe"] // b.BATCH) or f"_N{c['n']}_" not in str(got.get("subset"))):
            raise SystemExit(f"FATAL: {path} {k}: folder {rec.get('dir')}, recipe {got}; the builder's is {want[k]}"
                             + (f" at {c['lr']}, {c['epochs']} checks of {c['spe'] // b.BATCH} steps" if c else ""))
    out = {}
    for (key, init, n), recs in R._budget_cells(path).items():
        out.setdefault(key, {}).setdefault(init, {})[n] = recs
    return out


def pooled_accuracy(data: pathlib.Path) -> dict:
    """{model: 188-class accuracy} of the linear probe on the mean particle token (class-balanced JetClass-II, 10^6
    training jets: pooled_probe.py's cells.best70.jc2bal.1000000) of every model pulled to SSL_POOLED; {} until then."""
    return {m: d["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"] for m, d in _load(data / SSL_POOLED).items()}


def attn_accuracy(data: pathlib.Path) -> dict:
    """{model: 188-class test accuracy} of the attentive probe (class-balanced JetClass-II, 10^6 training jets) of every
    model pulled to ATTN; {} until then. Every model must have been scored on one set of test jets, checked against the
    linear probes' test labels (attentive_probe.py --check-labels)."""
    docs = _load(data / ATTN)
    sha = {d["test_label188_sha256"] for d in docs.values()}
    unchecked = sorted(m for m, d in docs.items() if not d.get("labels_checked_against"))
    if len(sha) > 1 or unchecked:
        raise SystemExit(f"FATAL: {data / ATTN}: {len(sha)} sets of test labels; not checked against the linear probes' "
                         f"test labels: {unchecked}")
    return {m: d["test_accuracy"] for m, d in docs.items()}


# ------------------------------------------------------------------ the case the text states (paper/journal/v2/ssl_cases.tex)
CASES = ("below", "level", "above", "full")
SIGMA = 3.0                                   # v2_sizes.SIGMA: an effect is above three times its uncertainty
EFF_KEY, BB = "eps_s_at_eps_b_0.01", "bb_vs_cc"
EFF_DIRS = {"Attn": (CURVES[1], CURVES[1]), "Ft": (CURVES[2], "curves_v2/pairs188_ft_rwc")}    # (this model's, the label sets')
REFS = (("Coarse", "R16_Q1"), ("Full", "L188"))
EFF_BOOT = f"{BOOT}/eff_test_spread.json"


def case(coarse: tuple, full: tuple) -> str:
    """The case of (difference, uncertainty) to the nested 17-class and to the 188-class model: below or level with the
    17-class model, above it, or above it and not resolved from the 188-class model (full). No sentence of ssl_cases.tex
    says that this model is above the 188-class one: that stops the build."""
    if abs(coarse[0]) <= SIGMA * coarse[1]:
        return "level"
    if coarse[0] < 0:
        return "below"
    if full[0] > SIGMA * full[1]:
        raise SystemExit(f"FATAL: v2_ssl: {full[0]:+.3g} above the 188-class model, uncertainty {full[1]:.3g}: ssl_cases.tex has no "
                         "sentence for it")
    return "above" if full[0] < -SIGMA * full[1] else "full"


def eff_variance(doc: dict) -> float:
    """The test sample's variance (points^2) of one network's X->bb efficiency at 1% X->cc, from its stored curve: the
    binomial terms of the signal jets and, through the curve's slope, of the charm jets that set the threshold (as
    mlst_results.xbx_side; its SD is 4 to 16% above the bootstrap of checks/eff_test_spread.json for the nested sets)."""
    c = doc["curves"][BB]
    eps_s, eps_b = zip(*((g, 1 / r) for g, r in zip(doc["eps_grid"], c["rejection"]) if r is not None))
    slope = float(np.diff(np.interp((0.008, 0.012), eps_b, eps_s))[0]) / 0.004
    e = c[EFF_KEY]
    return 1e4 * (e * (1 - e) / c["n_signal"] + slope ** 2 * 0.01 * 0.99 / c["n_background"])


def compare(R, data: pathlib.Path, per: dict, runs: dict, ssl: list) -> dict:
    """{(read-out, quantity): {"runs": this model's values, "Coarse" | "Full": (mean, SD of the differences by run
    number, uncertainty)}} in points against the nested 17- and the 188-class model. Read-outs Attn (the attentive probe)
    and Ft; quantities Acc (188-class accuracy, 10^6 training jets) and Bb (X->bb efficiency at 1% X->cc). The
    uncertainty is rule L3's: the two sets' run SDs and the test sample's in quadrature, the paired bootstrap where it
    exists, for Bb else both sides' analytic terms."""
    read = lambda rel: json.loads((data / rel).read_text())      # noqa: E731
    acc, ft = attn_accuracy(data), ssl_ft(R, data)
    value = {("Attn", "Acc"): lambda m: 100 * acc[m],
             ("Ft", "Acc"): lambda m: 100 * R._ft(ft if m in ssl else per, "jc2", m, 1_000_000, "accuracy")}
    for w, (own, sup) in EFF_DIRS.items():
        value[w, "Bb"] = lambda m, own=own, sup=sup: 100 * read(f"{own if m in ssl else sup}/{m}.json")["curves"][BB][EFF_KEY]
    boot = read(EFF_BOOT) if (data / EFF_BOOT).exists() else None

    def test_variance(w: str, q: str, arm: str, delta: float) -> float:
        ms = list(runs[arm])
        if q == "Bb" and boot is None:
            return sum(float(np.mean([eff_variance(read(f"{d}/{m}.json")) for m in side]))
                       for d, side in zip(EFF_DIRS[w], (ssl, ms)))
        if q == "Bb":
            f, (mean, sd) = EFF_BOOT, (boot[w][BB]["differences"][f"SSL-{arm}"][k] for k in ("mean", "sd_test"))
        else:
            f = f"{BOOT}/{w.lower()}_jc2bal_N1000000.json"
            got = [d["accuracy"] for d in read(f)["diffs"].values() if (d["a"], d["b"]) == (ssl, ms)]
            if len(got) != 1:
                raise SystemExit(f"FATAL: {f}: {len(got)} differences of {ssl} and {ms}")
            mean, sd = 100 * got[0]["delta"], 100 * got[0]["boot_sd"]
        if abs(mean - delta) > (ACC_TOL if (w, q) == ("Attn", "Acc") else 0.01):      # points; float16 scores there, as TIES
            raise SystemExit(f"FATAL: {f} {w} {arm}: difference {mean:.4f}, the read-outs' {delta:.4f}")
        return sd ** 2

    out = {}
    for (w, q), get in value.items():
        a = [get(m) for m in ssl]
        out[w, q] = {"runs": a}
        for name, arm in REFS:
            b = [get(m) for m in runs[arm]]
            if [m[-3:] for m in ssl] != [m[-3:] for m in runs[arm]]:
                raise SystemExit(f"FATAL: {ssl} and {runs[arm]} are not paired by run number")
            d = np.subtract(a, b)
            sigma = math.sqrt(np.var(a, ddof=1) + np.var(b, ddof=1) + test_variance(w, q, arm, float(d.mean())))
            out[w, q][name] = (float(d.mean()), float(d.std(ddof=1)), sigma)
    return out


def big_compare(data: pathlib.Path) -> dict:
    """{read-out: {"Coarse" | "Full": (difference of the mean X->cc rejections at 90% X->bb efficiency, this model less the
    nested 17- or the 188-class model; its uncertainty; the ratio of the means and its uncertainty)}} on the large pair
    samples. The difference's uncertainty is that of compare: both run SDs and the test sample's, here from the replicas
    the sets share. The ratio is ssl/17 and 188/ssl, its uncertainty as v2_readouts.big_pairs'."""
    doc, out = json.loads((data / BIG).read_text())[BB], {}
    for w, readout in (("Attn", "attentive"), ("Ft", "fine-tuned")):
        s, q = doc[readout]["0.9"]["sets"], doc[readout]["0.9"]["ratios"]
        out[w] = {name: (s["ssl"]["mean"] - s[ref]["mean"],
                         math.sqrt(s["ssl"]["sd"] ** 2 + s[ref]["sd"] ** 2 + q[k]["test_difference"] ** 2),
                         q[k]["ratio"], math.hypot(q[k]["sd_of_means"], q[k]["test"]))
                  for name, ref, k in (("Coarse", "17", "ssl/17"), ("Full", "188", "188/ssl"))}
    return out


def big_text(data: pathlib.Path) -> dict:
    """Section 4.6 on the large pair samples: {VSslBigMore{Attn,Ft}Bb: how many times as much charm this model accepts as the
    nested 17-class model, at 90% bottom efficiency}. The build stops when a statement there fails: with both readouts
    significantly below 17 classes for charm and no significant difference for light jets; after fine-tuning
    significantly above training from scratch for charm and no significant difference for light jets (the test sample's
    terms of these two as if independent, which is the larger error). Test numbers are not checked."""
    text = (data / BIG).read_text()
    doc, sup, out, bad = json.loads(text), json.loads((data / "large_pairs/rejection.json").read_text()), {}, []
    for w, readout in (("Attn", "attentive"), ("Ft", "fine-tuned")):
        d = doc[BB][readout]["0.9"]
        out[f"VSslBigMore{w}Bb"] = rf"{1 / (q := d['ratios']['ssl/17'])['ratio']:.1f}\,$\pm$\,{math.hypot(q['sd_of_means'], q['test']) / q['ratio'] ** 2:.1f}"
        for pair, seventeen, scratch in ((BB, -1, 1), ("qcd_b_vs_light", 0, 0)):
            d = doc[pair][readout]["0.9"]
            a, refs = d["sets"]["ssl"], [("17", d["sets"]["17"], d["ratios"]["ssl/17"]["test_difference"], seventeen)]
            if w == "Ft":
                b = sup[pair][readout]["0.9"]["sets"]["scratch"]
                refs.append(("scratch", b, math.hypot(a["test"], b["test"]), scratch))
            for name, b, test, want in refs:
                delta, sigma = a["mean"] - b["mean"], math.sqrt(a["sd"] ** 2 + b["sd"] ** 2 + test ** 2)
                if (delta > SIGMA * sigma) - (delta < -SIGMA * sigma) != want:
                    bad.append(f"{pair} {readout} minus {name}: {delta:+.0f} +- {sigma:.0f}")
    if bad and TEST_MARK not in text:
        raise SystemExit(f"FATAL: v2_ssl: section 4.6 on the large samples does not hold: {bad}")
    return out


def gpu_hours(R, data: pathlib.Path, ssl: list) -> dict:
    """{macro: GPU hours or GPU types}: the runs' pretraining, training and validation passes, and every fine-tuning attempt, the rate
    search included, counted as the supervised ones (mlst_results.table_compute, ft_hours)."""
    epochs = [e for m in ssl for e in json.loads((data / f"compute/{m}.json").read_text())["epochs"]]
    pre = sum(e["train_seconds"] + e["val_seconds"] for e in epochs)
    ft = R.ft_hours(data, ATTEMPTS)
    if ft["n_unknown"] or not ft["n_attempts"]:
        raise SystemExit(f"FATAL: {ATTEMPTS}: {ft['n_attempts']} attempts, {ft['n_unknown']} without a start")
    # an attempt stopped before it recorded its card counts when another attempt names the card of its node
    atts = [a for v in json.loads((data / "budget" / ATTEMPTS).read_text())["cells"].values() for a in v]
    if lost := {a["node"] for a in atts if not a["gpu"]} - {a["node"] for a in atts if a["gpu"]}:
        raise SystemExit(f"FATAL: {ATTEMPTS}: an attempt without its GPU on {sorted(map(str, lost))}")
    types = {*ft["pre"], *ft["scratch"]} - {"GPU not recorded"}
    return {"VSslPreGpuHours": f"{pre / 3600:,.0f}".replace(",", "{,}"),
            "VSslFtGpuHours": f"{sum(ft['pre'].values()) + sum(ft['scratch'].values()):,.0f}".replace(",", "{,}"),
            "VSslGpuTypes": R.gpu_families({R.gpu_name(e["device"]) for e in epochs}), "VSslFtGpuTypes": R.gpu_families(types)}


def case_macros(R, data: pathlib.Path, per: dict, runs: dict, ssl: list) -> tuple[dict, list]:
    """(macros, report lines). VSslCase{Acc,Bb}: the attentive probe's case, VSslCaseFt{Acc,Bb} the fine-tuned network's,
    VSslFtSame{Acc,Bb} yes or no; the means VSslAcc{Attn,Ft}, VSslEff{Attn,Ft}Bb (%); the differences by run number,
    this model less the label set, VSslGap{Attn,Ft}{Acc,Bb}{Full,Coarse}Raw (points).
    The same cases for the X->cc rejection at 90% on the large samples, VSslCaseBigBb, VSslCaseFtBigBb and VSslFtSameBigBb
    (user 22 Dec, added to the comparison above), with the ratios VSslBigRatio{Attn,Ft}BbCoarse, this model over the nested
    17-class model, and ...Full, the 188-class model over this one."""
    got, out, lines, cases = compare(R, data, per, runs, ssl), gpu_hours(R, data, ssl), [], {}
    for (w, q), d in got.items():
        cases[w, q] = case(d["Coarse"][::2], d["Full"][::2])
        out[f"VSslAcc{w}" if q == "Acc" else f"VSslEff{w}Bb"] = f"{np.mean(d['runs']):.1f}"
        for name, _ in REFS:
            m, sd, sigma = d[name]
            out[f"VSslGap{w}{q}{name}Raw"] = f"{m:.4f}" + r"\,$\pm$\," + f"{sd:.4f}"
            lines.append(f"SSL {w} {q} minus {name}: {m:+.3f} +- {sd:.3f} points, uncertainty {sigma:.3f}, ratio {m / sigma:+.2f}")
        lines.append(f"SSL {w} {q}: case {cases[w, q]}")
    for w, d in big_compare(data).items():
        cases[w, "BigBb"] = case(d["Coarse"][:2], d["Full"][:2])
        for name, (delta, sigma, r, err) in d.items():
            n = 1 if r >= 0.95 else 2      # a ratio below one: two decimals, or its uncertainty prints as 0.0
            out[f"VSslBigRatio{w}Bb{name}"] = rf"{r:.{n}f}\,$\pm$\,{err:.{n}f}"
            lines.append(f"SSL {w} rejection at 90% minus {name}: {delta:+.0f}, uncertainty {sigma:.0f}, ratio {delta / sigma:+.2f}")
        lines.append(f"SSL {w} rejection at 90%: case {cases[w, 'BigBb']}")
    out.update(big_text(data))
    for q in ("Acc", "Bb", "BigBb"):
        out.update({f"VSslCase{q}": cases["Attn", q], f"VSslCaseFt{q}": cases["Ft", q],
                    f"VSslFtSame{q}": "yes" if cases["Attn", q] == cases["Ft", q] else "no"})
    return out, lines
