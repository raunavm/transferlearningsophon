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
  bootstrap_ssl/<file>.json   the paired test-jet bootstraps (build_boot_tests_jobs.py --ssl)
"""
from __future__ import annotations

import json
import math
import pathlib
import re

# the switch: off until the user decides where the model stands in the paper and what it is called (SSL_LABEL, the row
# name of every table, is provisional)
SHOW = False
SSL, SSL_LABEL, SSL_RUNS = "MPM", "self-supervised", "configs/arms/v2_ssl_runs.txt"
SSL_SPEC = "experiments/MTX/k8s/v2/job-mtx2-mpmcfm-s1-raunav.yaml"
SSL_FT, SSL_POOLED, ATTN = "budget/ssl_metrics.json", "linprobe/pooled", "attn"
XBX, SIGNALS, BOOT = "xbx_ssl_v5", ("xbb", "xbs"), "bootstrap_ssl"
CURVES = ("curves_v2/pairs188_pooled", "curves_v2/pairs188_attn", "curves_v2/pairs188_ft_ssl")
# {bootstrap: the supervised one on the same test jets} (scripts/build_boot_tests_jobs.py ssl_inputs)
BOOT_PAIRS = "pooled_jc2bal_pairs_bb_vs_cc.json"
BOOTS = {**{f: "bootstrap/l3_v5/probe_jc2bal_N1000000.json" for f in
            ("pooled_jc2bal_N1000000.json", "attn_jc2bal_N1000000.json", "ft_jc2bal_N1000000.json")},
         BOOT_PAIRS: "bootstrap/l3_v5/probe_jc2bal_pairs_bb_vs_cc.json"}
FAMILIES = {CURVES[0]: "pairs188_pooled", CURVES[1]: "pairs188_attn", CURVES[2]: "pairs188_ft_ssl"}
HEAD_LR = 5e-3      # the head's learning rate in every fine-tuning cell of a pretrained network (table B2)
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
    return {"VSslMaskPct": f"{100 * num('mpm.py', 'DEFAULT_MASK_RATE'):g}", "VSslIdWeight": f"{num('mpm_cfm.py', 'ID_WEIGHT'):g}",
            "VSslSmoothing": f"{num('mpm_cfm.py', 'ID_LABEL_SMOOTHING'):g}", "VSslHidden": f"{num('mpm_cfm.py', 'HIDDEN'):g}",
            "VSslLr": rf"\ensuremath{{{lr / 10 ** exp:g}\times10^{{{exp}}}}}"}


def products(data: pathlib.Path, run: str) -> list:
    """What the tables read of one run."""
    return [data / SSL_POOLED / f"{run}.json", data / ATTN / f"{run}.json", *(data / d / f"{run}.json" for d in CURVES),
            *(data / XBX / s / f"{run}.json" for s in SIGNALS)]


def shown(root: pathlib.Path, data: pathlib.Path) -> list:
    """The self-supervised runs when SHOW is on and each has products, else []. With every run in, a missing product or
    one on other jets than the label sets' (check) stops the build."""
    runs = ssl_runs(root)
    if not SHOW or not all(any(p.exists() for p in products(data, m)) for m in runs):
        return []
    need = [p for m in runs for p in products(data, m)] + [data / SSL_FT] + [data / BOOT / f for f in BOOTS]
    lack = [str(p.relative_to(data)) for p in need if not p.exists()]
    if lack:
        raise SystemExit(f"FATAL: the self-supervised runs are pulled without {lack}")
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
    attn = attn_accuracy(data)
    acc = lambda f, m: boots[f]["models"].get(m, {}).get("accuracy", {}).get("value", float("nan"))     # noqa: E731
    for m in runs:
        for f, a in (("pooled_jc2bal_N1000000.json", pooled[m]), ("attn_jc2bal_N1000000.json", attn[m]),
                     ("ft_jc2bal_N1000000.json", ft[f"leg_jc2b/{m.removeprefix('mtx-')}/N1000000/s1"]["accuracy"])):
            if not abs(acc(f, m) - a) < SAME_ACC:
                bad.append(f"{BOOT}/{f} {m}: accuracy {acc(f, m)}, the read-out's {a}")
        bad += identity(data, m, {k: c for k, c in ft.items() if k.split("/")[1] == m.removeprefix("mtx-")})
    # fine-tuning: the number of test jets of each task (and, top and quark-gluon, their labels) as the label sets' cells
    jets = lambda c: (c.get("n_jets"), c.get("label188_sha256"))      # noqa: E731
    want = {t: jets(c) for k, c in fixed.items() for t in [k.split("/")[0]]}
    bad += [f"{SSL_FT} {k}: test jets {jets(c)}, the label sets' {want.get(k.split('/')[0])}" for k, c in ft.items()
            if jets(c) != want.get(k.split("/")[0])]
    # the resonance benchmark: the grid, the mass window and the jets of the 188-class model's linear probe
    for s in SIGNALS:
        ref = _resonance_setup(read(f"xbx_v5/{s}/mtx-l188-s1.json"), s)
        for m in runs:
            d = read(f"{XBX}/{s}/{m}.json")
            if d["model"] != m or not str(d.get("readout")).startswith("pooled") or _resonance_setup(d, s) != ref:
                bad.append(f"{XBX}/{s}/{m}.json: {d['model']}, read-out {d.get('readout')}, {_resonance_setup(d, s)}; "
                           f"the label sets' {ref}")
    if bad:
        raise SystemExit("FATAL: self-supervised products:\n" + "\n".join(bad))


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
        want(f"{XBX}/{s} checkpoint", read(f"{XBX}/{s}/{run}.json")["checkpoint"], "best70")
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
    return {**{k: d[k] for k in ("window", "mx", "grid", "linear_only")},
            **{k: v[k] for k in ("n_train_per_class", "n_val", "n_sig_in_window", "n_qcd_in_window", "eps_b_star")},
            **{k: v["linear"][k] for k in ("n_s", "n_b")}}


def resonance(data: pathlib.Path, runs: list, s: str) -> list:
    """Each run's signal efficiency in percent at the working point, linear probe on the mean particle token."""
    return [100 * json.loads((data / XBX / s / f"{m}.json").read_text())["signals"][s]["linear"]["eps_s_at_star"]
            for m in runs]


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
