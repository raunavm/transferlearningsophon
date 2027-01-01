"""Two checks of the read-outs on JetClass-II (experiments/EVAL/gpu_check_points.py of branch gpu-checks), printed in the appendix.

  attn_small/points.json  the attentive and the linear probe trained on 10^3, 10^4, 10^5 and the largest sample of labeled
                          jets, three runs a set: table tab:attnsmall and one sentence of section 4.4. A set enters the
                          table once every size has all its runs.
  fresh_cls/points.json   fine-tuning on the largest sample with the class token, the class-attention blocks and the final
                          normalization starting from random values, as they do for the self-supervised model: one run each
                          of the 188- and the nested 17-class model (appendix app:fresh)
  fresh_cls/jetclass.json the same on the largest JetClass sample, three runs of the nested 17-class model
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import v2_readouts as RO

SMALL, FRESH, FRESH_JC = "attn_small/points.json", "fresh_cls/points.json", "fresh_cls/jetclass.json"
SIZES = (1_000, 10_000, 100_000, 1_000_000)
WORD = {1_000: "EThree", 10_000: "EFour", 100_000: "EFive"}
PROBES = (("attentive", "Attn", "Attentive probe on the particle tokens"), ("linear_probe", "Lin", "Linear probe on the class token"))
ROWS = (("188", "L188", r"\Kfull{} classes"), ("43", "R42_Q1", r"\Kmid{} classes"), ("17", "R16_Q1", r"\Kcoarse{} classes"),
        ("untrained", "INIT", "untrained network"))
NEAR = 1.0      # points of accuracy within which a comparison after fine-tuning needs the control in three runs (user, 23 Dec)


def _read(p: pathlib.Path) -> dict:
    return json.loads(p.read_text())


def small(data: pathlib.Path, mem: dict) -> dict:
    """{probe: {label set: {jets: accuracy of each run, %}}}, mem: {label set: runs}. Stops when a value the paper also
    prints elsewhere (table C3, figure B2) is another one here."""
    sets, out, bad = _read(data / SMALL)["sets"], {}, []
    for probe, _, _ in PROBES:
        for k, a, _ in ROWS:
            if any(set(sets[k][probe][str(n)]["runs"]) != set(mem[a]) for n in SIZES for probe, _, _ in PROBES):
                continue
            v = {n: [100 * sets[k][probe][str(n)]["runs"][m]["accuracy"] for m in mem[a]] for n in SIZES}
            for i, m in enumerate(mem[a]):
                want = {SIZES[-1]: _read(data / f"attn/{m}.json")["test_accuracy"]} if probe == "attentive" else \
                    {} if a == "INIT" else {n: _read(data / f"probe_scaling/{m}.json")["cells"]["jc2bal"][str(n)]["accuracy"] for n in SIZES}
                bad += [(probe, m, n, v[n][i], 100 * x) for n, x in want.items() if abs(v[n][i] - 100 * x) > 1e-6]
            out.setdefault(probe, {})[a] = v
    if bad:
        raise SystemExit(f"FATAL: v2_checks: {SMALL} differs from the paper's own probes: {bad}")
    return out


def small_macros(v: dict) -> dict:
    """The gap between the 188- and the nested 17-class model below the largest sample, and both probes of the 188-class
    model on 10^3 jets. Stops when a statement of section 4.4 or of the appendix does not hold."""
    gap = {(w, n): RO.gap({a: x[n] for a, x in v[p].items()}, "L188", "R16_Q1") for p, w, _ in PROBES for n in SIZES}
    fall = gap["Attn", SIZES[1]], gap["Attn", SIZES[-1]]
    first = v["attentive"]["L188"][SIZES[0]], v["linear_probe"]["L188"][SIZES[0]]
    bad = [n for n in SIZES[1:] if not gap["Attn", n][0] < gap["Lin", n][0]]
    if bad or not fall[0][0] - fall[1][0] > 3 * np.hypot(fall[0][1], fall[1][1]) or not max(first[0]) < min(first[1]):
        raise SystemExit(f"FATAL: v2_checks: the text's statements on the small samples do not hold: {bad}, {fall}, {first}")
    out = {f"VSmall{w}Gap{WORD[n]}Raw": RO.raw(*g) for (w, n), g in gap.items() if n in WORD}
    return out | {f"VSmall{w}FullEThreeRaw": RO.raw(np.mean(x), np.std(x, ddof=1)) for w, x in zip(("Attn", "Lin"), first)}


def small_table(v: dict) -> str:
    body = []
    for p, _, head in PROBES:
        body.append(rf"\midrule \multicolumn{{5}}{{@{{}}l}}{{\textit{{{head}}}}} \\")
        body += [f"{name} & " + " & ".join(RO.cell(v[p][a][n]) for n in SIZES) + r" \\" for _, a, name in ROWS if a in v[p]]
        gaps = [RO.gap({a: x[n] for a, x in v[p].items()}, "L188", "R16_Q1") for n in SIZES]
        body.append(r"\Kfull{} $-$ \Kcoarse{} classes & " + " & ".join(rf"{m:.2f}\,$\pm$\,{s:.2f}" for m, s in gaps) + r" \\")
    power = lambda n: rf"$10^{{{round(np.log10(n))}}}$"      # noqa: E731
    return "\n".join((
        r"\begin{table}\centering",
        r"\caption{\textbf{Accuracy (\%) of two probes on the frozen networks with fewer labeled jets.} Rows give the labels used in pretraining on "
        r"JetClass-II, and columns the number of labeled jets that train the probe to recognize the \Kfull{} classes. \Kmid{} classes merge all QCD jets, merge "
        r"electrons with muons and keep only the heaviest quark of a decay ($b$, $c$ or light), and \Kcoarse{} ignore quark flavor. The untrained network keeps "
        r"its random weights. Higher is better. The largest sample holds \VProbeNTrain{} jets. Entries are the mean $\pm$ one standard deviation over "
        r"\CapRuns. The last row of each block is a difference in percentage points between networks with the same seed.}\label{tab:attnsmall}",
        r"\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        "Labeled jets & " + " & ".join(power(n) for n in SIZES) + r" \\", *body,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""))


def fresh_macros(data: pathlib.Path, ft: dict) -> dict:
    """The 188- and the nested 17-class model's accuracy and X->bb efficiency at 1% X->cc (%) after fine-tuning from the
    pretrained class-attention layers (Stored) and from random ones (Fresh). ft: {model: fine-tuned accuracy} of table C3."""
    models = _read(data / FRESH)["models"]
    if set(models) != {"mtx-l188-s1", "mtx-r16q1-s1"}:
        raise SystemExit(f"FATAL: v2_checks: {FRESH} holds {sorted(models)}; appendix app:fresh reports one run of each model")
    out, acc = {}, {}
    for m, a in (("mtx-l188-s1", "Full"), ("mtx-r16q1-s1", "Coarse")):
        if abs(models[m]["stored"]["accuracy"] - ft[m]) > 1e-9:
            raise SystemExit(f"FATAL: v2_checks: {FRESH} {m}: {models[m]['stored']['accuracy']}, table C3's {ft[m]}")
        for k, w in (("stored", "Stored"), ("fresh", "Fresh")):
            acc[w, a] = 100 * models[m][k]["accuracy"]
            out[f"VFreshAcc{a}{w}"] = f"{acc[w, a]:.2f}"
            out[f"VFreshEff{a}{w}"] = f"{100 * models[m][k]['bb_eff_at_1pct_cc']:.1f}"
    return out | {f"VFreshGap{w}": f"{acc[w, 'Full'] - acc[w, 'Coarse']:.2f}" for w in ("Stored", "Fresh")}


def jetclass_control(data: pathlib.Path, stored: list, ssl_acc: list = (), scratch: list = (), test: bool = False) -> dict:
    """The nested 17-class model's accuracy on the largest JetClass sample (%, mean +- SD over its three runs) from the
    pretrained class-attention layers and from random ones. stored, ssl_acc, scratch: the fine-tuned accuracies (%) of that
    model's runs, of the self-supervised model's and of training from scratch. Section 4.6 says that the self-supervised
    model is significantly below the first two and above the third: else the build stops (TEST NUMBERS are not checked).
    The test sample's terms are taken as independent, which is larger than the paired one."""
    doc = _read(data / FRESH_JC)
    runs = [doc["models"][f"mtx-r16q1-s{k}"] for k in (1, 2, 3)]
    acc = {w: [100 * r[w]["accuracy"] for r in runs] for w in ("stored", "fresh")}
    if np.abs(np.subtract(acc["stored"], stored)).max() > 1e-6:
        raise SystemExit(f"FATAL: v2_checks: {FRESH_JC}: {acc['stored']}, the paper's own {stored}")
    for name, ref, want in (("17 classes", stored, -1), ("17 classes, new layers", acc["fresh"], -1), ("scratch", scratch, 1)):
        if len(ssl_acc) and not test:
            m, r = np.mean(ssl_acc), np.mean(ref)
            sigma = np.sqrt(np.var(ssl_acc, ddof=1) + np.var(ref, ddof=1) + sum(x * (100 - x) for x in (m, r)) / doc["n_jets"])
            if want * (m - r) <= 3 * sigma:
                raise SystemExit(f"FATAL: v2_checks: section 4.6 on JetClass does not hold: self-supervised minus {name} "
                                 f"{m - r:+.2f} +- {sigma:.2f}")
    return {f"VFreshJc{w}": rf"{np.mean(v):.2f}\,$\pm$\,{np.std(v, ddof=1):.2f}" for w, v in (("Stored", acc["stored"]), ("Fresh", acc["fresh"]))}


def control_line(data: pathlib.Path, ssl_acc: list, sets: dict, test: bool) -> str:
    """The self-supervised model always fine-tunes from random class-attention layers. When its accuracy is within NEAR points
    of a label set's ({name: accuracies, %}), the comparison needs FRESH in three runs of both models: the build stops, a
    TEST NUMBERS build only says so."""
    near = sorted(a for a, v in sets.items() if abs(np.mean(v) - np.mean(ssl_acc)) < NEAR)
    runs = _read(data / FRESH)["models"]
    lack = [f"mtx-{b}-s{k}" for b in ("l188", "r16q1") for k in (1, 2, 3) if f"mtx-{b}-s{k}" not in runs]
    line = f"SSL fine-tuned accuracy within {NEAR:g} point of: {near or 'no label set'}; control without {lack or 'no run'}"
    if near and lack and not test:
        raise SystemExit(f"FATAL: {line}; run the control before this comparison is written (docs/ops/brief_1223.txt)")
    return line
