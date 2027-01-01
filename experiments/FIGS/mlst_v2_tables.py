#!/usr/bin/env python3
"""Tables 1 (versions A and B), 2 and 3 of the rewritten paper, the abstract's numbers and the tests of its clauses
(PI 2026-11-24, LEDGER RW-4, RW-5, RW-9; docs/STYLE.md sections 2-4).

Every value is read through the paper's build: make_tables.build runs once, and the arguments it gives
mlst_results.table_summary and table_tests (the probe fits, the fine-tuning cells, the runs, each tested difference)
are kept, so a cell here is the run values the old tables printed, formatted for the new ones. A fine-tuned cell is
the one-rule cell at its row's recorded rate (mlst_results.merge_fixed) or the word "pending". Table 1 is read from the
class maps (configs/labelmaps). Nothing is typed by hand.

    python3 experiments/FIGS/mlst_v2_tables.py      # writes paper/journal/v2/tables/
"""
from __future__ import annotations

import csv
import decimal
import json
import math
import pathlib
import re
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import flav_third as FT  # noqa: E402
import gen_third as GEN  # noqa: E402
import make_tables as MT  # noqa: E402
import rev35_stats as RV  # noqa: E402
import v2_sizes as SZ  # noqa: E402
import v2_ssl as SS  # noqa: E402
import v2_text as VT  # noqa: E402
import v2_checks as CK  # noqa: E402
import v2_readouts as RO  # noqa: E402
import xbx_data as XD  # noqa: E402

OUT = "paper/journal/v2/tables"
MAPS, RAND_MAPS = "configs/labelmaps/rung_label_maps.v1.csv", "configs/labelmaps/rand_label_map.v2.csv"
FLAV_MAPS, FLAV = "configs/labelmaps/flavour_pair_map.v2.csv", ("FLAV_F0", "FLAV_F1", "FLAV_F1R")
NESTED = ("L188", "L162", "R42_Q1", "R16_Q1")
RAND, MASS = "RAND", (("L162_MASS", "L162"), ("R16_Q1_MASS", "R16_Q1"))
PENDING = "pending"
SIGMA = 3.0     # the meaning of "significant" (STYLE section 4)

# A distinction of Table 1: (column heading, two lines; what a label set that merges it is said to merge; pairs of
# JetClass-II classes that differ in it). A label set keeps it when it keeps every pair apart and merges it when it
# merges every pair; anything else is "mixed", which stops the build for a nested label set.
DISTINCTIONS = (
    (("QCD", "flavor"), "the QCD classes into one", (("QCD_bb", "QCD_light"), ("QCD_cc", "QCD_b"), ("QCD_s", "QCD_light"))),
    (("$b$, $c$", "number"), "the number of $b$ and $c$ quarks",
     (("X_bb", "X_bq"), ("X_cc", "X_cq"), ("X_YY_bbqq", "X_YY_qqqb"), ("X_YY_bbb", "X_YY_qqb"))),
    (("$s$ vs", "$u$, $d$"), "$s$ with $q$", (("X_ss", "X_qq"), ("X_cs", "X_cq"), ("X_YY_ssqq", "X_YY_qqqq"))),
    (("$g$ vs", "$u$, $d$, $s$"), "gluons with $q$ and $s$",
     (("X_gg", "X_qq"), ("X_YY_qqgg", "X_YY_qqqq"), ("X_YY_bbg", "X_YY_bbq"))),
    (("$e$ vs", r"$\mu$"), r"$e$ with $\mu$, also when from $\tau$ decays", (("X_ee", "X_mm"), ("X_YY_bbee", "X_YY_bbmm"), ("X_tauhtaue", "X_tauhtaum"))),
    (("$b$, $c$ or", "neither"), "$b$, $c$ and light flavor",
     (("X_bb", "X_cc"), ("X_cc", "X_qq"), ("X_YY_bbqq", "X_YY_ccqq"), ("X_YY_bbe", "X_YY_qqe"))),
    (("prongs:", "number, type"), "prong number and type",
     (("X_qq", "X_YY_qqqq"), ("X_qq", "X_ee"), ("X_YY_qqq", "X_YY_qqqq"), ("X_tauhtauh", "X_tauhtaue"))),
)
DECAY = {"bb": r"b\bar b", "bc": "bc", "bq": "bq"}     # the two-prong decays Table 1 names beside X->bb
KEEPS, MERGES = r"\checkmark", "--"


N_PARAMS_188 = 2_304_682      # RW-C 2a, see VParamsMillion
TEST_BINOMIAL = {"Top": (404_000, 0.9400), "Qg": (200_000, 0.8433)}    # RW-C 2d: test jets, accuracy
# the test sample's SD (points) of the difference of two fine-tuned models' mean accuracies on the same jets, from their
# per-jet decisions: the largest of 188, 17 and self-supervised minus scratch and 188 minus 17 (29 Dec, three runs each)
TEST_PAIRED = {"Top": 0.0164, "Qg": 0.0312}
TEST_JC1 = 2_000_000                                                    # the first test jets of JetClass, fine-tuned cells


def class_maps(root: pathlib.Path) -> dict:
    """{label set: {JetClass-II class: its class in the label set}}, the four nested sets and the five random
    groupings; class names without their "label_" prefix."""
    out: dict = {}
    for f, cols in ((MAPS, NESTED), (RAND_MAPS, None), (FLAV_MAPS, FLAV)):
        rows = list(csv.DictReader((root / f).open()))
        for c in cols or [c for c in rows[0] if re.fullmatch(r"RAND2_p\d", c)]:
            out[c] = {r["class_name"].removeprefix("label_"): r[c] for r in rows}
    return out


def mark(m: dict, pairs) -> bool | None:
    """True: the map keeps every pair apart; False: it merges every pair; None: mixed."""
    kept = {m[a] != m[b] for a, b in pairs}
    return kept.pop() if len(kept) == 1 else None


def marks(maps: dict, arm: str) -> list:
    """A nested label set's mark for each distinction; the build stops on a mixed one."""
    out = [mark(maps[arm], pairs) for _, _, pairs in DISTINCTIONS]
    if None in out:
        raise SystemExit(f"FATAL: {arm} keeps some and merges other class pairs of "
                         f"{[d[1] for d, x in zip(DISTINCTIONS, out) if x is None]}; Table 1 has no mark for that")
    return out


def counts(m: dict) -> tuple:
    """(classes that hold resonant decays, classes that hold QCD jets) of a map."""
    qcd = {v for k, v in m.items() if k.startswith("QCD")}
    res = {v for k, v in m.items() if not k.startswith("QCD")}
    if qcd & res:
        raise SystemExit("FATAL: a class holds resonant and QCD jets")
    return len(res), len(qcd)


def bb_class(m: dict) -> str:
    """The class of a map that contains X->bb, in plain words (PI 2026-11-24, GO-6)."""
    with_bb = [k.removeprefix("X_") for k, v in m.items() if v == m["X_bb"]]
    if with_bb == ["bb"]:
        return r"$X\to b\bar b$ alone"
    if all(k in DECAY for k in with_bb):
        d = [DECAY[k] for k in with_bb]
        return "decays to $" + "$, $".join(d[:-1]) + "$ or $" + d[-1] + "$"
    if sorted(with_bb) == sorted(k.removeprefix("X_") for k in m if re.fullmatch(r"X_[bcsqg]{2}", k)):
        return "every decay to two quarks or gluons"
    raise SystemExit(f"FATAL: no name for the class of X->bb: {with_bb}")


def merged_words(maps: dict, arm: str) -> str:
    """Version B's phrase: the distinctions the label set merges and the next finer one keeps."""
    i = NESTED.index(arm)
    if i == 0:
        return "nothing (Sophon's classes)"
    now, before = marks(maps, arm), marks(maps, NESTED[i - 1])
    new = [d[1] for d, a, b in zip(DISTINCTIONS, now, before) if b and not a]
    if any(a and not b for a, b in zip(now, before)):
        raise SystemExit(f"FATAL: {arm} keeps a distinction {NESTED[i - 1]} merges; the label sets are not nested")
    return ("" if i == 1 else "also ") + "; ".join(new)


def name(maps: dict, arm: str) -> str:
    """A row's name (STYLE section 3), the class count read from the map."""
    for mass, base in MASS:
        if arm == mass:
            return f"{len(set(maps[base].values()))} classes + mass target"
    if arm == RAND:
        n = {len(set(maps[c].values())) for c in maps if c.startswith("RAND2_p")}
        if len(n) != 1:
            raise SystemExit("FATAL: the random groupings differ in their number of classes")
        return f"{n.pop()} classes (random)"     # user 2026-12-15 (RW-T 4): one name in text, tables, legends
    return f"{len(set(maps[arm].values()))} classes"


# user 29 Dec: what each label set tells apart, read from the label maps, one row per flavor-boundary grouping
TABLE1_CAPTION = (r"\textbf{The pretraining label sets and what they tell apart.} Each row is one way to pretrain the same "
                  r"network on JetClass-II. The second column gives the number of labels for resonance decays plus that for QCD jets. A check "
                  r"mark means that the labels separate all jet types that differ only in the property above the column, ``some'' that "
                  r"they separate part of them, and a dash that they separate none. The random groupings sort the decays into classes at "
                  r"random. In their row, ``some'' holds for each grouping, and a count gives how many separate the "
                  r"two decays. For decays to four quarks, each decay with $b$ and without $c$ quarks is compared with the same "
                  r"decay with $c$ quarks instead. The flavor-boundary groupings differ in how they treat these decays. "
                  r"The split at random never separates decays that differ only in $b$ and $c$. Both splits also move the same "
                  r"\VFlavOneBackN{} other classes to keep the labels similar in size. "
                  r"The mass target adds the jet mass as a second quantity to predict.%s The last column counts the trained networks.")
TABLE1_SSL = (r" The self-supervised model predicts hidden particles of a jet from the others.")
FLAV_ROWS = (("FLAV_F0", "four-quark decays in one label"), ("FLAV_F1R", "four-quark decays split at random"),
             ("FLAV_F1", "four-quark decays split by $b$ quarks"))
FT_BLOCK = "Whole network trained"      # Table 2's lower block: fine-tuned, and from scratch
FOUR_QUARKS = re.compile(r"X_YY_[bcsq]{4}")
TABLE1_TOTAL = 27      # configs/arms/v2_paper_runs.txt; the flavor-boundary third runs come on top (table1's extra)


def short(maps: dict, arm: str) -> str:
    """A row's name in Tables 2 and 3 (PI 2026-11-24, GO-6: shorter row labels so that six columns fit); Table 1
    gives the full names."""
    return name(maps, arm).replace(" + mass target", " + mass")


def _swap(k: str) -> str:
    """The quarks of a decay with b and c exchanged, in alphabetical order."""
    return "".join(sorted(k.translate(str.maketrans("bc", "cb"))))


def told_apart(m: dict) -> list:
    """Table 1's marks of a label map, the share of the class pairs it keeps apart: every pair of classes equal but for
    e and mu; X->bb and X->cc; the four-quark decays with b and no c quark against the same with c for b; the QCD classes."""
    lep = [(a, b) for a in m for b in m if a.startswith("X_") and a != b and "e" in tokens(a) and tokens(b) == mu_for_e(tokens(a))]
    four = {"".join(sorted(k.removeprefix("X_YY_"))): k for k in m if FOUR_QUARKS.fullmatch(k)}
    heavy = [(k, four[_swap(q)]) for q, k in four.items() if "b" in q and "c" not in q]
    qcd = [k for k in m if k.startswith("QCD")]
    out = []
    for pairs in (lep, [("X_bb", "X_cc")], heavy, [(a, b) for a in qcd for b in qcd if a < b]):
        if not pairs:
            raise SystemExit("FATAL: Table 1: a property without class pairs")
        out.append(sum(m[a] != m[b] for a, b in pairs) / len(pairs))
    return out


def tokens(k: str) -> list:
    """The decay products of a resonance class, sorted: X_YY_bbee -> [b, b, e, e], X_tauhtaue -> [taue, tauh]."""
    return sorted(TOKEN.findall(k.removeprefix("X_YY_").removeprefix("X_")))


def mu_for_e(t: list) -> list:
    """The same products with a muon for every electron, also from tau decays."""
    return sorted({"e": "m", "taue": "taum"}.get(x, x) for x in t)


def table_models(maps: dict, runs: dict, extra: int = 0, ssl: int = 0) -> str:
    """Table 1 of the paper: every pretrained model by what it predicts, its number of labels, what the labels tell apart
    (told_apart) and its runs. extra: the flavor-boundary third runs in runs (flav_third), ssl: the self-supervised runs
    (v2_ssl.shown), each counted on top of TABLE1_TOTAL; the two models with matching are counted with their planned runs."""
    rand = sorted(c for c in maps if c.startswith("RAND2_p"))
    if {len(runs[c]) for c in rand} != {1}:
        raise SystemExit("FATAL: a random grouping without exactly one run")
    total = sum(len(runs[a]) for a in (*NESTED, *rand, *FLAV, *(m for m, _ in MASS)))
    if total != TABLE1_TOTAL + extra:
        raise SystemExit(f"FATAL: table 1 counts {total} pretraining runs, the text {TABLE1_TOTAL} + {extra}")

    def row(name, arms, n):
        k = {sum(counts(maps[a])) for a in arms}
        if len(k) != 1:
            raise SystemExit(f"FATAL: Table 1: {name}: {k} labels")
        shares = [set(s) for s in zip(*(told_apart(maps[a]) for a in arms))]      # a count: whole properties, in some groupings
        kept = [sum(told_apart(maps[a])[c] for a in arms) for c in range(len(shares))]
        if any(len(s) > 1 and s != {0.0, 1.0} and not s.isdisjoint({0.0, 1.0}) for s in shares):
            raise SystemExit(f"FATAL: Table 1: ``some'' does not hold in every grouping of {name}: {shares}")
        marks = [KEEPS if s == {1.0} else MERGES if s == {0.0} else f"{c:.0f} of {len(arms)}" if s == {0.0, 1.0} else "some"
                 for s, c in zip(shares, kept)]
        return " & ".join([rf"\quad {name}", str(k.pop()), *marks, str(n)]) + r" \\"

    def block(title):
        return rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\"
    gen = [row(GEN.NAMES[a], [a.removesuffix("_GEN")], len(ms)) for a, ms in GEN.RUNS.items()]
    n_gen = sum(len(ms) for ms in GEN.RUNS.values())
    b = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccr@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{The labels tell apart} & \\ \cmidrule(lr){3-6}",
         r" & & & & $b$ from $c$ & & \\",
         r" & & & $X\to b\bar b$ & in decays to & flavors of & \\",
         r"The network predicts & Labels & $e$ from $\mu$ & from $X\to c\bar c$ & four quarks & QCD jets & Runs \\",
         r"\midrule", block("the label of the jet"), *(row(name(maps, a), [a], len(runs[a])) for a in NESTED),
         row(name(maps, RAND), rand, rf"{len(rand)}\,$\times$\,1"), *(row(word, [a], len(runs[a])) for a, word in FLAV_ROWS),
         r"\midrule", block("the label and the match between jets and generated particles"), *gen,
         *([r"\midrule", block("the hidden particles of the jet"), rf"\quad {SS.SSL_LABEL} & none & \multicolumn{{4}}{{c}}{{{MERGES}}} & {ssl} \\"] if ssl else []),
         r"\midrule", block("the label and the mass of the jet"), *(row(name(maps, m), [base], len(runs[m])) for m, base in MASS),
         r"\midrule", rf"All models &  &  &  &  &  & {total + ssl + n_gen} \\", r"\bottomrule", r"\end{tabular*}"]
    return _float(MODELS_CAPTION, "tab:models", b)


MODELS_CAPTION = (r"\textbf{All pretrained models.} Each row is one objective. A check mark means that the labels tell the named jets apart, "
                  r"a dash that they give them one label, and ``some'' that they separate a part of these classes. \CapNested{} "
                  r"The random groupings sort the decays into \Kcoarse{} labels at random, and the table counts in how many of the "
                  r"\VRandWord{} groupings a distinction survives. Three more sets of \Kcoarse{} labels treat the decays to four quarks differently "
                  r"and give $X\to b\bar b$ and $X\to c\bar c$ one label. QCD jets come from single quarks or gluons. The last column counts the runs, "
                  r"which are networks pretrained with different random seeds. The random groupings have one run each.")
AWAITED_CELL = rf"\textit{{\textcolor{{gray}}{{{GEN.AWAITED}}}}}"
BENCH = (("top", "top"), ("quark/gluon", "qg"))


def table_benchmarks(got: dict, maps: dict) -> str:
    """Table 2 of the paper: the six models fine-tuned on top tagging and quark-gluon discrimination."""
    R, per = got["R"], got["summary"][3]
    runs = R._pooled(got["summary"][4])
    data = REPO / "experiments/FIGS/data/v2"
    ssl = SS.shown(REPO, data)
    own, scratch, sizes = SS.ssl_ft(R, data) if ssl else {}, "trained from scratch", {k: n for k, n, *_ in R.SUMMARY_PANELS}

    def value(key, met):
        def get(a):
            if a in GEN.RUNS:
                return [c[met] for c in GEN.fine_tuned(data, a, key) or []]
            if a == scratch:
                return R.summary_scratch(per, key, sizes[key], met)
            return [R._ft(own if a == SS.SSL else per, key, m, sizes[key], met) for m in (ssl if a == SS.SSL else runs[a])]
        return get
    cols = [(f"{word} {what}", value(key, met)) for word, key in BENCH for what, met in (("accuracy", "accuracy"), ("Rej30%", "r30"))]
    rows = [(name(maps, "L188"), "L188", 3), (GEN.NAMES["L188_GEN"], "L188_GEN", 3), (name(maps, "R16_Q1"), "R16_Q1", 3),
            (GEN.NAMES["R16_Q1_GEN"], "R16_Q1_GEN", 3), *([(SS.SSL_LABEL, SS.SSL, len(ssl))] if ssl else []), (scratch, scratch, len(R.FT_SCRATCH_MODELS))]
    body, missing = value_table(cols, rows, AWAITED_CELL)
    if late := [x for x in missing if x[0] not in GEN.NAMES.values()]:
        raise SystemExit(f"FATAL: table 2 lacks {late}")
    head = [r" & \multicolumn{2}{c}{Top quark against QCD} & \multicolumn{2}{c}{Quark against gluon} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
            r"Pretraining & Accuracy (\%) & Rejection & Accuracy (\%) & Rejection \\", r"\midrule"]
    return _float(BENCH_CAPTION, "tab:benchmarks", [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", *head, *body, r"\bottomrule", r"\end{tabular}"])


def mass_files(data: pathlib.Path) -> list:
    """The jet-mass fits from the mean particle token that are pulled (figure 4)."""
    return sorted((data / "mass_meantoken").glob("*.json"))


BENCH_CAPTION = (r"\textbf{Two public benchmarks after fine-tuning.} Every network is trained further, or from scratch in the last row, on the full training "
                 r"sample of the benchmark and tested on its test sample. The signal is a jet from a top quark in the first and a jet from a quark in the second. "
                 r"The accuracy counts the jets assigned to the correct one of the two types. The rejection is the inverse of the share "
                 r"of background jets kept when 30\% of the signal jets are kept. Higher is better in all columns. \CapSixRows{} "
                 r"Entries are the mean $\pm$ one standard deviation over \VRunsWord{} runs.\CapAwaited")


def _float(caption: str, label: str, tabular: list, numbered: bool = True) -> str:
    """A portrait table float on one page: the caption above, the tabular at 9 pt, shrunk only if wider than the text."""
    cap = rf"\caption{{{caption}}}\label{{{label}}}" if numbered else rf"\caption*{{{caption}}}\label{{{label}}}"
    return "\n".join([r"\begin{table}[t]", r"\centering", cap, r"\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{3pt}",
                      r"\begin{adjustbox}{max width=\linewidth}", *tabular, r"\end{adjustbox}", r"\end{table}", ""])


# User 14 Dec ~18:15 (2): Table B1 lists, per row, the rates tried and the rate chosen. A grid: one line per task, size and
# model, one column per rate of the factor-of-3 grid; the chosen rate is the builder's recorded one and must be the rate
# the search selects (experiments/FT/rate_search.py on the scan the data pull writes, budget/rate_search.json).
RATES_CAPTION = (r"Fine-tuning learning rates tried ($\circ$) and chosen ($\bullet$) for each task and training size, "
                 r"for the pretrained weights of the pretrained models and for the network trained from scratch; "
                 r"$\times$: the training loss became non-finite. A pretrained rate is scored by the best validation "
                 r"accuracy averaged over seed~1 of the \Kfull- and \Kcoarse-class models, a from-scratch rate by "
                 r"seed~1 of that network; the chosen rate serves every model of its row. The new output layer of the "
                 r"pretrained models trains at \FtHeadCap. The full top-tagging and quark--gluon training sets use the "
                 r"published recipe and have no search.")
RATE_TASKS = (("jc2b", "JetClass-II"), ("jc1", "JetClass"), ("top", "top tagging"), ("qg", "quark--gluon"))
RATE_GRID = ("1e-5", "3e-5", "1e-4", "3e-4", "1e-3", "3e-3", "1e-2", "3e-2", "1e-1")
RATE_SCAN = REPO / "experiments/FIGS/data/v2/budget/rate_search.json"


def _rate_tex(lr: str) -> str:
    """A rate in LaTeX: '3e-4' as 3 times ten to the -4, '1e-3' as ten to the -3."""
    m, e = lr.lower().split("e")
    return rf"$10^{{{int(e)}}}$" if float(m) == 1 else rf"${m}\times10^{{{int(e)}}}$"


def _rate_search():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rate_search", REPO / "experiments/FT/rate_search.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rates_tried(bfb, scan: dict) -> dict:
    """{(task, n, kind): evaluated row} of every row Table B1 prints: the new rows' search (sizes_search_plan) at their
    sizes, the one rule's (fixed_search_plan) at the others."""
    RS = _rate_search()
    new = {(r["task"], r["n"], r["kind"]): r for r in RS.evaluate(scan, bfb, sizes=True)}
    old = {(r["task"], r["n"], r["kind"]): r for r in RS.evaluate(scan, bfb)}
    out = {}
    for t, _ in RATE_TASKS:
        for n in SZ.rate_sizes(bfb, [t]):
            for kind in ("pre", "scratch"):
                k = (t, n, kind)
                row = new.get(k) if t in bfb.SIZES_NEW and n in bfb.SIZES_NEW[t] else old.get(k)
                if row is not None:
                    out[k] = row
    return out


def table_rates(scan: dict | None = None) -> str:
    """Table B1 (tab:rates): per task, size and model the rates tried and the one chosen, read from the job builder
    (SZ.rate_cell) and checked against the search (the selected rate, settled, no issue). A draft prints SZ.DRAFT_CELL
    on a row not settled or not in the scan; a final build stops (FATAL)."""
    bfb = SZ.builder()
    if scan is None:
        scan = json.loads(RATE_SCAN.read_text()) if RATE_SCAN.exists() else {"cells": {}}
    rows = rates_tried(bfb, scan)
    head = r"Task & Training jets & Model & " + " & ".join(_rate_tex(r) for r in RATE_GRID) + r" \\"
    body, bad = [], []
    for t, title in RATE_TASKS:
        body.append(r"\midrule")
        first = True
        for n in SZ.rate_sizes(bfb, [t]):
            for kind, word in (("pre", "pretrained"), ("scratch", "from scratch")):
                chosen, row = SZ.rate_cell(bfb, t, n, kind), rows.get((t, n, kind))
                ok = (row is not None and chosen != SZ.DRAFT_CELL and row["status"].startswith("settled")
                      and not row["issues"] and row["best"] == chosen)
                if not ok:
                    bad.append(f"{t} {n} {kind}: recorded {chosen}, search "
                               + ("missing" if row is None else f"{row['status']} best {row['best']} {row['issues'][:1]}"))
                vals = row["values"] if row else {}
                off = [lr for lr in vals if lr not in RATE_GRID]
                if off:
                    raise SystemExit(f"FATAL: tab:rates: {t} {n} {kind} tried {off}, off the grid {RATE_GRID}")
                mark = lambda lr: ("" if lr not in vals else r"$\times$" if vals[lr] == "diverged"  # noqa: E731
                                   else r"$\bullet$" if lr == chosen and ok else r"$\circ$")
                cells = [mark(lr) for lr in RATE_GRID] if ok or row else [SZ.DRAFT_CELL] * len(RATE_GRID)
                lead = (title if first else "") + " & " + (SZ.power(n) if kind == "pre" else "")
                body.append(f"{lead} & {word} & " + " & ".join(cells) + r" \\")
                first = False
    if bad and not SZ.preview():
        raise SystemExit(f"FATAL: tab:rates: {len(bad)} rows not settled at their recorded rate; {SZ.PREVIEW_ENV}=1 "
                         "builds a draft: " + "; ".join(bad[:6]))
    if bad:
        print(f"DRAFT TABLE: tab:rates ({len(bad)} rows not settled; {SZ.PREVIEW_ENV}=1)")
    return _float(RATES_CAPTION, "tab:rates", [r"\begin{tabular}{@{}lll" + "c" * len(RATE_GRID) + "@{}}", r"\toprule",
                                              head, *body, r"\bottomrule", r"\end{tabular}"])


def table_rates_compact(ssl: bool = False, test: bool = False) -> str:
    """Table B1 of the rewrite (user 2026-12-15, RW-T 4): per task and training size the learning rate chosen for the
    pretrained models and for the network trained from scratch, and the optimizer steps, from the job builder (the
    same records table_rates checks against the search; the full grid of rates tried is in the data release). ssl: a column
    for the self-supervised model's own rates (SSL_ROW_RATE); a row without one stops the build; a TEST NUMBERS build (test)
    and a row still training (SSL_NOT_READ) print a dash."""
    bfb = SZ.builder()
    body = []
    for t, title in [(t, x) for t, x in RATE_TASKS if t in ("jc2b", "jc1")]:      # RW-C 2c: JetClass-II, JetClass
        body.append(r"\midrule")
        for k, n in enumerate(SZ.rate_sizes(bfb, [t])):
            pre, scr = SZ.rate_cell(bfb, t, n, "pre"), SZ.rate_cell(bfb, t, n, "scratch")
            if SZ.DRAFT_CELL in (pre, scr) and not SZ.preview():
                raise SystemExit(f"FATAL: tab:ratescompact: {t} {n} has no recorded rate")
            own = ""
            if ssl:
                rate = bfb.ssl_row_rate(t, n)
                if rate is None and not test and (t, n) not in bfb.SSL_NOT_READ:
                    raise SystemExit(f"FATAL: tab:rates: {t} {n} has no recorded rate for the self-supervised model")
                own = f"{_rate_tex(rate) if rate else MERGES} & "
            steps = bfb.sizes_steps(n) if t in ("jc2b", "jc1") else bfb.FIXED_STEPS[n]
            body.append(f"{title if k == 0 else ''} & {SZ.power(n)} & {_rate_tex(pre)} & {own}{_rate_tex(scr)} & "
                        f"{MT.fmt_int(steps)} \\\\")
    return _float(RATES_COMPACT_CAPTION, "tab:rates",
                  [r"\begin{tabular}{@{}ll" + "c" * (2 + ssl) + "r@{}}", r"\toprule",
                   rf" & Labeled & \multicolumn{{{2 + ssl}}}{{c}}{{Learning rate}} & Optimizer \\",
                   rf"\cmidrule(lr){{3-{4 + ssl}}}",
                   r"Dataset & jets & pretrained with labels & " + (rf"{SS.SSL_LABEL} & " if ssl else "") + r"from scratch & steps \\",
                   *body, r"\bottomrule",
                   r"\end{tabular}"])


RATES_COMPACT_CAPTION = (r"\textbf{Settings of the fine-tuning.} Each row gives the learning rates and the number of optimizer steps for "
                         r"one number of labeled jets. All models pretrained with labels share one rate for their pretrained layers. "
                         r"The new classification head of every pretrained network trains at \FtHeadCap. For networks trained from "
                         r"scratch the rate is the initial one. The largest JetClass-II sample holds \VProbeNTrain{} jets.")


PM = re.compile(r"^(?P<m>[\d{},.]+)\\,\$\\pm\$\\,(?P<s>[\d{},.]+)$")


def paren(pm: str) -> str:
    """make_tables.fmt_pm's "mean +- sd" in the concise form (STYLE section 2): 0.4348 +- 0.0004 -> 0.4348(4),
    72.8 +- 2.4 -> 72.8(2.4), 1,800 +- 60 -> 1,800(60). Anything else (a lone value, a bound) is returned as it is."""
    m = PM.match(pm)
    if not m:
        return pm
    s = m["s"].replace("{,}", "")
    if "." in s and float(s) < 1:
        s = str(int(s.replace(".", "")))
    return f"{m['m']}({s})"


def _place(mean: float, sd: float) -> int | None:
    """The decimals make_tables.fmt_pm prints a row at (PDG rounding of its SD); None for a lone or bounded value."""
    m = PM.match(MT.fmt_pm(mean, sd))
    return None if not m else len(m["m"].split(".")[1]) if "." in m["m"] else 0


def value_table(columns, rows, empty: str) -> tuple:
    """(the tabular's body rows, the cells with no value) of a model-per-row table. columns: (name, f(arm) -> its run
    values); rows: (name, arm, runs expected) or None for a rule. PI 2026-11-24 (GO-6): mean +- SD, one number of
    decimals per column (the most common PDG place of its rows, the larger on a tie), the SD to the same decimals; no
    bold. A cell is printed only when every one of its runs has a value. PI 2026-11-25 (LEDGER 32.3): a column whose
    name contains "accuracy" is printed in percent, the values scaled before the decimals are chosen."""
    stats, missing = {}, []
    for r in rows:
        if r is None:
            continue
        for c, (cname, get) in enumerate(columns):
            v = [float(x) * (100.0 if "accuracy" in cname.lower() else 1.0) for x in get(r[1]) if x is not None]
            if len(v) < r[2] or not v:
                missing.append((r[0], cname))
                continue
            stats[r[1], c] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None)
    places = {}
    for c in range(len(columns)):
        got = [_place(m, s) for (a, k), (m, s) in stats.items() if k == c and s]
        got = [p for p in got if p is not None]
        places[c] = max(set(got), key=lambda p: (got.count(p), p)) if got else 4
    cells = {k: pm_column(m, s, places[k[1]]) for k, (m, s) in stats.items()}
    body = [r"\midrule" if r is None else
            r[0] + " & " + " & ".join(cells.get((r[1], c)) or empty for c in range(len(columns))) + r" \\" for r in rows]
    return body, missing


def capture(root: pathlib.Path) -> dict:
    """One run of the paper's build, keeping the loaded mlst_results ("R"), the arguments of its first table_summary
    call ("summary": fits, fill, chosen, per, runs, ...) and table_tests' rows_out ("tested")."""
    got: dict = {}
    load = MT.data_release_module

    def release_module():
        rel = load()
        install = rel.install_mlst

        def install_mlst(mlst, g):
            # PI 2026-11-25 (LEDGER 32.3): one number of decimals per column in every table; every token at its
            # column's place (uniform_columns), not at its own SD's place. Only this run of the build, for v2.
            mlst._printed_place = lambda kind, v, place: place
            install(mlst, g)
            got["R"] = mlst
            summary, tests = mlst.table_summary, mlst.table_tests

            def table_summary(*a, **k):
                got.setdefault("summary", a)
                got.setdefault("summary_kw", k)
                return summary(*a, **k)

            def table_tests(*a, **k):
                got["tested"] = k["rows_out"]
                return tests(*a, **k)
            mlst.table_summary, mlst.table_tests = table_summary, table_tests
        rel.install_mlst = install_mlst
        return rel
    MT.data_release_module = release_module
    try:
        got["built"] = MT.build(root)[0]
    finally:
        MT.data_release_module = load
    if {"R", "summary", "tested"} - set(got):
        raise SystemExit(f"FATAL: the build did not reach {sorted({'R', 'summary', 'tested'} - set(got))}")
    return got


# PI 2026-11-24 (GO-6) and 2026-11-25 (section 28, 1.3): the same six columns in Tables 2 and 3
HEAD = [r" & JetClass-II & JetClass & \multicolumn{2}{c}{Top tagging} & \multicolumn{2}{c}{Quark/gluon} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r" & Accuracy (\%) & Accuracy (\%) & Accuracy (\%) & Rej$_{30\%}$ & Accuracy (\%) & Rej$_{30\%}$ \\", r"\midrule"]
LP_HEAD = FT_HEAD = HEAD


def tables23(got: dict, maps: dict) -> tuple:
    """(Table 2, Table 3, the fine-tuned cells that are pending as [(row, column)], Table 2's columns, Table 3's)."""
    R = got["R"]
    fits, fill, chosen, per, runs = got["summary"][:5]
    runs = R._pooled(runs)
    pre = [(short(maps, a), a, len(runs[a])) for a in NESTED + (RAND,)]      # ledger 38 B2.4: no mass rows
    # the self-supervised model (v2_ssl.shown): fine-tuned only, its class token is not trained (its other read-outs:
    # tables C2 and C3)
    data = REPO / "experiments/FIGS/data/v2"
    ssl = SS.shown(REPO, data)
    ssl_per = SS.ssl_ft(R, data) if ssl else {}

    def probe(ds, met):
        g = R.summary_probe(fits, fill, chosen, ds, met)
        # the released checkpoint on top and quark/gluon: only with the substitution probes ours use (mlst_results)
        return lambda a: [] if g is None or (a == R.SOPHON and ds in R.SUMMARY_NO_SOPHON and R.SOPHON_MODEL not in fill) \
            else [g(m) for m in runs[a]]

    lp_cols = [("JetClass-II accuracy", probe("jc2_188", "accuracy")), ("JetClass accuracy", probe("jc1", "accuracy")),
               ("top accuracy", probe("top", "accuracy")), ("top Rej30%", probe("top", "r30")),
               ("quark/gluon accuracy", probe("qg", "accuracy")), ("quark/gluon Rej30%", probe("qg", "r30"))]
    lp_rows = pre + [None, ("untrained network", R.INIT_BN, len(runs[R.INIT_BN])), ("Sophon (released)", R.SOPHON, 1)]
    body, miss = value_table(lp_cols, lp_rows, "--")
    if miss:
        raise SystemExit(f"FATAL: Table 2 has cells without a linear probe: {miss}")
    lp_body = body
    scratch = "trained from scratch"

    def ft(key, met):
        n = {k: n for k, n, *_ in R.SUMMARY_PANELS}[key]
        g = R.summary_ft(per, key, n, met)
        return lambda a: R.summary_scratch(per, key, n, met) if a == scratch else \
            [R._ft(ssl_per, key, m, n, met) for m in ssl] if a == SS.SSL and key in ssl_per else \
            [] if g is None else [g(m) for m in runs[a]]

    ft_cols = [("JetClass-II accuracy", ft("jc2", "accuracy")), ("JetClass accuracy", ft("jc1", "accuracy")),
               ("top accuracy", ft("top", "accuracy")), ("top Rej30%", ft("top", "r30")),
               ("quark/gluon accuracy", ft("qg", "accuracy")), ("quark/gluon Rej30%", ft("qg", "r30"))]
    ft_rows = pre + [None, *([(SS.SSL_LABEL, SS.SSL, len(ssl))] if ssl_per else []), (scratch, scratch, len(R.FT_SCRATCH_MODELS))]
    body, pending = value_table(ft_cols, ft_rows, PENDING)
    # user 2026-12-15 (RW-T 4): Tables 2 and 3 are one table, a frozen block and a fine-tuned block, same columns
    def block(title):
        return rf"\multicolumn{{{1 + len(lp_cols)}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"
    note = (r" The self-supervised model uses no labels. Its class token is not trained, so table~\ref{tab:mlpgap} tests its frozen network "
            r"on the particle tokens.") if ssl_per else ""
    light = lambda rows: [r"\addlinespace" if x == r"\midrule" else x for x in rows]      # noqa: E731 - the references of a block
    t2 = _float(r"\textbf{Performance on the four datasets.} The upper rows of each block give the labels used in pretraining on "
                r"JetClass-II. \CapNested{} \CapRandom{}" + note + r" The untrained network keeps its random weights, and Sophon is one "
                r"published network pretrained on the \Kfull{} classes. The "
                r"whole network is trained from its pretrained weights (fine-tuning) or from scratch. The columns give the accuracy on the \Kfull{} classes of "
                r"JetClass-II and the ten classes of JetClass, and the separation of top-quark jets (signal) from QCD jets and of quark jets "
                r"(signal) from gluon jets. Rej$_{30\%}$ is the background rejection, the inverse of the share of background jets kept, at "
                r"30\% signal efficiency. Higher is better in every column. All rows use \VProbeNTrain{} labeled jets of "
                r"JetClass-II, \FtSizeESix{} of JetClass and the full training sets of the two binary tasks. Inputs that the binary tasks lack are replaced by random "
                r"or average values for the linear probe and by zeros for fine-tuning. Entries give the "
                r"mean $\pm$ one standard deviation over \VRunsWord{} runs or the \VRandWord{} random groupings.", "tab:probes",
                [r"\begin{tabular}{@{}l" + "c" * len(lp_cols) + "@{}}", r"\toprule", *LP_HEAD, block("Linear probe on the class token, frozen network"),
                 *light(lp_body), r"\midrule", block(FT_BLOCK), *light(body), r"\bottomrule", r"\end{tabular}"])
    t2 = t2.replace(r"\label{tab:probes}", r"\label{tab:probes}\label{tab:finetuned}")
    t3 = ""
    return t2, t3, pending, lp_cols, ft_cols


# ------------------------------------------------------------------ the tested rows the text rests on
# PI 2026-11-25 (LEDGER sections 28-31): the abstract and introduction of paper/journal/v2/pi_prose_1125.tex, and the
# Methods, Results and Discussion written to them. Each clause names the tested differences it rests on: (clause,
# heading of the build's table of tests, first network, second network, what must hold: "below" / "above" (first minus
# second beyond 3 sigma) or "null" (within 3 sigma); "report": printed, never a stop; "measure": the same, a pass not
# counted among the label sets' AUC passes). A missing or failing row stops
# the build; it is reported to the PI, never worded around.
BINARY = (("top tagging", "top"), ("quark/gluon tagging (Pythia)", "qg"), ("quark/gluon tagging (Herwig)", "qg_herwig"))
METRICS = (("accuracy", "accuracy"), ("AUC", "auc"), ("$R_{50}$", "r50"), ("$R_{30}$", "r30"))
AUC_PASS = ("quark/gluon tagging (Pythia)", "AUC", "ft", "R16_Q1", "L162")     # the one pass (LEDGER 30.1)


class Rows:
    """The headings of the build's table of tests, and its rows."""

    def __init__(self, R, tested: dict):
        self.R, self.tested = R, tested
        lp, ft = R.HEADING["lp"], R.HEADING["ft"]
        self.acc, self.auc = f"JetClass-II, accuracy, {lp}", f"JetClass-II, AUC, {lp}"
        self.auc_qcd = f"JetClass-II, AUC over the QCD classes, {lp}"
        self.auc_res = f"JetClass-II, AUC over the resonant classes, {lp}"
        self.jc1_lp = f"JetClass, accuracy, {lp}"
        self.jc1, self.jc2 = f"JetClass, accuracy, {ft}", f"JetClass-II, accuracy, {ft}"
        six = R._power("1e+06") + " training jets, mass regression and from scratch"
        self.jc1_six, self.jc2_six = f"{self.jc1}, {six}", f"{self.jc2}, {six}"
        self.mass = "jet mass, resolution, multilayer-perceptron probe on the frozen features"
        self.mlp = "JetClass-II, AUC, multilayer-perceptron probe on the frozen features"
        self.xbx = {sig: rf"{h}, signal efficiency (\%), " + R.XBX_HEAD for sig, h in R.SUMMARY_XBX}

    def pair(self, k):
        return f"{self.R._PAIR[k]}, AUC, {self.R.HEADING['lp']}"

    def full(self, task, metric, mode):
        return rf"{task}, {metric}, {self.R.HEADING[mode]}, full training set, label sets and random grouping"

    def sizes(self):
        """The headings of fine-tuned JetClass-II below the largest training set."""
        return sorted(h for h, a, b in self.tested if h.startswith(self.jc2 + ", ") and "training jets" in h
                      and "mass regression" not in h and (a, b) == ("R16_Q1", "L188"))

    def get(self, head, a, b):
        v = self.tested.get((head, a, b))
        if not isinstance(v, tuple):
            raise SystemExit(f"FATAL: no tested difference {a} - {b} under '{head}' ({v})")
        return v

    def z(self, head, a, b):
        v = self.get(head, a, b)
        return v[0] / v[4]


def claims(R, tested: dict) -> tuple:
    r = Rows(R, tested)
    pairs = list(__import__("itertools").combinations(NESTED, 2))
    out = []
    add = lambda clause, *rows: out.extend((clause, *x) for x in rows)       # noqa: E731
    add("frozen: the 188 classes are identified less accurately with coarser labels",
        (r.acc, "R16_Q1", "L188", "below"), (r.acc, "R42_Q1", "L188", "below"), (r.acc, "L162", "L188", "null"),
        (r.auc, "L162", "L188", "below"), (r.auc_qcd, "L162", "L188", "below"), (r.auc_res, "L162", "L188", "null"))
    add("random groupings still reach 42%: the loss depends on which classes are merged",
        (r.acc, RAND, "R16_Q1", "above"), (r.auc, RAND, "R16_Q1", "above"), (r.acc, RAND, "L188", "below"),
        (r.acc, RAND, "R42_Q1", "above"))
    add("pairs of classes that a label set merges are separated less well",
        (r.pair("bb_vs_cc"), "R16_Q1", "L188", "below"), (r.pair("bbqq_vs_ccqq"), "R16_Q1", "L188", "below"),
        (r.pair("bc_vs_bq_cs"), "R42_Q1", "L188", "below"))
    add("at 43 classes some pairs the labels keep apart lose separation as well",
        (r.pair("bb_vs_cc"), "R42_Q1", "L188", "below"), (r.pair("bbqq_vs_ccqq"), "R42_Q1", "L188", "below"))
    # the first resonance study's results; the present one's are only measured (xbx_compare.py prints every comparison)
    first = "measure" if XD.new(REPO / "experiments/FIGS/data/v2") else None
    add("with the 17-class model the resonance benchmark loses signal efficiency for X->bs, not significantly for X->bb",
        (r.xbx["xbb"], "R16_Q1", "L188", first or "null"), (r.xbx["xbs"], "R16_Q1", "L188", first or "below"))
    add("transfer learning on the frozen features against the same classifier trained from scratch, X->bs",
        (r.xbx["xbs"], "L188", "SCRATCH", first or "above"))
    add("fine-tuning narrows the gap without closing it; the 43-class model is also behind, the 162-class model not",
        (r.jc2, "R16_Q1", "L188", "below"), (r.jc1, "R16_Q1", "L188", "below"), (r.jc2, "R42_Q1", "L188", "below"),
        (r.jc1, "R42_Q1", "L188", "below"), (r.jc2, "L162", "L188", "null"), (r.jc1, "L162", "L188", "null"),
        *[(h, "R16_Q1", "L188", "below") for h in r.sizes()])
    add("gains from pretraining over training from scratch on JetClass-II and JetClass",
        (r.jc2_six, "L188", "SCRATCH", "above"), (r.jc1_six, "L188", "SCRATCH", "above"))
    # LEDGER 30.1: no difference among the four label sets in accuracy or background rejection at the full sets,
    # frozen or fine-tuned; in AUC exactly one passes, which Results and Discussion state
    for task, _ in BINARY:
        for mode in ("lp", "ft"):
            for metric, _ in METRICS:
                for b, a in pairs:
                    one = (task, metric, mode, a, b) == AUC_PASS
                    want = "below" if one else "report" if metric == "AUC" else "null"
                    add("the one AUC difference among the label sets" if one else
                        "binary benchmarks: no significant difference in accuracy or background rejection",
                        (r.full(task, metric, mode), a, b, want))
    add("mass regression sharpens the mass resolution of the frozen representation",
        (r.mass, "L162_MASS", "L162", "below"), (r.mass, "R16_Q1_MASS", "R16_Q1", "below"),
        (r.mass, "R16_Q1", "L188", "below"),
        ("jet mass, resolution, mass output of the pretraining head", "L162_MASS_HEAD", "SDMASS", "below"))
    add("mass regression: no significant cost in the accuracy of the frozen representation",
        *[(h, m, b, "null") for h in (r.acc, r.auc, r.mlp) for m, b in MASS])
    add("after fine-tuning: about equal cost at both label sets, significant only at 17 classes",
        (r.jc2_six, "R16_Q1_MASS", "R16_Q1", "below"), (r.jc1_six, "R16_Q1_MASS", "R16_Q1", "below"),
        (r.jc2_six, "L162_MASS", "L162", "null"), (r.jc1_six, "L162_MASS", "L162", "null"))
    # user 2026-12-12 (B2): every Table 4 difference with a stored test, measured until the 4.7 text states it
    add("Table 4: the mass regression against the same label set, measured",
        *[(h, m, b, "measure") for m, b in MASS for h in (
            f"JetClass, accuracy, {R.HEADING['lp']}, label sets", *r.xbx.values(),
            rf"$X\to b\bar b$ vs $X\to c\bar c$, Rej$_{{90\%}}$, {R.HEADING['lp']}, mass regression",   # 2026-12-13, 1c
            *(rf"{t}, $R_{{30}}$, {R.HEADING[k]}, full training set, mass regression"
              for t in ("top tagging", "quark/gluon tagging (Pythia)") for k in ("lp", "ft")))])
    add("random groupings offer no advantage over the 17-class set on frozen JetClass and are below 188 classes",
        (r.jc1_lp, RAND, "R16_Q1", "null"), (r.jc1_lp, RAND, "L188", "below"))
    lpset = lambda m: f"JetClass, {m}, {R.HEADING['lp']}, label sets"                 # noqa: E731
    add("frozen JetClass: 17 - 188 not significant in accuracy, significant in AUC; 43 and 162 nulls",
        (lpset("accuracy"), "R16_Q1", "L188", "null"), (lpset("AUC"), "R16_Q1", "L188", "below"),
        *[(lpset(m), a, "L188", "null") for m in ("accuracy", "AUC") for a in ("R42_Q1", "L162")])
    add("on top tagging the random groupings' frozen features are significantly below those of the 17-class set",
        *[(r.full("top tagging", m, "lp"), RAND, "R16_Q1", "below") for m, _ in METRICS])
    add("quark/gluon, frozen: random grouping not significantly different from 17 classes",
        *[(r.full("quark/gluon tagging (Pythia)", m, "lp"), RAND, "R16_Q1", "null") for m, _ in METRICS])
    add("fine-tuned on JetClass the random grouping is above the 17-class model", (r.jc1, RAND, "R16_Q1", "above"))
    add("appendix E: kinematic-only pretraining reaches the same fine-tuned top Rej30% as zero-filled inputs",
        (f"top tagging, $R_{{30}}$, {R.HEADING['ft']}", "KIN", "L188", "null"))
    add("pretrained against from scratch: accuracy and AUC on top tagging and quark/gluon (Pythia)",
        *[(r.full(t, m, "ft"), "L188", "SCRATCH", "above") for t in ("top tagging", "quark/gluon tagging (Pythia)")
          for m in ("accuracy", "AUC")])
    add("pretrained against from scratch: Rej30% passes on neither benchmark, nothing on Herwig",
        *[(r.full(t, "$R_{30}$", "ft"), "L188", "SCRATCH", "null") for t in ("top tagging", "quark/gluon tagging (Pythia)")],
        *[(r.full("quark/gluon tagging (Herwig)", m, "ft"), "L188", "SCRATCH", "null") for m, _ in METRICS])
    gg = f"$X\\to gg$ vs $X\\to q\\bar q$, AUC, {R.HEADING['lp']}, class-balanced test jets"
    add("appendix: X->gg vs X->qq clearly lower at 17 classes, indistinguishable at 162 and for the random groupings",
        (gg, "R16_Q1", "L188", "below"), (gg, "L162", "L188", "null"), (gg, RAND, "L188", "null"),
        (gg, "R42_Q1", "L188", "report"))
    # tested on the runs of the JetClass-II bootstrap (l3_v5, two runs a flavor-boundary grouping): the third runs
    # (flav_third) are not in it, and this clause is not in the v2 text
    add("appendix: the flavor-boundary groupings between the 17-class model and the random groupings",
        (r.acc, "FLAV_F0", "R16_Q1", "above"), (r.acc, "FLAV_F1", "FLAV_F0", "above"), (r.acc, "FLAV_F1R", "FLAV_F0", "above"),
        (r.acc, RAND, "FLAV_F1", "above"), (r.acc, RAND, "FLAV_F1R", "above"))
    mlp_tail = "multilayer-perceptron probe on the frozen features"
    groups = "JetClass-II, accuracy on the 17 merged groups, "
    top_mlp = rf"top tagging, $R_{{30}}$, {mlp_tail}, missing inputs as for the linear probe"
    add("appendix: where the MLP probe changes a conclusion",
        (groups + mlp_tail, "R16_Q1_17", "L188_17", "below"),
        *[(groups + R.HEADING["lp"], a, "L188_17", "null") for a in ("L162_17", "R42_Q1_17", "R16_Q1_17")],
        (top_mlp, "R16_Q1_MASS", "L188", "above"),
        (rf"top tagging, $R_{{30}}$, {R.HEADING['lp']}", "R16_Q1_MASS", "L188", "null"))
    return tuple(out)


def check_claims(R, tested: dict) -> tuple:
    """(one line per tested difference, the lines whose test is missing or fails, AUC passes among the label sets)."""
    lines, bad, auc_pass = [], [], []
    for clause, head, a, b, want in claims(R, tested):
        v = tested.get((head, a, b))
        if not isinstance(v, tuple):
            verdict, nums = "MISSING" if v is None else "PENDING (rerun bootstrap)", ""
        else:
            z = v[0] / v[4]
            ok = z < -SIGMA if want == "below" else z > SIGMA if want == "above" else abs(z) < SIGMA
            verdict = "passes" if ok else "FAILS"
            if want == "measure":
                verdict = "significant" if abs(z) > SIGMA else "not significant"
            elif want == "report":
                verdict = "significant" if abs(z) > SIGMA else "not significant"
                if abs(z) > SIGMA:
                    auc_pass.append(f"{head} | {a} - {b} | {z:+.2f}")
            nums = f"delta {v[0]:.5g}  sigma {v[4]:.5g}  delta/sigma {z:+.2f}  "
        line = f"{clause} | {head} | {a} - {b} | wants {want} | {nums}{verdict}"
        lines.append(line)
        if verdict != "passes" and (want not in ("report", "measure") or verdict.startswith(("MISSING", "PENDING"))):
            bad.append(line)
    # the text says one AUC difference passes: a second one is a failed sentence
    bad += [f"a second AUC difference among the label sets passes | {x}" for x in auc_pass]
    return lines, bad


# ------------------------------------------------------------------ the numbers of the text
def numbers(got: dict, lp_cols, ft_cols, maps: dict, runs: dict) -> str:
    """Every number the v2 text prints that is not a macro of the build's results_generated.tex (which the draft also
    inputs): class counts, accuracies in percent, differences in percentage points, |Delta/sigma| of the central
    results, the output layer's accuracies, the resonance benchmark's efficiencies and the class-pair AUCs."""
    R, tested = got["R"], got["tested"]
    r = Rows(R, tested)
    lp, ft = dict(lp_cols), dict(ft_cols)
    got["old"] = dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}\s*(?:%.*)?$", got["built"]["results_generated.tex"], re.M))
    _fits, _fill, _chosen, _per = got["summary"][:4]
    _g = R.summary_ft(_per, "qg", {k: n for k, n, *_ in R.SUMMARY_PANELS}["qg"], "auc")
    got["ft_auc_qg"] = lambda arm: [_g(m) for m in runs[arm]]
    data = REPO / "experiments/FIGS/data/v2"

    def vals(cols, col, arm):
        v = [float(x) for x in cols[col](arm) if x is not None]
        n = len(runs[arm]) if arm in runs else len(R.FT_SCRATCH_MODELS)
        if len(v) != n:
            raise SystemExit(f"FATAL: {col}, {arm}: {len(v)} of {n} runs")
        return v
    mean = lambda cols, col, arm: float(np.mean(vals(cols, col, arm)))                     # noqa: E731
    pct = lambda cols, col, arm, nd=1: f"{100 * mean(cols, col, arm):.{nd}f}"              # noqa: E731
    pts = lambda head, a, b, nd=1: f"{100 * abs(r.get(head, a, b)[0]):.{nd}f}"             # noqa: E731
    zz = lambda head, a, b: f"{abs(r.z(head, a, b)):.1f}"                                  # noqa: E731
    one = lambda xs: MT.words(xs.pop()) if len(xs) == 1 else None                          # noqa: E731
    S = "trained from scratch"
    J2, J1, TA, TR, QA, QR = ("JetClass-II accuracy", "JetClass accuracy", "top accuracy", "top Rej30%",
                              "quark/gluon accuracy", "quark/gluon Rej30%")
    arms = {"Full": "L188", "Res": "L162", "Mid": "R42_Q1", "Coarse": "R16_Q1", "Rand": RAND,
            "ResMass": "L162_MASS", "CoarseMass": "R16_Q1_MASS"}
    out = {"Kfull": len(set(maps["L188"].values())), "Kres": len(set(maps["L162"].values())),
           "Kmid": len(set(maps["R42_Q1"].values())), "Kcoarse": len(set(maps["R16_Q1"].values())),
           "VRunsWord": one({len(runs[a]) for a in NESTED}), "VMassRunsWord": one({len(runs[m]) for m, _ in MASS}),
           "VFlavRunsWord": one({len(runs[a]) + len(FT.third(REPO, data).get(a, [])) for a in FLAV}),
           "VRandWord": MT.words(len([c for c in maps if c.startswith("RAND2_p")])),
           "VScratchRunsWord": MT.words(len(R.FT_SCRATCH_MODELS)),
           # the abstract's whole percents
           "VAccFullPct": pct(lp, J2, "L188", 0), "VAccCoarsePct": pct(lp, J2, "R16_Q1", 0),
           "VAccRandPct": pct(lp, J2, RAND, 0), "VDFtJcTwoCoarseRound": pts(r.jc2, "R16_Q1", "L188", 0)}
    if None in out.values():
        raise SystemExit(f"FATAL: label sets with different run counts: {out}")
    for w, a in arms.items():
        out[f"VLpJcTwo{w}"], out[f"VLpJcOne{w}"] = pct(lp, J2, a), pct(lp, J1, a)
        out[f"VFtJcTwo{w}"], out[f"VFtJcOne{w}"] = pct(ft, J2, a), pct(ft, J1, a)
        out[f"VLpTopRej{w}"] = MT.fmt_int(mean(lp, TR, a))
    out.update({"VLpJcTwoUntrained": pct(lp, J2, R.INIT_BN), "VLpJcTwoSophon": pct(lp, J2, R.SOPHON),
                "VFtJcTwoScratch": pct(ft, J2, S), "VFtJcOneScratch": pct(ft, J1, S),
                "VFtTopAccFull": pct(ft, TA, "L188", 2), "VFtTopAccScratch": pct(ft, TA, S, 2),
                "VFtQgAccFull": pct(ft, QA, "L188", 2), "VFtQgAccScratch": pct(ft, QA, S, 2)})
    # introduction: every label set's mean fine-tuned accuracy on top tagging and on quark/gluon lies within this many points
    gaps = [np.ptp([100 * mean(ft, t, a) for a in (*NESTED, RAND)]) for t in (TA, QA)]
    out["VBinaryFtAgree"] = f"{np.ceil(10 * max(gaps)) / 10:.1f}"
    lo, hi = sorted(vals(lp, J2, "R16_Q1_MASS"))[0], sorted(vals(lp, J2, "R16_Q1_MASS"))[-1]
    out.update({"VLpJcTwoCoarseMassLo": f"{100 * lo:.1f}", "VLpJcTwoCoarseMassHi": f"{100 * hi:.1f}"})
    # differences in percentage points, from the tested rows
    out.update({"VDLpJcTwoCoarse": pts(r.acc, "R16_Q1", "L188"), "VDLpJcTwoMid": pts(r.acc, "R42_Q1", "L188"),
                "VDLpJcTwoRes": pts(r.acc, "L162", "L188"), "VDLpJcTwoRand": pts(r.acc, RAND, "L188"), "VDLpJcOneRand": pts(r.jc1_lp, RAND, "L188"),
                "VDFtJcTwoCoarse": pts(r.jc2, "R16_Q1", "L188"), "VDFtJcOneCoarse": pts(r.jc1, "R16_Q1", "L188"),
                "VDFtJcTwoMid": pts(r.jc2, "R42_Q1", "L188"), "VDFtJcOneMid": pts(r.jc1, "R42_Q1", "L188"),
                "VDFtJcTwoGain": pts(r.jc2_six, "L188", "SCRATCH"), "VDFtJcOneGain": pts(r.jc1_six, "L188", "SCRATCH"),
                "VDFtJcOneMassRes": pts(r.jc1_six, "L162_MASS", "L162", 2),
                "VDFtJcOneMassCoarse": pts(r.jc1_six, "R16_Q1_MASS", "R16_Q1", 2),
                "VDFtJcTwoMassRes": pts(r.jc2_six, "L162_MASS", "L162", 2),
                "VDFtJcTwoMassCoarse": pts(r.jc2_six, "R16_Q1_MASS", "R16_Q1", 2),
                "VDFtJcOneRand": pts(r.jc1, RAND, "R16_Q1"),
                "VDFtTopAccGain": pts(r.full("top tagging", "accuracy", "ft"), "L188", "SCRATCH", 2),
                "VDFtQgAccGain": pts(r.full("quark/gluon tagging (Pythia)", "accuracy", "ft"), "L188", "SCRATCH", 2)})
    # RW-T 6 (user 2026-12-15): a difference always with its uncertainty, the build test's sigma
    pmz = lambda head, a, b: raw_pm(100 * abs(r.get(head, a, b)[0]), 100 * r.get(head, a, b)[4])  # noqa: E731
    out.update({"VDFtJcTwoGainPm": pmz(r.jc2_six, "L188", "SCRATCH"), "VDFtJcOneGainPm": pmz(r.jc1_six, "L188", "SCRATCH"),
                "VDFtTopAccGainPm": pmz(r.full("top tagging", "accuracy", "ft"), "L188", "SCRATCH"),
                "VDFtQgAccGainPm": pmz(r.full("quark/gluon tagging (Pythia)", "accuracy", "ft"), "L188", "SCRATCH")})
    # referees 2026-12-15: the 17-class top-tagging probe edge, signed, with the build test's sigma
    _t = r.get(r.full("top tagging", "accuracy", "lp"), "R16_Q1", "L188")
    out["VPdLpTopAccCoarseFullPm"] = raw_pm(100 * _t[0], 100 * _t[4])
    sizes = r.sizes()
    out.update({"VDFtJcTwoCoarseSmallest": pts(sizes[0], "R16_Q1", "L188"),
                "VDFtJcTwoCoarseSmaller": pts(sizes[-1], "R16_Q1", "L188"), "VFtSizesWord": MT.words(len(sizes))})
    # |Delta / sigma| of the central results
    out.update({"VZLpJcTwoCoarse": zz(r.acc, "R16_Q1", "L188"), "VZLpJcTwoRand": zz(r.acc, RAND, "R16_Q1"),
                "VZFtJcTwoCoarse": zz(r.jc2, "R16_Q1", "L188"), "VZFtJcOneCoarse": zz(r.jc1, "R16_Q1", "L188"),
                "VZFtJcTwoMassCoarse": zz(r.jc2_six, "R16_Q1_MASS", "R16_Q1"),
                "VZQgAuc": zz(r.full(AUC_PASS[0], AUC_PASS[1], AUC_PASS[2]), AUC_PASS[3], AUC_PASS[4]),
                "VZMassRes": zz(r.mass, "L162_MASS", "L162"), "VZMassCoarse": zz(r.mass, "R16_Q1_MASS", "R16_Q1"),
                "VZXbsCoarse": zz(r.xbx["xbs"], "R16_Q1", "L188"), "VZXbbCoarse": zz(r.xbx["xbb"], "R16_Q1", "L188")})
    # cold readers (draft e6e3b22): the step from 43 to 17 classes; the full uncertainty (run spreads and test-sample
    # term) of a difference between two label sets in fine-tuned Rej30%; 188 classes against from scratch in Rej30%
    out["VDLpJcTwoStep"] = pts(r.acc, "R16_Q1", "R42_Q1")
    out["VDLpJcTwoMidStep"] = pts(r.acc, "R42_Q1", "L162")
    # PI 2026-11-25 (ledger 33, 2(a)): the per-class JetClass recall differences, 17 - 188, in points
    pc = REPO / "experiments/FIGS/data/v2/perclass_recall"
    for w, f in (("Lp", "probe_jc1.json"), ("Ft", "ft_jc1_N1000000.json")):
        d = json.loads((pc / f).read_text())
        e, cls = d["diffs"]["R16_Q1-L188"], d["classes"]
        out[f"V{w}RecallNLower"] = MT.words(len(e["lower"]))
        for k, c in ((cls.index("label_Hcc"), "Hcc"), (cls.index("label_Hbb"), "Hbb")):
            out[f"VD{w}Recall{c}"] = f"{100 * abs(e['delta'][k]):.1f}"
        # the sentence of Results 4.5: frozen, the two largest losses are H->cc then H->bb; fine-tuned, only H->bb
        lower = sorted(e["lower"], key=lambda k: e["delta"][k])
        want = ["label_Hcc", "label_Hbb"] if w == "Lp" else ["label_Hbb"]
        if [cls[k] for k in lower[:len(want)]] != want or (w == "Ft" and len(lower) != 1) or e.get("higher"):
            raise SystemExit(f"FATAL: the per-class JetClass sentence no longer holds ({w}: {[cls[k] for k in lower]})")
        # LEDGER 37 2.6: after fine-tuning no class loses more than H->cc (VDFtRecallHcc)
        if w == "Ft" and cls[min(range(len(cls)), key=lambda k: e["delta"][k])] != "label_Hcc":
            raise SystemExit("FATAL: the largest fine-tuned JetClass recall loss is not H->cc")
    # (b) X->gg vs X->qq: AUCs and its test size; the full sigma of the top-tagging gain (check 2)
    ex = json.loads((REPO / "experiments/FIGS/data/v2/stats/ledger33_exports.json").read_text())
    gg = ex["gg_vs_qq"]
    out["VAucGgFull"], out["VAucGgCoarse"] = (f"{gg['arms'][a]['mean']:.4f}" for a in ("L188", "R16_Q1"))
    out["VErrGgCoarsePct"] = f"{100 * ((1 - gg['arms']['R16_Q1']['mean']) / (1 - gg['arms']['L188']['mean']) - 1):.0f}"
    out["VGgTestPerClass"] = MT.fmt_int(one_value(set(gg["test_jets"].values())))
    out["VFtTopRejScratchSigma"] = MT.fmt_int(r.get(r.full("top tagging", "$R_{30}$", "ft"), "L188", "SCRATCH")[4])
    # the fine-tuned and linear-probe JetClass-II accuracies of the two finest label sets, to two decimals (LEDGER 33.1)
    for w, arm in (("Full", "L188"), ("Res", "L162")):
        out[f"VFtJcTwo{w}Two"] = pct(ft, J2, arm, 2)
        out[f"VLpJcTwo{w}Two"] = pct(lp, J2, arm, 2)
    for w, task, nd in (("Top", "top tagging", 0), ("Qg", "quark/gluon tagging (Pythia)", 1)):
        h = r.full(task, "$R_{30}$", "ft")
        sig = [r.get(h, a, b)[4] for b, a in __import__("itertools").combinations(NESTED, 2)]
        out[f"VFt{w}RejSigLo"], out[f"VFt{w}RejSigHi"] = f"{min(sig):.{nd}f}", f"{max(sig):.{nd}f}"
        out[f"VZFt{w}RejScratch"] = zz(h, "L188", "SCRATCH")
    auc5 = lambda arm: f"{float(np.mean([float(x) for x in got['ft_auc_qg'](arm)])):.5f}"      # noqa: E731
    out["VFtQgAucCoarse"], out["VFtQgAucRes"] = auc5("R16_Q1"), auc5("L162")
    # RW-C 2a (user 2026-12-15): the 188-class network's trainable parameters, counted in the state dict of mtx-l188-s1
    # epoch 79 and of Sophon's released checkpoint alike (job rwc-facts-raunav: 8 particle and 2 class blocks,
    # 2,305,130 floats less 448 batch-norm buffers); MlstNParamsJc counted the 10-class JetClass network
    out["VParamsMillion"] = f"{N_PARAMS_188 / 1e6:.1f}"
    # RW-C 2d: the binomial test-sample SD of a fine-tuned accuracy where no bootstrap is stored (top, quark-gluon),
    # at the 188-class models' accuracy, on the test sets' sizes (rwc-facts-raunav)
    for w, (n, acc) in TEST_BINOMIAL.items():
        out[f"VTestSd{w}Pts"] = f"{100 * (acc * (1 - acc) / n) ** 0.5:.2f}"
        out[f"VTestDiff{w}Pts"], out[f"VTestN{w}"] = f"{TEST_PAIRED[w]:.3f}", MT.fmt_int(n)
    out["VTestNJcOne"] = MT.fmt_int(TEST_JC1)
    for w, m in (("Acc", "accuracy"), ("Auc", "AUC")):
        head = f"JetClass, {m}, {R.HEADING['lp']}, label sets"
        out[f"VZLpJcOneCoarse{w}"] = f"{abs(r.z(head, 'R16_Q1', 'L188')):.2f}"
    # PI 2026-11-25 (LEDGER 32.2): frozen JetClass 17 - 188 in points; the top-tagging working point: background jets
    # that pass at 30% signal efficiency (of the test set's), and the test-sample term of 188 - scratch in Rej30%
    out["VDLpJcOneCoarse"] = pts(f"JetClass, accuracy, {R.HEADING['lp']}, label sets", "R16_Q1", "L188")
    nkey = {k: n for k, n, *_ in R.SUMMARY_PANELS}["top"]
    _pass = R.summary_ft(got["summary"][3], "top", nkey, "r30_n_bkg_pass")
    _nb = R.summary_ft(got["summary"][3], "top", nkey, "n_background")
    out["VFtTopBkgPassFull"] = MT.fmt_int(np.mean([_pass(m) for m in runs["L188"]]))
    out["VFtTopBkgPassScratch"] = MT.fmt_int(np.mean(R.summary_scratch(got["summary"][3], "top", nkey, "r30_n_bkg_pass")))
    out["VFtTopNBkg"] = MT.fmt_int(one_value({_nb(m) for m in runs["L188"]}))
    out["VFtTopRejScratchBoot"] = MT.fmt_int(r.get(r.full("top tagging", "$R_{30}$", "ft"), "L188", "SCRATCH")[3])
    # Fig. 3 (a): the random groupings that merge X->bb with X->cc and those that keep them apart (LEDGER 32.4)
    _fits = got["summary"][0]
    merged, apart = [], []
    for m in runs[RAND]:
        g = "RAND2_p" + re.search(r"rand2p(\d)", m).group(1)
        (merged if maps[g]["X_bb"] == maps[g]["X_cc"] else apart).append(R._pair(_fits, m, "bb_vs_cc"))
    out["VAucBbRandMerged"] = f"{float(np.mean(merged)):.4f}"
    out["VAucBbRandApart"] = f"{float(np.mean(apart)):.4f}"
    out["VDQgAuc"] = f"{abs(r.get(r.full(AUC_PASS[0], AUC_PASS[1], AUC_PASS[2]), AUC_PASS[3], AUC_PASS[4])[0]):.4f}"
    n_pairs = len(list(__import__("itertools").combinations(NESTED, 2)))
    out["VNBinaryCmp"] = str(n_pairs * len(BINARY) * len(METRICS) * 2)
    # the run-to-run spread of the fine-tuned background rejection among the four label sets
    for w, col, nd in (("Top", TR, 0), ("Qg", QR, 1)):
        sd = [float(np.std(vals(ft, col, a), ddof=1)) for a in NESTED]
        out[f"VFt{w}RejSdLo"], out[f"VFt{w}RejSdHi"] = (f"{min(sd):.{nd}f}", f"{max(sd):.{nd}f}")
        out[f"VFt{w}RejFull"] = MT.fmt_int(mean(ft, col, "L188")) if nd == 0 else f"{mean(ft, col, 'L188'):.1f}"
        out[f"VFt{w}RejScratch"] = MT.fmt_int(mean(ft, col, S)) if nd == 0 else f"{mean(ft, col, S):.1f}"
    # the pretrained output layer (experiments/EVAL/head_accuracy.py; LEDGER 28 1.2, 31.2)
    f = sorted((data / "head_acc").glob("head_acc_bias_*.json"))
    if len(f) != 1:
        raise SystemExit(f"FATAL: {len(f)} output-layer files in {data / 'head_acc'}")
    doc = json.loads(f[0].read_text())
    ours = [doc["models"][m] for m in runs["L188"]]
    before = float(np.mean([m["accuracy"] for m in ours]))
    after = float(np.mean([m["bias_refit"]["accuracy"] for m in ours]))
    probe = mean(lp, J2, "L188")
    out.update({"VHeadAcc": f"{100 * before:.1f}", "VHeadRefit": f"{100 * after:.1f}",
                "VHeadClosed": f"{100 * (after - before) / (probe - before):.0f}",
                "VMajority": f"{100 * doc['majority']['accuracy']:.1f}", "VChance": f"{100 / out['Kfull']:.1f}",
                "VProbeNTrain": MT.fmt_int(ours[0]["bias_refit"]["n_train"]),
                "VProbePerClassMax": MT.fmt_int(ours[0]["bias_refit"]["train_class_count_max"]),
                "VProbePerClassMin": MT.fmt_int(ours[0]["bias_refit"]["train_class_count_min"])})
    # the resonance benchmark: signal efficiency in percent at the benchmark's background efficiency
    xbx = got["summary_kw"].get("xbx") or {}
    if not xbx.get("fits"):
        raise SystemExit("FATAL: no X->bb / X->bs fits in the build")
    XR, xfits, scr = xbx["XR"], xbx["fits"], xbx.get("scr") or {}
    stars = set()
    for sig, w in (("xbb", "Xbb"), ("xbs", "Xbs")):
        for a, arm in (("Full", "L188"), ("Mid", "R42_Q1"), ("Coarse", "R16_Q1")):
            recs = [XR.readout(xfits.get(m, {}).get(sig, {}), "head") for m in runs[arm]]
            if not all(recs):
                raise SystemExit(f"FATAL: {sig}, {arm}: a run without its fit")
            stars |= {x["eps_b_star"] for x in recs}
            out[f"V{w}{a}"] = f"{100 * float(np.mean([x['eps_s_at_star'] for x in recs])):.1f}"
        v = [x["eps_s_at_star"] for x in scr.get(sig, [])]
        if not v:
            raise SystemExit(f"FATAL: {sig}: no classifier trained from scratch")
        out[f"V{w}Scratch"] = f"{100 * float(np.mean(v)):.1f}"
    out["VXbxEpsB"] = f"{100 * one_value(stars):g}"
    # the most examples a classifier was fitted on; the validation jets choose the number (XBS/merge_length.py)
    out["VXbxHeadSamplesMax"] = MT.fmt_sci(one_value({v.get("head_samples_max", v["head_samples"]) for sigs in xfits.values() for v in sigs.values()
                                                      if v.get("head")}))
    # PI 2026-11-25 (LEDGER 32.3): the output-score discriminant of Fig. 5 (a) at the benchmark's background efficiency,
    # Sophon's direct X->bb readout, for the two label sets that keep X->bb as a class
    for a, arm in (("Full", "L188"), ("Res", "L162")):
        recs = [XR.readout(xfits.get(m, {}).get("xbb", {}), "zero_shot_xbb") for m in runs[arm]]
        if all(recs) and {x["eps_b_star"] for x in recs} <= stars:
            v = [100 * x["eps_s_at_star"] for x in recs]
            out[f"VXbbDirect{a}"] = MT.fmt_pm(float(np.mean(v)), float(np.std(v, ddof=1)))
        else:
            out[f"VXbbDirect{a}"] = r"\pending{no output-score value at this background efficiency in the build}"
    # class pairs: the AUC of a binary linear probe
    fits = got["summary"][0]
    for k, w in (("bb_vs_cc", "Bb"), ("bbqq_vs_ccqq", "Bbqq"), ("bc_vs_bq_cs", "Bc")):
        for a, arm in (("Full", "L188"), ("Mid", "R42_Q1"), ("Coarse", "R16_Q1")):
            v = [R._pair(fits, m, k) for m in runs[arm]]
            if None in v:
                raise SystemExit(f"FATAL: class pair {k}, {arm}: a run without its probe")
            out[f"VAuc{w}{a}"] = f"{float(np.mean(v)):.4f}"
            out[f"VAuc{w}{a}Three"] = f"{float(np.mean(v)):.3f}"
            out[f"VErr{w}{a}"] = f"{1 - float(np.mean(v)):.4f}"
        # ledger 35, second pass (editor F32): the relative rise of the error 1 - AUC at 43 classes, on figure 3's scale
        e = {a: 1 - float(np.mean([R._pair(fits, m, k) for m in runs[arm]])) for a, arm in (("Full", "L188"), ("Mid", "R42_Q1"))}
        out[f"VErr{w}MidPct"] = f"{100 * (e['Mid'] / e['Full'] - 1):.0f}"
    out.update(pi_prose_1126(got, r, lp, ft, mean, vals, pct, pts, out, xfits, XR, runs))
    # the revision checks of 2026-11-26 (experiments/FIGS/v2_rev35.py), and the mass-regression rows they report
    import v2_rev35
    o, got["rev35"] = v2_rev35.macros(got, maps, runs, lambda col, a: vals(lp, col, a), lambda col, a: vals(ft, col, a), REPO)
    out.update(o)
    # ledger 36 A3.2, A3.7 (PI 2026-11-30): recall losses as positive numbers, and frozen top tagging random - 17
    for w in ("MidLepton", "MidNeither", "CoarseBoth"):
        v = float(out[f"VRecall{w}"])
        if v >= 0:
            raise SystemExit(f"FATAL: the recall of {w} classes does not fall ({v})")
        out[f"VRecallLoss{w}"] = f"{-v:.1f}"
    # PI 2026-12-01 (LEDGER 37 2.5): the largest difference between nested-set linear-probe accuracies over both binary
    # benchmarks, in points
    nested = ("L188", "L162", "R42_Q1", "R16_Q1")
    out["VDLpBinaryAccMax"] = f"{100 * max(max(v) - min(v) for v in ([mean(lp, c, a) for a in nested] for c in (TA, QA))):.1f}"
    out["VDLpTopAccRandCoarse"] = f"{100 * (mean(lp, 'top accuracy', 'R16_Q1') - mean(lp, 'top accuracy', RAND)):.1f}"
    for head, w in ((r.acc, "LpJcTwo"), (r.jc2_six, "FtJcTwo"), (r.jc1_six, "FtJcOne")):
        for a, b, aw in (("L162_MASS", "L162", "Res"), ("R16_Q1_MASS", "R16_Q1", "Coarse")):
            v = r.get(head, a, b)
            d, sig = v[0], v[4]
            out[f"VDMass{w}{aw}"], out[f"VSigMass{w}{aw}"] = f"{100 * d:+.2f}", f"{100 * sig:.2f}"
            out[f"VZMass{w}{aw}"] = f"{d / sig:+.1f}"
            got["rev35"].append(f"mass row {head} | {a} - {b}: delta {100 * d:+.3f} pts, sigma {100 * sig:.3f}, "
                                f"delta/sigma {d / sig:+.2f}")
    return "% written by experiments/FIGS/mlst_v2_tables.py\n" + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in out.items())


def flav_lp(lp_vals, runs: dict, third: dict, data: pathlib.Path) -> dict:
    """{flavor-boundary grouping: its runs' frozen JetClass-II linear-probe accuracies}: lp_vals(grouping) (Table 2's
    source, the paper runs), then each third run (flav_third.third) from its v5 fit, which must give lp_vals' values for
    the paper runs."""
    out = {}
    for a in FLAV:
        v = list(lp_vals(a))
        if a in third:
            if [FT.fits_accuracy(data, m) for m in runs[a]] != v:
                raise SystemExit(f"FATAL: {a}: the v5 fits of {runs[a]} are not Table 2's values {v}")
            v += [FT.fits_accuracy(data, m) for m in third[a]]
        out[a] = v
    return out


def pi_prose_1126(got, r, lp, ft, mean, vals, pct, pts, out, xfits, XR, runs) -> dict:
    """The numbers of the PI's text of 2026-11-26 (pi_prose_1126.tex, LEDGER 34) that no earlier macro gives, and the
    words it uses for ratios ("fourfold", "more than a third", "a quarter", "about half a point"), checked here so
    that the build stops when one no longer holds."""
    J2, J1, TA, QA = "JetClass-II accuracy", "JetClass accuracy", "top accuracy", "quark/gluon accuracy"
    o = {}
    for w, a in (("Full", "L188"), ("Res", "L162"), ("Coarse", "R16_Q1"), ("ResMass", "L162_MASS"),
                 ("CoarseMass", "R16_Q1_MASS")):
        o[f"VLpTopAcc{w}"] = pct(lp, TA, a)
    # fine-tuned accuracy on the binary benchmarks: the spread of the four nested means, in points
    for w, col in (("Top", TA), ("Qg", QA)):
        m = [100 * mean(ft, col, a) for a in NESTED]
        o[f"VFt{w}AccRange"] = f"{max(m) - min(m):.2f}"
    # frozen accuracy on the pretraining classes with and without the mass regression, in points (a fall)
    for w, a, b in (("Res", "L162", "L162_MASS"), ("Coarse", "R16_Q1", "R16_Q1_MASS")):
        d = 100 * (mean(lp, J2, a) - mean(lp, J2, b))
        if d <= 0:
            raise SystemExit(f"FATAL: the frozen accuracy does not fall with the mass regression at {a} ({d:+.2f})")
        o[f"VDLpJcTwoMass{w}"] = f"{d:.1f}"
        o[f"VDFtJcOneMass{w}One"] = f"{100 * (mean(ft, J1, a) - mean(ft, J1, b)):.1f}"
        half = 100 * (mean(ft, J2, a) - mean(ft, J2, b))
        if not 0.35 <= half < 0.65:
            raise SystemExit(f"FATAL: 'about half a point' after fine-tuning does not hold at {a} ({half:.2f})")
    if o["VDFtJcOneMassResOne"] != o["VDFtJcOneMassCoarseOne"]:
        raise SystemExit("FATAL: 'by ... points on JetClass, at both label sets' needs one value: "
                         f"{o['VDFtJcOneMassResOne']} and {o['VDFtJcOneMassCoarseOne']}")
    data = REPO / "experiments/FIGS/data/v2"
    fl = flav_lp(lambda a: vals(lp, J2, a), runs, FT.third(REPO, data), data)
    fmean = lambda a: float(np.mean(fl[a]))                                                   # noqa: E731
    o["VLpJcTwoFlavZero"] = f"{100 * fmean('FLAV_F0'):.1f}"
    o["VLpJcTwoFlavOne"], o["VLpJcTwoFlavOneR"] = f"{100 * fmean('FLAV_F1'):.1f}", f"{100 * fmean('FLAV_F1R'):.1f}"
    # ledger 35, second pass (editor F04): how far the fine-tuned 188-class model ends below its own probe
    o["VDCsLpGap"] = f"{100 * (mean(lp, J2, 'L188') - mean(ft, J2, 'L188')):.1f}"
    # ledger 35 (one framing of the recovered share): fine-tuning recovers "about three quarters" of the frozen gap
    gap_lp = mean(lp, J2, "L188") - mean(lp, J2, "R16_Q1")
    gap_ft = mean(ft, J2, "L188") - mean(ft, J2, "R16_Q1")
    if not 0.7 <= 1 - gap_ft / gap_lp < 0.8:
        raise SystemExit(f"FATAL: 'about three quarters of the frozen gap' does not hold ({1 - gap_ft / gap_lp:.2f})")
    # ledger 35, S(L): the separations the text quotes, and the residual it names (the 43-class set keeps more
    # weighted separation than the flavor-boundary groupings yet scores lower)
    sep = {r["label_set"]: r for r in csv.DictReader((REPO / "experiments/FIGS/data/v2/stats/a1_separation.csv").open())}
    S = lambda a: float(sep[a]["S"])                                                          # noqa: E731
    for w, a in (("Res", "L162"), ("Mid", "R42_Q1"), ("Coarse", "R16_Q1"), ("FlavZero", "FLAV_F0"),
                 ("FlavOne", "FLAV_F1"), ("FlavOneR", "FLAV_F1R")):
        o[f"VSep{w}"] = f"{S(a):.2f}"
    rs = [S(a) for a in sep if a.startswith("RAND2_p")]
    o["VSepRandLo"], o["VSepRandHi"] = f"{min(rs):.2f}", f"{max(rs):.2f}"
    o["VSepNWord"] = MT.words(len(sep))
    if not (S("R42_Q1") > max(S("FLAV_F0"), S("FLAV_F1")) and mean(lp, J2, "R42_Q1") < min(fmean("FLAV_F0"), fmean("FLAV_F1"))):
        raise SystemExit("FATAL: the S(L) residual the text names (43 classes above the flavor-boundary groupings in S, below in accuracy) no longer holds")
    o["VDLpJcTwoFlavZero"] = f"{100 * (fmean('FLAV_F0') - mean(lp, J2, 'R16_Q1')):.1f}"
    # Sophon's output-score selection of X->bb at one decimal
    recs = [XR.readout(xfits.get(m, {}).get("xbb", {}), "zero_shot_xbb") for m in runs["L188"]]
    o["VXbbDirectFullOne"] = f"{100 * float(np.mean([x['eps_s_at_star'] for x in recs])):.1f}"
    o["VNTrainMillion"] = f"{int(str(got['old']['DesignNTrainSelected']).replace('{,}', '').replace(',', '')) / 1e6:.0f}"
    # the words
    err = lambda a: 1 - float(out[f"VAucBb{a}"])                                                     # noqa: E731
    if round(err("Coarse") / err("Full")) != 4:
        raise SystemExit(f"FATAL: 'a fourfold increase in the error' does not hold ({err('Coarse') / err('Full'):.2f})")
    two = 100 * (mean(ft, J2, "L188") - mean(ft, J2, "R16_Q1"))
    gain2 = 100 * (mean(ft, J2, "L188") - float(np.mean(vals(ft, J2, "trained from scratch"))))
    one = 100 * (mean(ft, J1, "L188") - mean(ft, J1, "R16_Q1"))
    gain1 = 100 * (mean(ft, J1, "L188") - float(np.mean(vals(ft, J1, "trained from scratch"))))
    if not (1 / 3 < two / gain2 < 1 / 2 and 0.2 <= one / gain1 < 0.3):
        raise SystemExit(f"FATAL: 'more than a third' ({two / gain2:.2f}) or 'a quarter' ({one / gain1:.2f}) fails")
    return o


def mass_macros(vals: dict) -> str:
    """The mass resolutions of the PI's text (LEDGER 34, section 4.6), in percent at Table 4's precision, from the
    same values; "about a quarter" (the Discussion) checked on the MLP probes."""
    def res(block, label):
        hit = [v for (b, n), v in vals.items() if b == block and n.endswith(label)]
        if len(hit) != 1:
            raise SystemExit(f"FATAL: table 4 row {block}, {label}: {len(hit)} matches")
        return hit[0][0]
    want = {"VResMlpFull": ("mlp", r"\Kfull{} classes"), "VResMlpRes": ("mlp", r"\Kres{} classes"),
            "VResMlpResMass": ("mlp", r"\Kres{} classes + mass target"), "VResMlpCoarse": ("mlp", r"\Kcoarse{} classes"),
            "VResMlpCoarseMass": ("mlp", r"\Kcoarse{} classes + mass target"),
            "VResHeadResMass": ("head", r"\Kres{} classes + mass target"), "VResSoftDrop": ("sd", "soft-drop mass")}
    v = {m: res(*k) for m, k in want.items()}
    for a, b in (("VResMlpRes", "VResMlpResMass"), ("VResMlpCoarse", "VResMlpCoarseMass")):
        gain = 1 - v[b] / v[a]
        if not 0.2 <= gain < 0.3:
            raise SystemExit(f"FATAL: 'about a quarter' does not hold for {a} ({gain:.2f})")
    return "".join(rf"\newcommand{{\{k}}}{{{100 * x:.1f}}}" + "\n" for k, x in v.items())


def table_cell(tex: str, block: int, heading: str | None, label: str, col: int, whole: bool = True) -> str:
    r"""One printed cell of a generated table: block number `block` (the blocks are opened by \toprule), under the \multicolumn heading `heading` (None:
    any), the row whose first cell is `label`, column `col`; whole=False keeps the mean only. The build stops when
    the cell is not found, so a number the text quotes is always the table's."""
    blocks = tex.split(r"\toprule")[1:]        # a table's blocks, each opened by its own rule
    cur, hit = None, []
    for ln in blocks[block].split("\n"):
        mc = re.match(r"\s*\\multicolumn\{\d+\}\{(?:[^{}]|\{[^{}]*\})*\}\{((?:[^{}]|\{[^{}]*\})*)\}", ln)
        if mc:
            cur = mc.group(1)
            continue
        cells = [c.strip() for c in ln.rstrip().removesuffix("\\\\").split("&")]
        if len(cells) > col and cells[0] == label and (heading is None or cur == heading):
            hit.append(cells[col])
    if len(hit) != 1:
        raise SystemExit(f"FATAL: cell {label!r} / {heading!r} / column {col}: {len(hit)} matches")
    return hit[0] if whole else hit[0].split(r"\,")[0]


TOP_BLOCK, QG_BLOCK = r"\textit{Top tagging}", r"\textit{Quark--gluon discrimination}"


def cell_macros(out: dict) -> str:
    """The numbers the appendix text quotes from Tables D8 and E1 (editor's marks 85, 87, 88 on draft 8f085fe)."""
    mlp, pub = out["table_mlp.tex"], out["table_published.tex"]
    ours, part = r"fine-tuned from \Kfull{} classes (this work)", r"ParT, fine-tuned~\cite{part}"
    v = {"VMlpTopRejCoarseMass": table_cell(mlp, 0, None, r"\Kcoarse{} classes + mass target", 3),
         "VMlpTopRejFull": table_cell(mlp, 0, None, r"\Kfull{} classes", 3),
         # RW-C 4: Table D1 in one block per benchmark (published_blocks): parameters, accuracy, AUC, Rej50, Rej30
         "VPubQgAccOurs": table_cell(pub, 0, QG_BLOCK, ours, 2, False),
         "VPubQgAccPart": table_cell(pub, 0, QG_BLOCK, part, 2, False),
         "VPubQgAucOurs": table_cell(pub, 0, QG_BLOCK, ours, 3, False),
         "VPubQgAucPart": table_cell(pub, 0, QG_BLOCK, part, 3, False),
         "VPubTopRejOurs": table_cell(pub, 0, TOP_BLOCK, ours, 5),
         "VMlpTopRejCoarse": table_cell(mlp, 0, None, r"\Kcoarse{} classes", 3),
         "VMlpTopRejRes": table_cell(mlp, 0, None, r"\Kres{} classes", 3),
         "VMlpTopRejResMass": table_cell(mlp, 0, None, r"\Kres{} classes + mass target", 3)}
    grp = out["table_groups.tex"]
    for w, head in (("Lp", r"\textit{linear probe on the frozen features}"), ("Mlp", r"\textit{MLP probe on the frozen features}")):
        for a, lab in (("Full", r"\Kfull{} classes"), ("Coarse", r"\Kcoarse{} classes")):
            v[f"VGroups{w}{a}"] = f"{float(table_cell(grp, 0, head, lab, 1, False)):.1f}"
    return "".join(rf"\newcommand{{\{k}}}{{{x}}}" + "\n" for k, x in v.items())


def pm_column(mean: float, sd: float | None, places: int) -> str:
    """mean +- sd at the column's decimals; a lone value, or runs that agree exactly, print the value alone."""
    if not sd:
        return MT._fixed(mean, places)
    return pm_digits(mean, sd, places)


def pm_digits(mean: float, sd: float, places: int) -> str:
    """mean +- sd at `places` decimals, the column's; a spread that rounds to zero there prints as zero at those decimals
    (user 2026-12-15, RW-C 4: 84.32 +- 0.00; the '<' bound of RW-T 1 withdrawn)."""
    if sd == 0:          # runs that agree exactly: the common value alone (make_tables.fmt_pm)
        return MT._fixed(mean, places)
    spread = MT._fixed(sd, places)      # RW-C 4: a spread that rounds to zero prints as zero, at the column's decimals
    return f"{MT._fixed(mean, places)}\\,$\\pm$\\,{spread}"


def small_spreads(tex: str) -> str:
    """A printed table's spreads that round to zero as a bound (user 29 Dec): 93.97 +- 0.00 -> 93.97 +- <0.01."""
    return re.sub(r"(\\pm\$\\,)0(?:\.(0+))?(?![\d.,{])",
                  lambda m: m[1] + "$<$" + (f"0.{'0' * (len(m[2]) - 1)}1" if m[2] else "1"), tex)


def _sd_txt(sd, spec: str) -> str:
    """A spread from _dec_digits as printed: a Decimal formatted, or its '$<$' bound as it is."""
    return sd if isinstance(sd, str) else format(sd, spec).replace(",", "{,}")


def _dec_digits(mean, sd, q):
    """Decimal form of pm_digits: (mean, sd) quantized at q; a spread that rounds to zero is '$<$' q (RW-T 1)."""
    from decimal import ROUND_HALF_EVEN
    s = sd.quantize(q, ROUND_HALF_EVEN)
    return mean.quantize(q, ROUND_HALF_EVEN), s        # RW-C 4: zero at the column's decimals, no '<' 


def two_decimals(tex: str, col: int) -> str:
    """Ledger 36 B5: column `col` of a reused table (accuracy in percent) at two decimals, mean and spread rounded
    half-even from the printed values; a spread that rounds to zero prints as a bound."""
    from decimal import Decimal, ROUND_HALF_EVEN
    q = Decimal("0.01")
    out = []
    for ln in tex.split("\n"):
        cells = ln.split("&")
        if len(cells) > col and ln.rstrip().endswith("\\\\") and r"\multicolumn" not in ln:
            m = CELL.match(cells[col].strip().removesuffix("\\\\").strip())
            if m:
                mean = Decimal(m["m"]).quantize(q, ROUND_HALF_EVEN)
                txt = f"{mean}"
                if m["s"]:
                    mn, sd = _dec_digits(Decimal(m["m"]), Decimal(m["s"]), q)
                    txt = f"{mn}" + r"\,$\pm$\," + f"{sd}"
                cells[col] = f" {txt} "
                ln = "&".join(cells)
        out.append(ln)
    return "\n".join(out)


def one_value(xs: set):
    if len(xs) != 1:
        raise SystemExit(f"FATAL: expected one value, found {sorted(xs)}")
    return next(iter(xs))


# ------------------------------------------------------------------ appendix tables
TOKEN = re.compile(r"tauh|taue|taum|tau|light|[bcsqgemv]")
TOKEN_TEX = {"tauh": r"\tau_h", "taue": r"\tau_e", "taum": r"\tau_\mu", "tau": r"\tau", "m": r"\mu", "v": r"\nu",
             "light": r"\text{light}"}


def class_tex(k: str) -> str:
    """A JetClass-II class in Sophon's notation: X_YY_bbtauhtaue -> $bb\tau_h\tau_e$, QCD_bbc -> $bbc$."""
    body = k.removeprefix("QCD_").removeprefix("X_YY_").removeprefix("X_")
    toks = TOKEN.findall(body)
    if "".join(toks) != body:
        raise SystemExit(f"FATAL: class name {k} not read")
    return "$" + " ".join(TOKEN_TEX.get(t, t) for t in toks).replace(" ", "") .replace("\\", " \\").strip() + "$"


def class_name(k: str) -> str:
    """A JetClass-II class with its decay structure: X_bb -> $X\to bb$, X_YY_bbcc -> $X\to YY\to bbcc$, QCD_bb -> QCD $bb$."""
    body = class_tex(k)
    if k.startswith("QCD_"):
        return "QCD light" if k == "QCD_light" else "QCD " + body
    return "$X\\to " + ("YY\\to " if k.startswith("X_YY_") else "") + body[1:]




def classmap_rows(maps: dict) -> list:
    """Table A1's rows (PI's request, 2026-11-25): (number of the class among the 188, its name, its class number in
    the 162-, 43- and 17-class sets), ordered so the nesting reads (by 17, then 43, then 162, then 188)."""
    m188, m162, m43, m17 = (maps[a] for a in NESTED)
    order = list(m188)
    for fine, coarse, what in ((m162, m43, "162 in 43"), (m43, m17, "43 in 17"), (m188, m162, "188 in 162")):
        for c in set(fine.values()):
            if len({coarse[k] for k in order if fine[k] == c}) != 1:
                raise SystemExit(f"FATAL: the label sets are not nested ({what})")
    rows = [(int(m188[k]) + 1, class_name(k), int(m162[k]) + 1, int(m43[k]) + 1, int(m17[k]) + 1) for k in order]
    rows.sort(key=lambda r: (r[4], r[3], r[2], r[0]))
    if len({r[1] for r in rows}) != len(rows):
        raise SystemExit("FATAL: two JetClass-II classes print the same name")
    return rows


def table_classmap(maps: dict) -> str:
    """Appendix Table A1 as Sophon's table I (user 2026-12-15, RW-C 4): one row per class of the 43-class set, grouped
    under its class of the 17-class set, with its member JetClass-II classes; the QCD classes in one row; normal size."""
    rows = classmap_rows(maps)          # (188 no., name, 162 no., 43 no., 17 no.), nested order
    groups: dict = {}
    for n188, name, _n162, n43, n17 in rows:
        groups.setdefault((n17, n43), []).append(name)
    qcd = [k for k, names in groups.items() if any(x.startswith("QCD") for x in names)]
    if len(qcd) != 1 or not all(x.startswith("QCD") for x in groups[qcd[0]]):
        raise SystemExit("FATAL: Table A1: the QCD classes are not exactly one class of the 43-class set")
    body, last17 = [], None
    for (n17, n43), names in groups.items():
        if last17 is not None and n17 != last17:
            body.append(r"\midrule")
        members = (rf"all \LitJetClassTwoNQcdClasses{{}} QCD classes" if (n17, n43) == qcd[0] else ", ".join(x.replace("$X\\to ", "$") for x in names))
        body.append(f"{n17 if n17 != last17 else ''} & {n43} & {members} \\\\")
        last17 = n17
    cap = (r"\caption{\textbf{The classes of the nested label sets.} Each row is one class of the \Kmid-class set and lists the original "
           r"JetClass-II classes that it contains. Rows between two lines belong to the same class of the \Kcoarse-class set. The first two columns "
           r"number the classes. The \Kres-class set keeps every decay of the last column apart and only merges the QCD jets. "
           r"The resonance $X$ decays directly or through two lighter resonances $Y$. The symbol $g$ is a gluon, $q$ an up or down quark, $\nu$ a neutrino, and "
           r"$\tau_h$, $\tau_e$ and $\tau_\mu$ are $\tau$ leptons that decay to hadrons, an electron or a muon. Antiquarks are not marked, "
           r"so that $bb$ stands for $b\bar b$.}\label{tab:classmap}\\")
    head = [r"\toprule", r"\Kcoarse & \Kmid & JetClass-II classes \\", r"\midrule"]
    return "\n".join([r"\begin{longtable}{@{}rr>{\raggedright\arraybackslash}p{12.2cm}@{}}", cap, *head, r"\endfirsthead",
                      *head, r"\endhead", r"\bottomrule", r"\endlastfoot", *body, r"\end{longtable}", ""])


def strip_bold(t: str) -> str:
    """Old generated tabulars without their bold (PI 2026-11-24, GO-6: no bold where one model is compared under labels)."""
    key = r"{\fontseries{b}\selectfont "
    while key in t:
        i = t.index(key)
        depth, j = 1, i + len(key)
        while depth:
            depth += {"{": 1, "}": -1}.get(t[j], 0)
            j += 1
        t = t[:i] + t[i + len(key):j - 1] + t[j:]
    return t


RENAME = ((r" classes + mass ", " classes + mass target "), ("released Sophon checkpoint", "Sophon (released)"),
          ("from scratch (this work)", "trained from scratch (this work)"), ("random partitions", "17 classes (random)"),
          (r"\textit{17-class partitions}", r"\textit{17 classes, other groupings}"), ("17-class partitions", "17 classes, other groupings"),
          (r"$^{\S}$", ""), ("multilayer-perceptron probe", "MLP probe"), ("of the pretraining head", "of the pretrained network"), ("$R_{30}$", r"Rej$_{30\%}$"), ("$R_{50}$", r"Rej$_{50\%}$"))
DROP_ROWS = ("random network", r"\quad BatchNorm recomputed")


AGREE_MARK = r"$^{\P}$"
NUM = re.compile(r"(?<![\w.$^{])(\d+\.\d+)")


def pct(cell: str) -> str:
    """Every decimal number of a cell times 100, exactly: the decimal point moves two places (0.71658 -> 71.658,
    0.00022 -> 0.022, 0.940 -> 94.0), so no digit is added, dropped or rounded."""
    from decimal import Decimal
    cell = re.sub(r"(\$<\$)(\d+\.\d+)", lambda m: m.group(1) + format(Decimal(m.group(2)).scaleb(2), "f"), cell)
    return NUM.sub(lambda m: format(Decimal(m.group(1)).scaleb(2), "f"), cell)


def percent_columns(tab: str) -> str:
    """A rendered tabular with each column headed "accuracy" printed in percent (PI 2026-11-25, LEDGER 32.3): the
    header gains "(%)" and every cell below it is scaled by pct."""
    lines, col = tab.split("\n"), None
    for i, ln in enumerate(lines):
        if r"\toprule" in ln:          # a new block of the table: its own header decides
            col = None
        parts = [x.strip() for x in ln.rstrip(" \\").split("&")] if "&" in ln else None
        if parts and any(x.lower() == "accuracy" for x in parts):
            col = [j for j, x in enumerate(parts) if x.lower() == "accuracy"][0]
            lines[i] = ln.replace("accuracy", r"accuracy (\%)", 1)
            continue
        if col is not None and parts and len(parts) > col and "multicolumn" not in ln:
            cells = ln.split("&")
            cells[col] = pct(cells[col])
            lines[i] = "&".join(cells)
    return "\n".join(lines)


OURS = ("(this work)", "kinematic inputs only")
CELL = re.compile(r"^\s*(?P<m>-?[\d{},]*\.?\d+)(?:\\,\$\\pm\$\\,(?P<s>[\d{},]*\.?\d+))?\s*$")


def _decimals(cell: str) -> int | None:
    m = CELL.match(cell)
    if not m:
        return None
    t = m["m"].replace("{,}", "")
    return len(t.split(".")[1]) if "." in t else 0


def published_precision(tab: str, ovo: dict | None = None) -> str:
    """PI 2026-11-25 (LEDGER 33.4): in the comparison with published taggers our rows follow the published precision
    of each column of each block (the decimals of the published rows), and on JetClass our AUC is the one-versus-one
    average of the published definition (stats/table_e1_ovo.json), at that precision."""
    from decimal import Decimal, ROUND_HALF_EVEN
    blocks, cur = [], []
    for ln in tab.split("\n"):
        if r"\toprule" in ln and cur:
            blocks.append(cur)
            cur = []
        cur.append(ln)
    blocks.append(cur)
    out = []
    for b in blocks:
        head = next((ln for ln in b if "&" in ln and "AUC" in ln), "")
        auc_col = [x.strip() for x in head.split("&")].index("AUC") if "AUC" in head else None
        task = None
        rows = []
        for ln in b:
            mc = re.match(r"\s*\\multicolumn\{\d+\}\{(?:[^{}]|\{[^{}]*\})*\}\{(.*?)\}", ln)
            if mc:
                task = mc.group(1)
            rows.append((task, ln))
        data = [(t, ln) for t, ln in rows if "&" in ln and ln.rstrip().endswith("\\\\") and "multicolumn" not in ln]
        places = {}
        for t, ln in data:
            if any(o in ln for o in OURS):
                continue
            for j, c in enumerate(ln.rstrip(" \\").split("&")[1:], 1):
                d = _decimals(c)
                if d is not None:
                    places[(t, j)] = max(places.get((t, j), 0), d)
        new = []
        for t, ln in rows:
            if (t, ln) in data and any(o in ln for o in OURS):
                cells = ln.rstrip().removesuffix("\\\\").split("&")
                for j in range(1, len(cells)):
                    mark = re.search(r"\$\^\{?\\[A-Za-z]+\}?\$\s*$", cells[j])
                    m = CELL.match(cells[j][:mark.start()] if mark else cells[j])
                    if not m or (t, j) not in places:
                        continue
                    q = Decimal(1).scaleb(-places[(t, j)])
                    val = Decimal(m["m"].replace("{,}", ""))
                    if ovo and t == "JetClass" and j == auc_col:
                        name = "trained from scratch" if "scratch" in cells[0] else "188 classes"
                        val = Decimal(repr(ovo[name]["auc_ovo"]))
                    mean = format(val.quantize(q, ROUND_HALF_EVEN), ",f").replace(",", "{,}")
                    txt = mean
                    if m["s"] and not (ovo and t == "JetClass" and j == auc_col):
                        mn, sd = _dec_digits(val, Decimal(m["s"].replace("{,}", "")), q)
                        txt = format(mn, ",f").replace(",", "{,}") + r"\,$\pm$\," + _sd_txt(sd, ",f")
                    elif ovo and t == "JetClass" and j == auc_col:
                        mn, sd = _dec_digits(val, Decimal(repr(ovo[name]["auc_ovo_sd"])), q)
                        txt = format(mn, "f") + r"\,$\pm$\," + _sd_txt(sd, "f")
                    cells[j] = " " + txt + (mark.group(0).strip() if mark else "") + " "
                ln = "&".join(cells) + "\\\\"
            new.append(ln)
        out.append("\n".join(new))
    return "\n".join(out)


def drop_block(t: str, title: str) -> str:
    """A tabular without the row block headed \\multicolumn{..}{..}{title}: its heading, its rows and the \\midrule that
    closes it (user 2026-12-15, RW-T 4: appendix D is top tagging and quark-gluon only)."""
    lines, out, skip = t.split("\n"), [], False
    for ln in lines:
        if ln.strip().startswith(r"\multicolumn") and ln.strip().endswith("{" + title + r"} \\"):
            skip = True
            continue
        if skip:
            if ln.strip() == r"\midrule":
                skip = False
            continue
        out.append(ln)
    return "\n".join(out)


def reuse(built: dict, key: str, caption: str, label: str, size: str = r"\fontsize{9}{11}\selectfont",
          ovo: dict | None = None, split: bool = False, drop: tuple = ()) -> str:
    """A table the paper's build writes (its tabulars as they are: every cell is the build's), under the rewrite's
    caption and row names, without bold and without the rows of the network the text does not use. split: each
    tabular after the first in a float of its own under the same number (ContinuedFloat), for a table taller than the
    page (user 2026-12-12: Table D1's last row ran under the page number)."""
    old = built.get(key)
    if old is None:
        raise SystemExit(f"FATAL: the build wrote no {key}")
    tabs = re.findall(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", old, re.S)
    if not tabs:
        raise SystemExit(f"FATAL: no tabular in {key}")
    body = []
    for t in tabs:
        t = strip_bold(t)
        for title in drop:
            t = drop_block(t, title)
        if ovo is not None:
            t = published_precision(t, ovo)
        t = percent_columns(t)
        for a, b in RENAME:
            t = t.replace(a, b)
        body.append("\n".join(ln for ln in t.split("\n") if not ln.lstrip().startswith(DROP_ROWS)))
    if AGREE_MARK in "".join(body):
        caption += r" $^{\P}$ marks a run spread below the last digit shown."
    head = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}\label{{{label}}}", size, r"\setlength{\tabcolsep}{4pt}"]
    if not split:
        return "\n".join(head + ["\n\\par\\medskip\n".join(body), r"\end{table}", ""])
    more = [[r"\begin{table}[t]", r"\ContinuedFloat", r"\centering", r"\caption[]{(continued)}", size,
             r"\setlength{\tabcolsep}{4pt}", t, r"\end{table}"] for t in body[1:]]
    return "\n".join(head + [body[0], r"\end{table}"] + [ln for m in more for ln in m] + [""])


def mass_values(R, runs: dict) -> dict:
    """{(block, row label as Table 4 prints it): (resolution mean, SD, response mean, SD)} from the build's mass file
    (the values mlst_results.table_mass prints), blocks "head" and "mlp", and ("sd", "soft-drop mass"), one evaluation,
    without a spread (LEDGER 37 1.8)."""
    atlas = R._load(REPO / "experiments/FIGS/data/v2" / R.MASS_RES)
    g = R.MASS_GROUPS[0][0]
    out = {}
    for block, est, arms in (("head", "regressed", R.MASS), ("mlp", "mlp", R.MASS_ROWS)):
        for arm in arms:
            name = R.LABEL[arm] + " "          # as in a table row, where " &" follows the label (RENAME's " + mass ")
            for x, y in RENAME:
                name = name.replace(x, y)
            name = name.strip()
            if name.startswith(DROP_ROWS):
                continue
            cell = []
            for k in ("resolution", "median"):
                v = [R._ares(atlas, m, est, g, k) for m in runs[arm]]
                if not v or None in v:
                    raise SystemExit(f"FATAL: table 4, {arm} {est} {k}: a run without its value")
                cell += [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None]      # PI 2026-12-10: two runs too
            out[(block, name)] = tuple(cell)
    cell = []
    for k in ("resolution", "median"):
        cell += [float(R._groomed(atlas, g, k)), None]
    out[("sd", "soft-drop mass")] = tuple(cell)
    return out


def mass_columns(tex: str, vals: dict) -> str:
    """Table 4 (PI 2026-11-26, LEDGER 34.4): the resolution in percent with one decimal, the response with three (a
    spread that rounds to zero to its first significant digit, that cell alone: pm_digits), every cell from the
    unrounded values (vals: mass_values), matched to its row by block and label."""
    rows, block = [], None        # each a line to keep, or (row label, its key in vals) for a data row
    for ln in tex.split("\n"):
        if ln.strip() == r"& resolution & median response \\":
            ln = r" & resolution (\%) & median response \\"
        elif r"\multicolumn" in ln:
            block = "mlp" if "MLP" in ln else "head"
        elif "&" in ln and ln.rstrip().endswith(r"\\"):
            name = ln.split("&")[0].strip()
            key = ("sd", name) if name == "soft-drop mass" else (block, name)
            if key not in vals:
                raise SystemExit(f"FATAL: table 4 row {key} has no value")
            rows.append((name, key))
            continue
        rows.append(ln)
    pr, pm = 1, 3
    out, seen = [], set()
    for r in rows:
        if isinstance(r, tuple):
            name, key = r
            rm, rs, mm, ms = vals[key]
            r = f"{name} & {pm_column(100 * rm, None if rs is None else 100 * rs, pr)} & {pm_column(mm, ms, pm)} " + "\\\\"
            seen.add(key)
        out.append(r)
    if r"resolution (\%)" not in "\n".join(out) or not seen:
        raise SystemExit("FATAL: table 4 header or rows not found")
    return "\n".join(out)


def appendix_tables(got: dict, maps: dict) -> dict:
    """The appendix's value tables in Tables 2 and 3's form: the AUC columns, the flavor-boundary groupings, Herwig."""
    R = got["R"]
    fits, fill, chosen, per, runs = got["summary"][:5]
    runs = R._pooled(runs)
    S = "trained from scratch"
    pre = [(name(maps, a), a, len(runs[a])) for a in NESTED + (RAND,) + tuple(m for m, _ in MASS)]
    refs = [None, ("untrained network", R.INIT_BN, len(runs[R.INIT_BN])), ("Sophon (released)", R.SOPHON, 1)]
    scr = [None, (S, S, len(R.FT_SCRATCH_MODELS))]
    sizes = {k: n for k, n, *_ in R.SUMMARY_PANELS}

    def probe(ds, met):
        g = R.summary_probe(fits, fill, chosen, ds, met)
        return lambda a: [] if g is None or (a == R.SOPHON and ds in R.SUMMARY_NO_SOPHON and R.SOPHON_MODEL not in fill) \
            else [g(m) for m in runs[a]]

    def ft(key, met):
        g = R.summary_ft(per, key, sizes[key], met)
        return lambda a: (R.summary_scratch(per, key, sizes[key], met) if a == S else [] if g is None
                          else [g(m) for m in runs[a]])

    def tab(cols, rows, head):
        body, _ = value_table(cols, rows, "--")
        return [r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule", *head, r"\midrule", *body, r"\bottomrule",
                r"\end{tabular}"]

    def two(caption, label, a, b):
        return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}\label{{{label}}}",
                          r"\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{4pt}", r"\textit{Linear probes}\par\smallskip",
                          *a, r"\par\medskip", r"\textit{Fine-tuned}\par\smallskip", *b, r"\end{table}", ""])
    auc_head = [r" & JetClass-II & JetClass & Top tagging & Quark/gluon \\"]
    auc = two(r"AUC of the models of Tables~\ref{tab:probes} and~\ref{tab:finetuned}, averaged over classes on "
              r"JetClass-II and JetClass; mean $\pm$ standard deviation over runs.", "tab:auc",
              tab([("JetClass-II AUC", probe("jc2_188", "macro_auc_ovr")), ("JetClass AUC", probe("jc1", "macro_auc_ovr")),
                   ("top AUC", probe("top", "auc")), ("quark/gluon AUC", probe("qg", "auc"))], pre + refs, auc_head),
              tab([("JetClass-II AUC", ft("jc2", "macro_auc_ovr")), ("JetClass AUC", ft("jc1", "macro_auc_ovr")),
                   ("top AUC", ft("top", "auc")), ("quark/gluon AUC", ft("qg", "auc"))], pre + scr, auc_head))
    # short row names: with "17 classes, " before each the six columns were 82-98 pt wider than the text block
    flav = [(w, a, len(runs[a])) for a, w in
            (("FLAV_F0", "no flavor boundary"), ("FLAV_F1", "$b$-quark boundary"), ("FLAV_F1R", "random flavor boundary"))]
    keep = [("random grouping" if x[1] == RAND else x[0], *x[1:]) for x in pre if x[1] in ("R16_Q1", RAND)]
    # PI RW-4: a table too wide has too many columns. Six columns were 37-54 pt wider than the text block, so this
    # table keeps the accuracy on the two multi-class tasks and the background rejection on the two binary ones
    four = lambda f: [("JetClass-II accuracy", f("jc2_188" if f is probe else "jc2", "accuracy")),    # noqa: E731
                      ("JetClass accuracy", f("jc1", "accuracy")), ("top Rej30%", f("top", "r30")),
                      ("quark/gluon Rej30%", f("qg", "r30"))]
    four_head = [r" & JetClass-II & JetClass & Top tagging & Quark/gluon \\",
                 r" & Accuracy (\%) & Accuracy (\%) & Rej$_{30\%}$ & Rej$_{30\%}$ \\"]
    flavor = two(r"The flavor-boundary groupings, each with 17 classes, beside the 17-class model and the random "
                 r"grouping: accuracy and background rejection Rej$_{30\%}$; mean $\pm$ standard deviation over the two runs of "
                 r"each flavor-boundary grouping, the three seeds of the 17-class model and the five random groupings.",
                 "tab:flavor", tab(four(probe), keep[:1] + flav + keep[1:], four_head),
                 tab(four(ft), keep[:1] + flav + keep[1:], four_head))
    hw_head = [r" & Accuracy (\%) & Rej$_{50\%}$ & Rej$_{30\%}$ \\"]
    hw = lambda f: [("accuracy", f("qg_herwig", "accuracy")), ("Rej50%", f("qg_herwig", "r50")),     # noqa: E731
                    ("Rej30%", f("qg_herwig", "r30"))]
    herwig = two(r"Quark--gluon discrimination scored on Herwig jets, for models trained on Pythia jets; mean $\pm$ "
                 r"standard deviation over runs.", "tab:herwig",
                 tab(hw(probe), pre + refs[:2], hw_head), tab(hw(ft), pre + scr, hw_head))
    # cold readers (draft e6e3b22): every number the text quotes is in a table. The linear probes' AUC over the
    # resonant and the QCD classes and of the class pairs; fine-tuned JetClass-II below the largest training set; the
    # resonance benchmark; the pretrained output layer
    four = [(n, a, k) for n, a, k in pre if a in NESTED]
    pair = lambda key: (lambda a: [R._pair(fits, m, key) for m in runs[a]])                           # noqa: E731
    # PI 2026-11-25 (ledger 33, check 3): every number the text quotes in a table. The random groupings that merge
    # X->bb with X->cc and those that keep them apart (D4), and Sophon's output-score selection of X->bb (D6), from the
    # statistics agent's export (stats/ledger33_exports.json)
    ex = json.loads((REPO / "experiments/FIGS/data/v2/stats/ledger33_exports.json").read_text())
    extra = {"RAND_MERGED": ex["rand_bb_cc"]["merged"]["runs"], "RAND_APART": ex["rand_bb_cc"]["apart"]["runs"],
             **{f"OUT_{a}": [100 * got["summary_kw"]["xbx"]["fits"][m]["xbb"]["zero_shot_xbb"]["eps_s_at_star"] for m in runs[a]]
                for a in ("L188", "L162")}}
    only = lambda key, f: (lambda a: (extra[a] if a in key else []) if a in extra else f(a))     # noqa: E731
    rand_rows = [None, ("Random, merged", "RAND_MERGED", len(extra["RAND_MERGED"])),
                 ("Random, apart", "RAND_APART", len(extra["RAND_APART"]))]
    split = one_tab(r"Linear probes on JetClass-II in more detail: AUC averaged over the resonant and over the QCD "
                    r"classes, and AUC of binary probes on three pairs of classes; mean $\pm$ standard deviation over runs. The "
                    r"last two rows are the random 17-class groupings that merge $X\to b\bar b$ with $X\to c\bar c$ "
                    r"and those that keep them apart.",
                    "tab:pairs", tab([("AUC resonant", only((), probe("jc2_188", "macro_auc_resonant"))),
                                      ("AUC QCD", only((), probe("jc2_188", "macro_auc_qcd"))),
                                      ("bb vs cc", only(("RAND_MERGED", "RAND_APART"), pair("bb_vs_cc"))),
                                      ("bbqq vs ccqq", only((), pair("bbqq_vs_ccqq"))),
                                      ("bc vs bq, cs", only((), pair("bc_vs_bq_cs")))], four + rand_rows,
                                     [r" & \multicolumn{2}{c}{All classes, AUC} & \multicolumn{3}{c}{Pairs of classes, AUC} \\",
                                      r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
                                      r" & Resonant & QCD & $b\bar b$ / $c\bar c$ & $b\bar bqq$ / $c\bar cqq$ & $bc$ / $bq$, $cs$ \\"]), sep="3pt", size="{8}{9.4}")
    ftn = lambda n, k="jc2": (lambda a: (R.summary_scratch(per, k, n, "accuracy") if a == S         # noqa: E731
                                         else [R._ft(per, k, m, n, "accuracy") for m in runs[a]]))
    # ledger 35, second pass (editor F10): JetClass beside JetClass-II, the two panels of the training-size figure.
    # User 2026-12-13 18:40 (item 6): every half-decade size (v2_sizes: the kept sizes from per, the new from the rows'
    # read-out, a draft's unread cells DRAFT_CELL)
    data = REPO / "experiments/FIGS/data/v2"
    ssl = SS.shown(REPO, data)
    SZ_ = SZ.Sizes(R, per, runs, ssl=SS.ssl_ft(R, data) if ssl else {})
    blocks, unread = [], []
    for t, title in (("jc2b", "JetClass-II"), ("jc1", "JetClass")):
        ns = SZ_.sizes(t)
        # RW-F 8 (user 2026-12-17): one notation, mean +- SD as every other table; transposed so that it fits: one row
        # per training size, one column per model (value_table's rows are the sizes, its columns the models)
        models = [r for r in four + ([(SS.SSL_LABEL, SS.SSL, len(ssl))] if ssl else []) + scr
                  if r is not None]
        body, miss = value_table([(f"accuracy {name}", (lambda n, a=arm: SZ_.column(t, n)(a))) for name, arm, _k in models],
                                 [(R._power(f"{n:e}"), n, min(k for _n, _a, k in models)) for n in ns],
                                 SZ.DRAFT_CELL if not SZ_.final else "--")
        unread += miss
        blocks += [rf"\textit{{{title}}}\par\smallskip", r"\begin{tabular}{@{}l" + "c" * len(models) + "@{}}",
                   r"\toprule", "Labeled jets & " + " & ".join(name for name, _a, _k in models) + r" \\", r"\midrule",
                   *body, r"\bottomrule", r"\end{tabular}", r"\par\medskip"]
    # the self-supervised model's sizes still training print a dash (build_ft_budget_jobs.SSL_NOT_READ, () in the paper)
    if [u for u in unread if not (SZ_.B.SSL_NOT_READ and u[1].endswith(SS.SSL_LABEL))] and SZ_.final:
        raise SystemExit(f"FATAL: tab:size lacks {unread} in a final build")
    if not SZ_.final:
        print(f"DRAFT TABLE: tab:size ({len(unread)} JetClass-II and JetClass cells not read; {SZ.PREVIEW_ENV}=1)")
    # user 2026-12-11: top tagging and quark-gluon against size; below the full sets the fixed schedule (ft_v2/fixed,
    # checked at its rows' recorded rates), the full sets ParT's recipe, marked with a dagger, never mixed silently
    bench = {k: sorted(n for n in R._sizes(per, k) if n < sizes[k] and all(
        R._ft(per, k, m, n, "accuracy") is not None for a in NESTED for m in runs[a])) for k in ("top", "qg")}
    # RW-C 2c (user 2026-12-15): top tagging and quark-gluon below the full sets ran on the step rule of 16 Nov, before
    # the JetClass rule max(3,000, 0.08 N): two generations of runs, so their blocks leave the table (macros kept)
    for k, title in ():
        ns = bench[k] + [sizes[k]]
        blocks += [rf"\textit{{{title}}}\par\smallskip",
                   *tab([(f"accuracy {n}", ftn(n, k)) for n in ns], four + scr,
                        [" & " + " & ".join(R._power(f"{n:e}") for n in bench[k]) + " & "
                         + R._power(f"{sizes[k]:e}") + r"$^{\dagger}$ \\"]), r"\par\medskip"]
    size = "\n".join([r"\begin{table}[t]", r"\centering",
                       r"\caption{Fine-tuned accuracy (\%) against the number of training jets; mean $\pm$ standard "
                       r"deviation over runs. "
                       r"The JetClass-II set of \VSzShortN{} jets holds "
                       r"\VSzJcTwoShortJets.}\label{tab:size}",
                       r"\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{3pt}", *blocks[:-1],
                       r"\end{table}", ""])
    sz_macros, sz_lines = SZ.macros(SZ_)
    print("\n".join(sz_lines))
    size_macros = bench_size_macros(R, per, runs, bench, (sizes["top"], sizes["qg"])) + sz_macros
    xbx = got["summary_kw"].get("xbx") or {}
    XR, xfits, xscr = xbx.get("XR"), xbx.get("fits") or {}, xbx.get("scr") or {}
    eff = lambda sig: (lambda a: ([100 * x["eps_s_at_star"] for x in xscr.get(sig, [])] if a == S else   # noqa: E731
                                  [100 * rec["eps_s_at_star"] for m in runs[a]
                                   if (rec := XR.readout(xfits.get(m, {}).get(sig, {}), "head"))]))
    # the output scores' X->bs column: the pretrained X->bq output, the closest class (quoted in section 4.4)
    near = lambda a: [100 * xfits[m]["xbs"]["zero_shot_xbq"]["eps_s_at_star"] for m in runs[a[4:]]]   # noqa: E731
    xbs = lambda a: near(a) if a in extra else eff("xbs")(a)                                          # noqa: E731
    res = one_tab(r"The resonance benchmark: signal efficiency in percent at a background efficiency of \VXbxEpsB\%, for "
                  r"a classifier on the frozen features, for the same network trained from scratch, and for "
                  r"Sophon's selection from the output scores where $X\to b\bar b$ is a class; mean $\pm$ standard "
                  r"deviation over runs.", "tab:resonance",
                  tab([("X->bb", only(("OUT_L188", "OUT_L162"), eff("xbb"))), ("X->bs", xbs)],
                      four + scr + [None, ("188 classes, output scores", "OUT_L188", len(extra["OUT_L188"])),
                                    ("162 classes, output scores", "OUT_L162", len(extra["OUT_L162"]))],
                      [r" & $X\to b\bar b$ & $X\to bs$ \\"]))
    res = resonance_rows(res, xscr)
    mean = {sig: RO.meantoken_eff(data, {a: runs[a] for a in NESTED + (RAND,)}, sig) for sig in SS.SIGNALS}
    if all(mean.values()):           # the self-supervised model's row stands beside the label sets' of the same read-out
        res = resonance_linear(res, {sig: {a: [100 * XR.readout(xfits[m][sig], "linear")["eps_s_at_star"] for m in runs[a]]
                                           for a in NESTED + (RAND,)} for sig in SS.SIGNALS},
                               {sig: {**mean[sig], **({SS.SSL: SS.resonance(data, ssl, sig)} if ssl else {})} for sig in SS.SIGNALS}, maps)
    return {"table_auc.tex": auc, "table_flavor.tex": flavor, "table_herwig.tex": herwig, "table_pairs.tex": split,
            "table_size.tex": size, "table_resonance.tex": res, "size_macros.tex": size_macros,
            "sizes.txt": "\n".join(sz_lines) + "\n"}


def bench_size_macros(R, per: dict, runs: dict, bench: dict, full: tuple) -> str:
    """The numbers the top-tagging text quotes from tab:size (user 2026-12-11), in points of accuracy: what the
    188-class model gains over training from scratch at the smallest and largest size below the full set
    (VBench<Task>Gain<Smallest|Largest>), and the largest |mean paired difference| of a coarser nested set from the
    188-class model of the same seed at any of these sizes (VBench<Task>DiffMax); the sizes, the full sets' included."""
    seed = lambda m: re.search(r"-s(\d+)$", m).group(1)      # noqa: E731
    out = {}
    for k, w in (("top", "Top"), ("qg", "Qg")):
        ns = bench[k]
        if not ns:
            raise SystemExit(f"FATAL: tab:size has no {k} size below the full set")
        for n, tag in ((ns[0], "Smallest"), (ns[-1], "Largest")):
            pre = [100 * R._ft(per, k, m, n, "accuracy") for m in runs["L188"]]
            scr = [100 * x for x in R.summary_scratch(per, k, n, "accuracy")]
            if len(scr) < 2:
                raise SystemExit(f"FATAL: {k} N={n}: fewer than two from-scratch seeds")
            out[f"VBench{w}Gain{tag}"] = f"{np.mean(pre) - np.mean(scr):.1f}"
            # RW-T 6: with its uncertainty, the two groups' spreads combined (independent runs)
            out[f"VBench{w}Gain{tag}Pm"] = raw_pm(float(np.mean(pre) - np.mean(scr)),
                                                  float(np.hypot(np.std(pre, ddof=1), np.std(scr, ddof=1))))
        worst = 0.0
        for n in ns:
            ref = {seed(m): 100 * R._ft(per, k, m, n, "accuracy") for m in runs["L188"]}
            for a in NESTED[1:]:
                got = {seed(m): 100 * R._ft(per, k, m, n, "accuracy") for m in runs[a]}
                if set(got) != set(ref):
                    raise SystemExit(f"FATAL: {k} N={n} {a}: seeds {sorted(got)} differ from 188 classes {sorted(ref)}")
                worst = max(worst, abs(float(np.mean([got[s] - ref[s] for s in ref]))))
        out[f"VBench{w}DiffMax"] = f"{worst:.1f}"
    if bench["top"][0] != bench["qg"][0] or bench["top"][-1] != bench["qg"][-1]:
        raise SystemExit("FATAL: top tagging and quark-gluon differ in their sizes below the full set")
    out["VBenchSmallestN"] = R._power(f"{bench['top'][0]:e}")
    out["VBenchLargestN"] = R._power(f"{bench['top'][-1]:e}")
    out["VBenchFullTopN"], out["VBenchFullQgN"] = (R._power(f"{n:e}") for n in full)
    return "".join(rf"\newcommand{{\{k}}}{{{x}}}" + "\n" for k, x in out.items())


def one_tab(caption: str, label: str, tabular: list, sep: str = "4pt", size: str = "{9}{11}") -> str:
    return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}\label{{{label}}}",
                      rf"\fontsize{size}\selectfont\setlength{{\tabcolsep}}{{{sep}}}", *tabular, r"\end{table}", ""])


def table_head(got: dict, runs: dict) -> str:
    """The pretrained output layer on the probes' test jets, as it is and with only its class biases refitted
    (experiments/EVAL/head_accuracy.py), beside the linear probe: each run of the 188-class model and Sophon (released)."""
    R = got["R"]
    f = sorted((REPO / "experiments/FIGS/data/v2/head_acc").glob("head_acc_bias_*.json"))
    doc = json.loads(f[0].read_text())["models"]
    g = R.summary_probe(*got["summary"][:3], "jc2_188", "accuracy")
    rows = [(f"188 classes, run {k}", m) for k, m in enumerate(runs["L188"], 1)] + [("Sophon (released)", R.SOPHON_MODEL)]
    if any(m not in doc for _, m in rows):
        raise SystemExit(f"FATAL: the output-layer file lacks {[m for _, m in rows if m not in doc]}")
    body = [f"{n} & {100 * doc[m]['accuracy']:.2f} & {100 * doc[m]['bias_refit']['accuracy']:.2f} & "
            f"{100 * float(g(m)):.2f}" + r" \\" for n, m in rows]
    return one_tab("Accuracy (\\%) on the class-balanced JetClass-II test jets of the pretrained output layer, of the same "
                   "layer with only its class biases refitted on the balanced training jets, and of the linear probe.",
                   "tab:head", [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
                                r" & Output layer & Biases refitted & Linear probe \\", r"\midrule", *body,
                                r"\bottomrule", r"\end{tabular}"])



def main() -> int:
    maps = class_maps(REPO)
    got = capture(REPO)
    R, built = got["R"], got["built"]
    t2, t3, pending, lp_cols, ft_cols = tables23(got, maps)
    lines, bad = check_claims(R, got["tested"])
    d = REPO / OUT
    d.mkdir(parents=True, exist_ok=True)
    (d / "claims.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(ln for ln in lines if "binary benchmarks: no significant" not in ln or "passes" not in ln))
    print(f"fine-tuning read-out: {R.ft_source(REPO / 'experiments/FIGS/data/v2')}")
    print(f"pending cells: {len(pending)}")
    for r, c in pending:
        print(f"  PENDING  Table 3 | {r} | {c}")
    if bad:      # STYLE section 4: the build stops when a sentence's test is missing or fails
        raise SystemExit("FATAL: a clause of the text without a passing test:\n" + "\n".join(bad))
    runs = R._pooled(got["summary"][4])
    data = REPO / "experiments/FIGS/data/v2"
    third, ssl = FT.third(REPO, data), SS.shown(REPO, data)
    if line := SS.status(REPO, data):
        print(line)
    print(XD.status(data))
    out = {"table_models.tex": table_models(maps, {**runs, **{a: runs[a] + t for a, t in third.items()}},
                                            sum(len(t) for t in third.values()), len(ssl)),
           "table_benchmarks.tex": table_benchmarks(got, maps), "table2.tex": t2, "table3.tex": t3,
           "numbers.tex": numbers(got, lp_cols, ft_cols, maps, runs),
           "pending.txt": "".join(f"Table 3 | {r} | {c}\n" for r, c in pending),
           "results_generated.tex": built["results_generated.tex"],
           "table_classmap.tex": table_classmap(maps), **appendix_tables(got, maps), "table_head.tex": table_head(got, runs),
           "table4.tex": mass_columns(reuse(built, "tables/mlst_mass.tex", TABLE4_CAPTION, "tab:mass"),
                                       mv := mass_values(R, runs)),
           # RW-T 4: without its last column (the value zero takes after the input normalization)
           # RW-C 4: as table 2 of the Particle Transformer paper, from the availability marks of the reused table
           "table_inputs.tex": table_inputs(drop_last_column(reuse(built, "tables/mlst_inputs.tex", INPUTS_CAPTION,
                                                                   "tab:inputs"), "lccc", "lcc")),
           # two floats under one number: in one float the blocks overran the page number (da28a31 p. 25, 72f1a76 p. 34)
           # RW-C 4: one block per benchmark, as tables 5 and 6 of the Particle Transformer paper (published_blocks)
           "table_published.tex": published_blocks(reuse(built, "tables/mlst_published.tex", PUBLISHED_CAPTION,
                                                         "tab:published", r"\footnotesize", ovo=load_ovo(),
                                                         drop=("JetClass",))),
           "table_mlp.tex": reuse(built, "tables/mlst_mlp.tex", MLP_CAPTION, "tab:mlp", r"\fontsize{8}{10}\selectfont"),
           "table_bigrejection.tex": RO.big_table(data, ssl), "table_charmratio.tex": RO.ratio_table(data),
           "table_rates.tex": table_rates(),
           "table_rates_compact.tex": table_rates_compact(bool(ssl), bool(ssl) and SS.TEST_MARK in (data / SS.SSL_FT).read_text()),
           "table_groups.tex": two_decimals(reuse(built, "tables/mlst_coarse.tex", GROUPS_CAPTION, "tab:groups"), 1)}
    out["numbers.tex"] += mass_macros(mv) + cell_macros(out) + out.pop("size_macros.tex")
    out["numbers.tex"] += "".join(rf"\newcommand{{\{k}}}{{{x}}}" + "\n" for k, x in XD.macros(data).items())
    late = GEN.awaited(data)
    print("\n".join(f"AWAITED  {x}" for x in late))
    out["numbers.tex"] += r"\newcommand{\CapAwaited}{%s}" % (r" Networks marked as awaited are still being trained." if late else "") + "\n"
    out["numbers.tex"] += r"\newcommand{\CapMassLine}{%s}" % (r" The dashed line is the mass measured in the detector after soft drop." if mass_files(data) else "") + "\n"
    if ssl:
        out["numbers.tex"] += ssl_macros(out["numbers.tex"], data, ssl)
        case, case_lines = SS.case_macros(R, data, got["summary"][3], runs, ssl)
        print("\n".join(case_lines))
        out["numbers.tex"] += "".join(rf"\newcommand{{\{k}}}{{{x}}}" + "\n" for k, x in {**SS.settings(REPO), **case}.items())
    # the probes on smaller samples (appendix C.5) and fine-tuning from random class-attention layers (appendix_ssl.tex)
    small = CK.small(data, {**{a: runs[a] for a in NESTED}, "INIT": R.INIT_BN_MODELS})
    ft = lambda m: R._ft(got["summary"][3], "jc2", m, 1_000_000, "accuracy")      # noqa: E731
    out["table_attnsmall.tex"] = CK.small_table(small)
    fresh = CK.fresh_macros(data, {m: ft(m) for a in ("L188", "R16_Q1") for m in runs[a]})
    jc = lambda per, ms: [100 * R._ft(per, "jc1", m, 1_000_000, "accuracy") for m in ms]      # noqa: E731
    per = got["summary"][3]
    fresh |= CK.jetclass_control(data, jc(per, runs["R16_Q1"]), jc(SS.ssl_ft(R, data), ssl) if ssl else (),
                                 [100 * r["accuracy"] for r in per["jc1"][R.SCRATCH][1_000_000]],
                                 bool(ssl) and SS.TEST_MARK in (data / SS.SSL_FT).read_text())
    out["numbers.tex"] += "".join(rf"\newcommand{{\{k}}}{{{x}}}" + "\n" for k, x in {**CK.small_macros(small), **fresh}.items())
    if ssl:
        print(CK.control_line(data, RO.ssl_values(R, data, ssl)["Ft"],
                              {a: [100 * ft(m) for m in ms] for a, ms in RO.members(R, runs).items()},
                              SS.TEST_MARK in (data / SS.SSL_FT).read_text()))
    out["table_published.tex"] = no_empty_rows(out["table_published.tex"])
    # ledger 35 (audit V4, A1): the table of the stated differences, the A1 separation CSV and its macros
    rv_files, rv_macros = RV.build()
    out.update(rv_files)
    out["numbers.tex"] += rv_macros
    # the numbers of the text of January 2027 and the checks of its statements (the build stops when one fails)
    out["numbers.tex"] += "".join(rf"\newcommand{{\{k}}}{{{x}}}" + "\n" for k, x in VT.macros(data).items())
    out["rev35.txt"] = "\n".join(got["rev35"]) + "\n"
    out["pairs_rej50.csv"] = got["rej50_csv"]
    out["pairs_rej90.csv"], out["pairs_rej90_runs.csv"] = got["rej90_csv"], got["rej90_runs_csv"]
    out.update(got.get("extra_files", {}))       # ledger 38 evidence (v2_rev38): rev38.txt and its CSVs
    out["numbers.tex"] += text_macros(out["numbers.tex"] + out["results_generated.tex"])
    for f, text in out.items():
        if f.endswith(".tex"):
            out[f] = set_captions(text)
            if f not in ("numbers.tex", "results_generated.tex"):
                out[f] = small_spreads(out[f])
    out["numbers.tex"] = re.sub(r"(?m)^\\newcommand\{\\VEffOne.*$", lambda m: small_spreads(m[0]), out["numbers.tex"])
    for f in ("numbers.tex", "results_generated.tex"):
        out[f] = space_after_powers(out[f])
    for f, text in out.items():
        (d / f).write_text(text)
    import v2_supplement
    v2_supplement.write(R, data, runs, lp_cols, ft_cols, SZ.Sizes(R, got["summary"][3], runs, ssl=SS.ssl_ft(R, data) if ssl else {}),
                        third, ssl)
    print("V2 TABLES COMPLETE")
    return 0


# User 2026-12-15 (RW-T 4): a caption says first what is shown, then each encoding once; no results, no repeat of the
# mean +- SD convention (section 3.5), at most 70 words. The reused tables' captions, replaced by label.
CAPTIONS = {
    "tab:resonance": r"\textbf{Selecting resonance jets from QCD jets with the frozen networks.} Entries give the share (\%) of $X\to b\bar b$ or "
                     r"$X\to bs$ jets kept when \VXbxEpsB\% of the QCD jets pass, for jets with a mass of \XbxWindowLo{} to \XbxWindowHi~GeV. "
                     r"Higher is better. Rows give the labels used in pretraining on JetClass-II. \CapNested{} \CapRandom\CapSsl{} "
                     r"The first block trains a small network on the class token. "
                     r"Networks trained from scratch learn from the same resonance and QCD jets as a whole. The output probabilities of the "
                     r"pretrained classes need no further training, and those of $X\to bq$ replace the missing class for $X\to bs$ jets. "
                     r"The two lower blocks train linear probes, which should be compared only within their block. Entries are the mean $\pm$ one standard "
                     r"deviation over \CapRunsRandom.",
    "tab:size": r"\textbf{Accuracy after fine-tuning for each number of labeled jets.} Columns give the labels used in pretraining on JetClass-II. "
                r"\CapNested\CapSsl{} Each network gets a new classification head and is trained on the given number of labeled jets, and "
                r"networks trained from scratch see only these jets. Entries give the accuracy (\%) on the \Kfull{} classes of JetClass-II or the ten classes of JetClass, "
                r"as the mean $\pm$ one standard deviation over \CapRuns. Higher is better. The JetClass-II samples of \VSzShortN{} and "
                r"\FtSizeESix{} jets hold \VSzJcTwoShortJets{} and \VProbeNTrain{} jets because some classes have fewer jets.",
    "tab:mass": r"\textbf{Precision of the estimated jet mass.} All values compare an estimated with the true jet mass on JetClass-II test jets. The resolution is half the central "
                r"68\% range of the ratio of the two, relative to its median, and lower is better. The median response is the median of that ratio, "
                r"and one is best. Rows give the labels used in pretraining and whether the network also learned the jet mass. The upper block "
                r"uses the mass output learned in pretraining. The middle block trains a small network on the frozen class token. "
                r"The soft-drop mass is the reconstructed mass without a correction. Entries are the mean $\pm$ one standard deviation over "
                r"\VRunsWord{} pretraining seeds without and \VMassRunsWord{} with the mass target.",
    "tab:published": r"\textbf{Comparison with published taggers.} Entries give the accuracy, the area under the receiver operating characteristic curve (AUC) and the background "
                     r"rejection at 50\% and 30\% signal efficiency, which is the inverse of the share of background jets kept. Higher is better. The "
                     r"signal is a top-quark jet in the upper and a quark jet in the lower block. Rows marked as fine-tuned start from a pretrained "
                     r"network, and the others are trained from scratch. Our entries are the mean $\pm$ one standard deviation over \CapRuns{} or "
                     r"\VScratchRunsWord{} runs from scratch. The published uncertainties cover repeated training or fine-tuning. "
                     r"Quark--gluon models that use particle identities distinguish charged hadrons, neutral hadrons, photons, electrons and muons.",
}
LINEAR_PROBE = r"\textit{Linear probe on the"


def set_captions(tex: str) -> str:
    """The CAPTIONS caption of every float whose label is in CAPTIONS (the caption text up to its \\label)."""
    for label, cap in CAPTIONS.items():
        key = rf"\label{{{label}}}"
        i = tex.find(key)
        if i < 0:
            continue
        j = tex.rfind(r"\caption{", 0, i)
        tex = tex[:j] + rf"\caption{{{cap}}}" + tex[i:]
    return tex


TEXT_MACRO = re.compile(r"\\T([apr])([A-Z][A-Za-z]+)")


def raw_pm(mean: float, sd: float) -> str:
    """mean +- sd to four decimals: the source of a text macro only (text_round rounds it once, to the text's precision)."""
    return f"{mean:.4f}" + r"\,$\pm$\," + f"{sd:.4f}"


def text_round(name: str, value: str, kind: str) -> str:
    """User 2026-12-15 (RW-T 6): one precision per quantity in the text. a: an accuracy in percent, one decimal;
    p: a difference in points, one decimal, two below one point; r: a rejection, three significant figures from 100,
    two below, to the place of the spread's first digit (second if that is 1). The spread goes to the mean's last
    place, '<' its unit when it rounds to zero. Re-rounds the build's printed value, which stands unchanged where it
    ends in an exact half at the new place (rounding twice could differ)."""
    v = value.replace("$-$", "-").replace("{,}", "").replace(r"\xspace", "").strip()
    parts = v.split(r"\,$\pm$\,")
    if len(parts) > 2 or not all(re.fullmatch(r"-?\d+(\.\d+)?", p) for p in parts):
        raise SystemExit(f"FATAL: \\T{kind}{name}: cannot read the build's value {value!r}")
    mean = float(parts[0])
    mag = int(np.floor(np.log10(abs(mean)))) if mean else 0
    if kind == "a":
        places = 1
    elif kind == "p":
        places = 1 if abs(mean) >= 1 else 2
    else:                                 # the spread's first digit, kept between two and three significant figures
        lo, hi = 1 - mag, 2 - mag if abs(mean) >= 100 else 1 - mag
        sd = float(parts[1]) if len(parts) == 2 else 0.0
        first = -int(np.floor(np.log10(sd))) if sd else hi
        if sd and f"{sd:e}".startswith("1"):      # a spread starting with 1 keeps its second digit (PDG)
            first += 1
        places = min(max(first, lo), 2 - mag)
    for p in parts:      # an exact half beyond the new place: rounding twice could differ, so the build's value stands
        d = decimal.Decimal(p).scaleb(places)
        if d != d.to_integral_value() and abs(d - d.to_integral_value(rounding=decimal.ROUND_DOWN)) == decimal.Decimal("0.5"):
            return value

    def fmt(x: float) -> str:
        s = f"{round(x, places):.{max(places, 0)}f}"
        ip, _, fp = s.lstrip("-").partition(".")
        ip = f"{int(ip):,}".replace(",", "{,}") if len(ip) > 3 else ip
        return ("-" if s.startswith("-") and float(s) != 0 else "") + ip + ("." + fp if fp else "")
    out = fmt(mean)
    if len(parts) == 2:
        sd = round(float(parts[1]), places)
        out += r"\,$\pm$\," + fmt(abs(float(parts[1])))     # RW-C 4: zero at the column's decimals, no '<' 
    return out


def text_macros(defs_tex: str) -> str:
    """\\T<kind><Name> for every such macro the v2 text uses, from the build's \\<Name> (text_round); those of the
    self-supervised model (VSsl..., ...Ssl) only when it is shown (its text stands behind \\ifdefined\\VSslName)."""
    defs = dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}\s*(?:%.*)?$", defs_tex, re.M))
    used = sorted({m for f in (REPO / "paper/journal/v2").glob("*.tex") for m in TEXT_MACRO.findall(f.read_text())})
    if "VSslName" not in defs:
        used = [(k, n) for k, n in used if not (n.startswith("VSsl") or n.endswith("Ssl"))]
    missing = [f"\\{n}" for _, n in used if n not in defs]
    if missing:
        raise SystemExit(f"FATAL: text macros of undefined build macros: {missing}")
    return "".join(f"\\newcommand{{\\T{k}{n}}}{{{text_round(n, defs[n], k)}}}\n" for k, n in used)


MACRO_LINE = re.compile(r"^(\\newcommand\{\\[A-Za-z]+\}\{)(.*?)(\}\s*(?:%.*)?)$", re.M)
POWER_OF_TEN = re.compile(r"10\^\{?-?\d")


def space_after_powers(tex: str) -> str:
    """User 2026-12-11: a macro whose value holds a power of ten (\\FtSizeESix = 10^6) swallowed the space after it
    ("10^6jets"); every such macro ends in \\xspace (the xspace package, loaded by the documents that input these files)."""
    def fix(m):
        body = m.group(2)
        if POWER_OF_TEN.search(body) and not body.endswith(r"\xspace"):
            body += r"\xspace"
        return m.group(1) + body + m.group(3)
    return MACRO_LINE.sub(fix, tex)


# RW-C 4 (user 2026-12-15): Table B1 as table 2 of the Particle Transformer paper, kinematics first. Each input of the
# reused table: (category, variable as printed there, definition)
INPUT_ROWS = (
    ("Kinematics", r"$\Delta\eta$", r"difference in pseudorapidity between the particle and the jet axis"),
    ("", r"$\Delta\phi$", r"difference in azimuthal angle between the particle and the jet axis"),
    ("", r"$\log p_{\mathrm{T}}$, rescaled", r"logarithm of the particle's $p_{\mathrm T}$, the jet rescaled to $p_{\mathrm T} = \DesignRescalePt$~GeV"),
    ("", r"$\log E$, rescaled", r"logarithm of the particle's energy, the jet rescaled as above"),
    ("", r"$\log(p_{\mathrm{T}}/p_{\mathrm{T}}^{\mathrm{jet}})$", r"logarithm of the particle's $p_{\mathrm T}$ relative to the jet $p_{\mathrm T}$"),
    ("", r"$\log(E/E^{\mathrm{jet}})$", r"logarithm of the particle's energy relative to the jet energy"),
    ("", r"$\Delta R$", r"angular separation between the particle and the jet axis, $\sqrt{(\Delta\eta)^2 + (\Delta\phi)^2}$"),
    ("Particle identification", "electric charge", "electric charge of the particle"),
    ("", "charged hadron", "whether the particle is a charged hadron"),
    ("", "neutral hadron", "whether the particle is a neutral hadron"),
    ("", "photon", "whether the particle is a photon"),
    ("", "electron", "whether the particle is an electron"),
    ("", "muon", "whether the particle is a muon"),
    ("Track displacement", r"$d_0$", "transverse impact parameter of the track"),
    ("", r"$\sigma_{d_0}$", r"uncertainty of $d_0$"),
    ("", r"$d_z$", "longitudinal impact parameter of the track"),
    ("", r"$\sigma_{d_z}$", r"uncertainty of $d_z$"))
INPUTS_CAPTION_PART = (r"\textbf{The inputs of the network for each particle.} A check mark means that the dataset provides the input and "
                       r"a dash that it does not. All models use the same \FillNFeatures{} inputs, and missing ones are filled in.")


def table_inputs(tex: str) -> str:
    """Table B1 from the reused inputs table's rows (input & top & quark/gluon); FATAL if its inputs differ."""
    marks = {}
    for ln in tex.split("\n"):
        if ln.rstrip().endswith("\\\\") and "&" in ln and not ln.lstrip().startswith("input"):
            c = [x.strip() for x in ln.rstrip()[:-2].split("&")]
            marks[c[0]] = tuple(r"\checkmark" if x == r"$\bullet$" else "--" for x in c[1:])
    if sorted(marks) != sorted(v for _, v, _ in INPUT_ROWS) or set(sum(marks.values(), ())) - {r"\checkmark", "--"}:
        raise SystemExit(f"FATAL: Table B1: inputs {sorted(marks)} are not INPUT_ROWS")
    body = []
    for cat, var, d in INPUT_ROWS:
        if cat and body:
            body.append(r"\midrule")
        body.append(f"{cat} & {var} & {d} & \\checkmark & {marks[var][0]} & {marks[var][1]} \\\\")
    return "\n".join([r"\begin{table}[t]", r"\centering", r"\caption{" + INPUTS_CAPTION_PART + r"}\label{tab:inputs}",
                      r"\small\setlength{\tabcolsep}{3pt}",
                      r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.9cm} l >{\raggedright\arraybackslash}p{5.3cm}"
                      r" >{\centering\arraybackslash}p{1.6cm} *{2}{>{\centering\arraybackslash}p{1.2cm}}@{}}", r"\toprule",
                      r"Category & Variable & Definition & {\footnotesize JetClass, \mbox{JetClass-II}} & {\footnotesize Top tagging} & "
                      r"{\footnotesize Quark--gluon} \\", r"\midrule", *body,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


PUBLISHED_CAPTION_BLOCKS = CAPTIONS["tab:published"]
# RW-E a (user 2026-12-16): no single-run rows in any table; the kinematic-inputs model has one run.
PUBLISHED_SINGLE_RUN = "kinematic inputs only"


def published_blocks(tex: str) -> str:
    """Table D1 (user 2026-12-15, RW-C 4): the reused table's two tabulars per benchmark (parameters, training jets,
    accuracy | AUC, Rej50, Rej30) merged into one block per benchmark with the columns parameters, accuracy, AUC,
    Rej50%, Rej30%; the training-set column and the rounding note leave. Rows matched by name; FATAL on a clash."""
    tabs = re.findall(r"\\begin\{tabular\*\}.*?\\end\{tabular\*\}", tex, re.S)
    if len(tabs) != 4:
        raise SystemExit(f"FATAL: Table D1: {len(tabs)} tabulars, not 4")

    def rows(t):
        out, head, title = {}, None, None
        for ln in t.split("\n"):
            ln = ln.strip()
            if ln.startswith(r"\multicolumn"):
                title = ln
            elif ln.endswith("\\\\") and "&" in ln:
                c = [x.strip() for x in ln[:-2].split("&")]
                if head is None:
                    head = c[1:]
                else:
                    out[c[0]] = dict(zip(head, c[1:]))
        return title, out

    blocks = []
    for k, label in ((0, "Top tagging"), (2, "Quark--gluon discrimination")):
        (_t1, a), (_t2, b) = rows(tabs[k]), rows(tabs[k + 1])
        names = [n for n in list(b) + [n for n in a if n not in b] if PUBLISHED_SINGLE_RUN not in n]
        body = []
        for n in names:
            # Focus the paper comparison on neural taggers with both rejection operating points.
            if n.startswith(("constituent multiplicity", "linear EFP", "PFN-Ex")):
                continue
            r = {**a.get(n, {}), **b.get(n, {})}
            cells = [r.get("parameters", "--"), r.get(r"accuracy (\%)", "--"), r.get("AUC", "--"),
                     r.get(r"Rej$_{50\%}$", "--"), r.get(r"Rej$_{30\%}$", "--")]
            body.append(f"{n} & " + " & ".join(cells) + r" \\")
        blocks += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{label}}}}} \\", *body]
    t = "\n".join([r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{4.1cm}ccccc@{}}", r"\toprule",
                   r" & Parameters & Accuracy (\%) & AUC & Rej$_{50\%}$ & Rej$_{30\%}$ \\", *blocks, r"\bottomrule",
                   r"\end{tabular}"])
    return "\n".join([r"\begin{table}[t]", r"\centering",
                      r"\caption{" + PUBLISHED_CAPTION_BLOCKS + r"}\label{tab:published}",
                      r"\footnotesize\setlength{\tabcolsep}{3pt}", t, r"\end{table}", ""])


def drop_last_column(tex: str, spec: str, new_spec: str) -> str:
    """A reused table without its last column: every row loses its last cell, the column spec `spec` becomes
    `new_spec`; FATAL if the spec or a row is not as expected."""
    if tex.count(spec) != 1:
        raise SystemExit(f"FATAL: drop_last_column: column spec {spec!r} not found once")
    out = []
    for ln in tex.replace(spec, new_spec).split("\n"):
        if ln.rstrip().endswith("\\\\") and "&" in ln:
            cells = ln.rstrip()[:-2].split("&")
            if len(cells) != len(spec):
                raise SystemExit(f"FATAL: drop_last_column: {len(cells)} cells in {ln!r}")
            ln = "&".join(cells[:-1]).rstrip() + r" \\"
        out.append(ln)
    return "\n".join(out)


def no_empty_rows(tex: str) -> str:
    """Ledger 38 (Table D1): a data row whose cells are all dashes is dropped."""
    keep = []
    for ln in tex.split("\n"):
        cells = [c.strip().rstrip("\\").strip() for c in ln.split("&")[1:]]
        if ln.rstrip().endswith("\\\\") and cells and all(c in ("--", "", "---") for c in cells):
            continue
        keep.append(ln)
    return "\n".join(keep)


def resonance_rows(tex: str, xscr: dict) -> str:
    """Ledger 38 (A6.7, E9), PI 2026-12-10: Table C3's from-scratch row and a row for the random groupings, each the
    mean +- SD over its runs (the random groupings' from the statistics module's macros, ev38_stats.py)."""
    out, done = [], 0
    for ln in tex.split("\n"):
        if ln.startswith("trained from scratch &"):
            v = [[100 * x["eps_s_at_star"] for x in xscr.get(sig, [])] for sig in ("xbb", "xbs")]
            if not all(len(x) > 1 for x in v):
                raise SystemExit("FATAL: table C3, trained from scratch: fewer than two runs")
            cells = [pm_digits(float(np.mean(x)), float(np.std(x, ddof=1)), 2) for x in v]
            ln = f"trained from scratch & {cells[0]} & {cells[1]} " + "\\\\"
            done += 1
        out.append(ln)
        if ln.startswith(r"\Kcoarse{} classes &") or ln.startswith("17 classes &"):
            out.append(r"17 classes (random) & \EvRandEffXbbMean\,$\pm$\,\EvRandEffXbbSd & "
                       r"\EvRandEffXbsMean\,$\pm$\,\EvRandEffXbsSd \\")
            done += 1
    if done != 2:
        raise SystemExit("FATAL: table C3 rows for the scratch runs and the random groupings not placed")
    return "\n".join(out).replace("deviation over runs.}", "deviation over the three seeds, or over the five random "
                                   "groupings, one run each; the three runs trained from scratch spread widely at this "
                                   "working point. Sophon's selection applies only where $X\\to b\\bar b$ is a class (--).}")


def resonance_linear(tex: str, eff: dict, mean: dict, maps: dict) -> str:
    """The resonance table with two blocks below its own: the label sets' linear probe on the class token (xbx_v5), and
    on the mean particle token the label sets' and, when it is shown, the self-supervised model's; eff,
    mean {signal: {arm: [percent]}}. The rows above are the transfer classifier's, which the self-supervised model is not compared with."""
    row = lambda v, label, a: label + " & " + " & ".join(                                 # noqa: E731
        pm_digits(float(np.mean(v[s][a])), float(np.std(v[s][a], ddof=1)), 2) for s in SS.SIGNALS) + r" \\"
    head = lambda t: [r"\midrule", rf"\multicolumn{{3}}{{@{{}}l}}{{{LINEAR_PROBE} {t}}}}} \\"]     # noqa: E731
    new = [*head("class token"), *(row(eff, short(maps, a), a) for a in NESTED + (RAND,)),
           *head("mean particle token"), *(row(mean, SS.SSL_LABEL if a == SS.SSL else short(maps, a), a)
                                           for a in NESTED + (RAND, SS.SSL) if a in mean[SS.SIGNALS[0]])]
    if tex.count(r"\bottomrule") != 1:
        raise SystemExit("FATAL: the resonance table does not end in one rule")
    first = r"\midrule" + "\n" + r"\multicolumn{3}{@{}l}{\textit{Small network on the class token}} \\"
    return tex.replace(r"\midrule", first, 1).replace(r"\bottomrule", "\n".join(new + [r"\bottomrule"]))


def ssl_macros(defs: str, data: pathlib.Path, ssl: list) -> str:
    """The self-supervised model's cells of the hand-written tables C2 and C3 (its row name, the X->bb rejection at the
    decimals of its column, the mean-token accuracy), beside v2_rev38.e2more's VEffOne{Lp,Ft}<pair>Ssl."""
    ref = re.search(r"\\newcommand\{\\VRejNinetyTabBbFull\}\{(.*)\}", defs).group(1)
    rej, acc = SS.bb_rej90(data, ssl), [100 * SS.pooled_accuracy(data)[m] for m in ssl]
    v = {"VSslName": SS.SSL_LABEL,
         "VRejNinetyTabBbSsl": pm_digits(float(np.mean(rej)), float(np.std(rej, ddof=1)), _decimals(ref)),
         "EvPoolAccSslPct": f"{np.mean(acc):.1f}"}
    return "".join(rf"\newcommand{{\{k}}}{{{x}}}" + "\n" for k, x in v.items())


TABLE4_CAPTION = (r"Jet-mass resolution and median response of the estimated mass over the generator-level mass, on "
                  r"JetClass-II test jets with a generator-level match; mean $\pm$ standard deviation over the three seeds, or "
                  r"over the two runs of each model with mass regression.")
INPUTS_CAPTION = (r"The per-particle inputs, with a bullet where the top-tagging or quark--gluon data provide an input "
                  r"and a dash where they lack it: momenta and their logarithms, distances $\Delta\eta$, $\Delta\phi$ "
                  r"and $\Delta R$ from the jet axis, charge and particle type, and the transverse and longitudinal "
                  r"displacements $d_0$, $d_z$ of a track with their uncertainties.")
def load_ovo() -> dict:
    doc = json.loads((REPO / "experiments/FIGS/data/v2/stats/table_e1_ovo.json").read_text())
    return {r["row"]: r for r in doc["rows"]}


PUBLISHED_CAPTION = (r"Published models beside ours on JetClass, top tagging and quark--gluon discrimination, as each "
                     r"paper reports them. Ours are the mean $\pm$ standard deviation over three runs, with as many decimals as the most "
                     r"precise published value of the column. AUC on "
                     r"JetClass averages over pairs of classes, as published; with equal class counts it equals the "
                     r"average over classes against the rest. The quark--gluon rows that use particle types are each paper's variant with five types (charged and neutral hadrons, photons, electrons, muons), the types of our inputs (table~\ref{tab:inputs}). The row ``188 "
                     r"classes, kinematic inputs only'' is a single run; a dash marks a value the paper does not report.")
GROUPS_CAPTION = (r"Probes asked only for the group of the 17-class label set to which a jet belongs, on the frozen "
                  r"features of each model; mean $\pm$ standard deviation over runs.")
MLP_CAPTION = (r"MLP probes on the frozen features, on JetClass-II, the benchmarks and pairs of JetClass-II classes; "
               r"mean $\pm$ standard deviation over runs.")


if __name__ == "__main__":
    sys.exit(main())
