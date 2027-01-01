"""The tables of the appendix, one look for all of them: a row for each pretraining, a column for each test, every entry the
mean +- SD over the runs. The rows always stand in the order of ROWS; a model with generator matching, and a self-supervised
cell whose runs still train, print "awaited" until all their runs are pulled; a dash means that the test was not made, and
the caption says why. The build stops when any other entry has no value.

  tables(V, ...) -> {file: tex}; macros(V, S) -> the numbers the appendix text quotes, after the checks of its statements."""
from __future__ import annotations

import json
import pathlib

import numpy as np

import flav_third as FT
import gen_third as GEN
import v2_readouts as RO
import v2_ssl as SS
import v2_text as VT
import xbx_data as XD

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA = REPO / "experiments/FIGS/data/v2"
AWAITED = rf"\textit{{\textcolor{{gray}}{{{GEN.AWAITED}}}}}"
NONE = "--"
BASE, SSL, MATCH = "BASE", SS.SSL, tuple(GEN.RUNS)
FLAV = (("FLAV_F0", r"\quad in one label", "flavf0"), ("FLAV_F1R", r"\quad split at random", "flavf1r"), ("FLAV_F1", r"\quad split by $b$ quarks", "flavf1"))
NAME = {"L188": r"\Kfull{} classes", "L188_GEN": r"\Kfull{} classes + matching", "L162": r"\Kres{} classes", "R42_Q1": r"\Kmid{} classes",
        "R16_Q1": r"\Kcoarse{} classes", "R16_Q1_GEN": r"\Kcoarse{} classes + matching", "RAND": r"\Kcoarse{} classes (random)",
        **{a: n for a, n, _ in FLAV}, SSL: "self-supervised"}
STEM = {"L188": "188", "L162": "162", "R42_Q1": "43", "R16_Q1": "17", "RAND": "random", SSL: "ssl", **{a: s for a, _, s in FLAV}}
LABELS = ("L188", "L188_GEN", "L162", "R42_Q1", "R16_Q1", "R16_Q1_GEN", "RAND")
ROWS = (*LABELS, SSL)                                  # and the network without pretraining
FLAV_HEAD = r"\Kcoarse{} classes, four-quark decays & "
INIT = GEN.UNTRAINED
# the supplement's words for what reads a network
CLASS, MEAN, ATTN, TUNED = "linear probe, class token", "linear probe, mean particle token", "attentive probe", "fine-tuned"
SMALL = "small network, {}"
MERGED = ("merged_accuracy/mean_token__{}.json", lambda d: d["188 classes"] / 100)      # the mean token's probe of the label models
SIZES = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)


def _json(rel: str) -> dict:
    return json.loads((DATA / rel).read_text())


def pm(v: list, places: int) -> str:
    """mean +- SD; places -1: whole numbers with a comma for thousands."""
    if len(v) < 2:
        raise SystemExit(f"FATAL: app_tables: {v}: fewer than two runs")
    m, s = float(np.mean(v)), float(np.std(v, ddof=1))
    return RO.big_cell(m, s) if places < 0 else rf"{m:.{places}f}\,$\pm$\,{s:.{places}f}"


class Values:
    """{model: its runs} and, for each test, a function of the model -> its runs' values or None."""

    def __init__(self, got: dict):
        self.R, self.per = got["R"], got["summary"][3]
        runs = self.R._pooled(got["summary"][4])
        third = FT.third(REPO, DATA)
        self.ssl = SS.shown(REPO, DATA)
        self.runs = {**{a: list(runs[a]) for a in ("L188", "L162", "R42_Q1", "R16_Q1", "RAND", "L162_MASS", "R16_Q1_MASS")},
                     **{a: [*runs[a], *third.get(a, [])] for a, *_ in FLAV}, SSL: self.ssl, **GEN.RUNS}
        self.own = SS.ssl_ft(self.R, DATA) if self.ssl else {}
        self.printed: dict = {}                       # {(quantity, readout, labeled jets, model): its runs' values}, for the supplement

    def named(self, get, quantity: str, readout: str, n="", last: str = "INIT"):
        """get, and every value it gives goes into the supplement under this name; last: the supplement's name of BASE."""
        def both(a):
            v = get(a)
            if v is not None:
                self.printed[quantity, readout, n, last if a == BASE else a] = list(v)
            return v
        return both

    def file(self, readout: str, where: dict | None = None, share: bool = True):
        """One file a run (gen_third.FILES); where: {model: (file of a run, its value)} for the models stored elsewhere."""
        def get(a):
            if a in MATCH:
                return GEN.runs_of(DATA, a, readout)
            rel, value = {**dict.fromkeys(self.runs, GEN.FILES[readout]), **(where or {})}.get(a, (None, None))
            if rel is None:
                return None
            names = {BASE: INIT}.get(a) or self.runs[a]
            return [(100 if share else 1) * value(_json(rel.format(m))) for m in names]
        return get

    def rejection(self, pair: str, w: str):
        sets = RO.big_sets(DATA, GEN.RATE[pair], w, self.ssl)
        key = {"L188": "Full", "L162": "Res", "R42_Q1": "Mid", "R16_Q1": "Coarse", "RAND": "Rand", "FLAV_F0": "FlavZero", "FLAV_F1R": "FlavOneR",
               "FLAV_F1": "FlavOne", SSL: "Ssl", BASE: "Scratch" if w == "Ft" else "Init"}
        return lambda a: GEN.rejection(DATA, a, pair, RO.BIG[w]) if a in MATCH else (sets.get(key[a]) or {}).get("rejection")

    def tuned(self, key: str, met: str = "accuracy"):
        """Fine-tuned on the largest sample of a task, or trained from scratch on it (BASE)."""
        R, n = self.R, {k: n for k, n, *_ in self.R.SUMMARY_PANELS}[key]
        scale = 100 if met == "accuracy" else 1

        def get(a):
            if a in MATCH:
                cells = GEN.fine_tuned(DATA, a, key)
                return cells and [scale * c[met] for c in cells]
            if a == BASE:
                return [scale * x for x in R.summary_scratch(self.per, key, n, met)]
            return [scale * R._ft(self.own if a == SSL else self.per, key, m, n, met) for m in self.runs[a]]
        return get

    def angle(self, token: str, what: str = "accuracy"):
        """None for the network with random weights while its new files are awaited (gen_third.UNTRAINED_BN)."""
        sets = {k: s for k, s in _json("bb_angle/summary.json")[token]["sets"].items() if k != "untrained" or GEN.UNTRAINED_BN}
        key = {**STEM, BASE: "untrained", "L162_MASS": "162mass", "R16_Q1_MASS": "17mass"}
        return lambda a: GEN.angle(DATA, a, token, what) if a in MATCH else [100 * x for x in sets[key[a]][what]] if key[a] in sets else None

    def mass(self, a):
        """The jet mass from the mean particle token (figure 4(b)'s files); None while they are not pulled."""
        ps = [DATA / f"mass_meantoken/{m}.json" for m in {BASE: INIT}.get(a) or self.runs[a]]
        if not all(p.exists() for p in ps):
            return None
        return [100 * json.loads(p.read_text())["estimators"]["mlp"]["all"]["inclusive"]["resolution"] for p in ps]


def body(rows: tuple, cols: list, base: str = "", dash: tuple = (), late: tuple = ()) -> list:
    """The rows of a table. cols: [(f(model) -> runs or None, decimals)]; base: the name of the last row; dash: {(model, column)}
    of tests that were not made; late: those whose runs still train."""
    out = []
    for a in (*rows, *([BASE] if base else [])):
        cells = []
        for k, (get, places) in enumerate(cols):
            v = None if (a, k) in dash or (a, k) in late else get(a)
            if v is None and a not in MATCH and (a, k) not in dash and (a, k) not in late:
                raise SystemExit(f"FATAL: app_tables: no value for {a} in column {k + 1}")
            cells.append(pm(v, places) if v is not None else NONE if (a, k) in dash else AWAITED)
        if a == FLAV[0][0]:
            out.append(rf"\addlinespace \multicolumn{{{1 + len(cols)}}}{{@{{}}l}}{{\Kcoarse{{}} classes, decays to four quarks}} \\")
        if a == SSL:
            out.append(r"\addlinespace")
        out.append(f"{NAME.get(a, base)} & " + " & ".join(cells) + r" \\")
    return out


def table(caption: str, label: str, spec: str, head: list, rows: list, sep: float = 4) -> str:
    return "\n".join((r"\begin{table}\centering", rf"\caption{{{caption}}}\label{{{label}}}", rf"\fontsize{{9}}{{11}}\selectfont\setlength{{\tabcolsep}}{{{sep}pt}}",
                      r"\begin{adjustbox}{max width=\linewidth}", rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule", *head, r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""))


# sentences that several captions share
SETS = r"The rows show the pretraining on JetClass-II with the label sets of table~\ref{tab:models}."
SAME = r"All values are given as the mean $\pm$ one standard deviation over \CapRunsRandom."
ALL = r"\CapAwaited"


def readouts(V: Values) -> str:
    """The frozen networks with three inputs to the classifier, and fine-tuned, on JetClass-II and JetClass."""
    init = lambda part: ("linprobe/fits_v5/{}.json", lambda d: d["cells"]["init_bn"][part]["1000000"]["accuracy"])      # noqa: E731
    attn = lambda a: GEN.runs_of(DATA, a, "attn") if a in MATCH else [100 * SS.attn_accuracy(DATA)[m] for m in (      # noqa: E731
        V.R.INIT_BN_MODELS if a == BASE else V.runs[a])]
    cols = [(V.named(get, f"{data} accuracy (%)", how, 1_000_000, "SCRATCH" if how == TUNED else "INIT"), 1) for get, data, how in (
        (V.file("lin", {BASE: init("jc2bal")}), "JetClass-II", CLASS), (V.file("mean", {a: MERGED for a in LABELS if a not in MATCH}), "JetClass-II", MEAN),
        (attn, "JetClass-II", ATTN), (V.tuned("jc2"), "JetClass-II", TUNED), (V.file("lin_jc1", {BASE: init("jc1")}), "JetClass", CLASS),
        (V.file("mean_jc1"), "JetClass", MEAN), (V.tuned("jc1"), "JetClass", TUNED))]
    dash = {(SSL, 0), (SSL, 4), (BASE, 1), (BASE, 5)}
    head = [r" & \multicolumn{4}{c}{JetClass-II, \Kfull{} classes} & \multicolumn{3}{c}{JetClass, 10 classes} \\", r"\cmidrule(lr){2-5}\cmidrule(l){6-8}",
            r" & class & mean & attentive & fine- & class & mean & fine- \\", r"Pretraining & token & token & probe & tuned & token & token & tuned \\"]
    cap = (r"Accuracy (\%) for different inputs to the classifier and after fine-tuning. The frozen networks are evaluated with a linear classifier on the class token or on the mean of the particle "
           r"tokens (mean token) and with the attentive probe, which uses all particle tokens. " + SETS +
           r" The self-supervised model has no trained class token, and the mean token of the network with random weights was not evaluated. In the last row, the frozen network has random weights "
           r"and the other one is trained from scratch. Higher values are better. " + SAME + ALL)
    return table(cap, "tab:readouts", "lccccccc", head, body(ROWS, cols, "no pretraining", dash))


# the supplement's names of the pairs of jet types
PAIR = {"bb_vs_cc": "X->bb vs X->cc", "qcd_b_vs_light": "QCD b vs light", "bbqq_vs_ccqq": "X->bbqq vs X->ccqq", "qcd_c_vs_light": "QCD c vs light",
        "gg_vs_qq": "X->gg vs X->qq", "bb_vs_bbbb": "X->bb vs X->bbbb"}


def pair_table(V: Values, pair: str) -> str:
    """One pair of jet types for every model: rejection at 90% signal efficiency, signal efficiency at 1% background."""
    stem = GEN.RATE[pair]
    low = lambda w: V.file(f"big_{stem}_{w}")                                                                    # noqa: E731

    def base(get, names):
        return lambda a: [100 * _json(names[0].format(m))["curves"][stem][GEN.LOW] for m in names[1]] if a == BASE else get(a)
    frozen = base(low("attn"), ("curves_v2/large_attentive/{}.json", V.R.INIT_BN_MODELS))
    tuned = base(low("ft"), ("curves_v2/large_ft/{}.json", [f"scratch-s{k}" for k in (1, 2, 3)]))
    last = lambda how: "SCRATCH" if how == TUNED else "INIT"      # noqa: E731
    cols = [(V.named(V.rejection(pair, w), f"{PAIR[stem]}, background rejection at 90% signal efficiency", how, 1_000_000, last(how)), -1)
            for w, how in (("Lin", CLASS), ("Attn", ATTN), ("Ft", TUNED))]
    cols += [(V.named(get, f"{PAIR[stem]}, signal efficiency at 1% background (%)", how, 1_000_000, last(how)), 1) for get, how in ((frozen, ATTN), (tuned, TUNED))]
    signal, background, words = {"charm": ("bottom", "charm", r"The signal is the decay $X\to b\bar b$ of a heavy resonance $X$, and the background is the decay $X\to c\bar c$."),
                                 "light": ("signal", "background", r"The signal consists of QCD jets with at least one $b$ quark, and the background consists of light QCD jets, which contain no $b$, "
                                           r"$c$, or $s$ quark.")}[pair]
    title = {"charm": r"Separation of $X\to b\bar b$ and $X\to c\bar c$ for the pretrained models", "light": r"Separation of QCD jets with bottom quarks from light QCD jets for the pretrained models"}[pair]
    head = [rf" & \multicolumn{{3}}{{c}}{{{background.capitalize()} rejection at 90\% {signal} efficiency}} & \multicolumn{{2}}{{c}}{{{signal.capitalize()} efficiency (\%) at 1\% {background}}} \\",
            r"\cmidrule(lr){2-4}\cmidrule(l){5-6}", r"Pretraining & linear probe & attentive probe & fine-tuned & attentive probe & fine-tuned \\"]
    cap = (rf"{title}. {words} The jets are selected with the discriminant of equation~\eqref{{eq:discriminant}}, which is computed from the predicted probabilities for the \Kfull{{}} classes of "
           rf"JetClass-II. The linear probe uses the class token of the frozen network and the attentive probe its particle tokens. The {background} rejection is the inverse of the fraction of {background} jets that "
           rf"are selected at a {signal} efficiency of 90\%, and the two columns on the right give the {signal} efficiency for which this fraction is 1\%. Higher values are better. " + SETS +
           r" The self-supervised model has no trained class token. In the last row, the frozen network has random weights and the other one is trained from scratch. " + SAME + ALL)
    return table(cap, f"tab:{pair}", "lccccc", head, body((*LABELS, *(a for a, *_ in FLAV), SSL), cols, "no pretraining", {(SSL, 0)}))


OTHER = (("bbqq_vs_ccqq", r"$bbqq$", r"$ccqq$"), ("qcd_c_vs_light", r"QCD with $c$", "light QCD"), ("gg_vs_qq", r"$gg$", r"$qq$"),
         ("bb_vs_bbbb", r"$bb$", r"$bbbb$"))


def other_pairs(V: Values) -> str:
    """Further pairs of jet types (OTHER), attentive probe, signal efficiency at 1% background."""
    def get(pair):
        g = V.file(f"low_{pair}_attn")
        return lambda a: [100 * _json(f"curves_v2/pairs188_attn/{m}.json")["curves"][pair][GEN.LOW] for m in V.R.INIT_BN_MODELS] if a == BASE else g(a)
    head = ["Signal & " + " & ".join(s for _, s, _ in OTHER) + r" \\", "Background & " + " & ".join(b for *_, b in OTHER) + r" \\"]
    cap = (r"Signal efficiency (\%) at a background efficiency of 1\% for further pairs of classes. The frozen networks are evaluated with an attentive probe for the \Kfull{} classes, and the jets are "
           r"selected with the discriminant of equation~\eqref{eq:discriminant}. Signal and background are labeled by the decay products of a heavy resonance $X$, where $q$ denotes an up or down quark and $g$ a "
           r"gluon. QCD jets with $c$ contain at least one charm quark and no bottom quark, and light QCD jets contain no $b$, $c$, or $s$ quark. Higher values are better. " + SETS + " " + SAME + ALL)
    return table(cap, "tab:otherpairs", "lcccc", head, body(ROWS, [
        (V.named(get(p), f"{PAIR[p]}, signal efficiency at 1% background (%)", ATTN, 1_000_000), 1) for p, *_ in OTHER], "random weights"))


DATASET = {"jc2": "JetClass-II", "jc1": "JetClass", "top": "top tagging", "qg": "quark-gluon"}
METRIC = {"accuracy": "accuracy (%)", "r30": "rejection at 30% signal efficiency", "r50": "rejection at 50% signal efficiency", "auc": "AUC"}


def datasets(V: Values) -> str:
    """Every label set fine-tuned on the four datasets."""
    size = {k: n for k, n, *_ in V.R.SUMMARY_PANELS}
    cols = [(V.named(V.tuned(k, met), f"{DATASET[k]} {METRIC[met]}", TUNED, size[k], "SCRATCH"), places) for k, met, places in (
        ("jc2", "accuracy", 2), ("jc1", "accuracy", 2), ("top", "accuracy", 2), ("top", "r30", -1), ("qg", "accuracy", 2), ("qg", "r30", 1))]
    head = [r" & JetClass-II & JetClass & \multicolumn{2}{c}{Top quark tagging} & \multicolumn{2}{c}{Quark--gluon} \\", r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
            r"Pretraining & Accuracy (\%) & Accuracy (\%) & Accuracy (\%) & Rejection & Accuracy (\%) & Rejection \\"]
    cap = (r"Performance of the pretrained models after fine-tuning on \VProbeNTrain{} labeled jets of JetClass-II, \FtSizeESix{} jets of JetClass, and the full training samples of the two benchmarks. The accuracy "
           r"is the fraction of correctly classified jets for the \Kfull{} classes of JetClass-II, the ten classes of JetClass, and the two classes of each benchmark. The rejection is the inverse of the background "
           r"efficiency at a signal efficiency of 30\%, where the signal consists of top quark jets or of quark jets. Higher values are better. " + SETS + " " + SAME + ALL)
    return table(cap, "tab:datasets", "lcccccc", head, body(ROWS, cols, "trained from scratch"), 3)


def unnamed(V: Values) -> str:
    """The opening angle and the jet mass of section 6 for every label set."""
    angle = "opening angle of X->bb, jets in the correct interval (%)"
    cols = [(V.named(get, q, SMALL.format(token)), 1) for get, q, token in (
        (V.angle("class"), angle, "class token"), (V.angle("pooled"), angle, "mean particle token"),
        (V.angle("pooled", "within_one_bin"), "opening angle of X->bb, jets within one interval (%)", "mean particle token"),
        (V.mass, "jet mass resolution, equal numbers of jets per class (%)", "mean particle token"))]
    wait = GEN.untrained_late(DATA)
    late = {(BASE, k) for k, r in enumerate(("angle", "angle", "angle", "mass")) if r in wait}
    head = [r" & \multicolumn{3}{c}{Opening angle of $X\to b\bar b$} & Jet mass \\", r"\cmidrule(lr){2-4}", r" & \multicolumn{2}{c}{accuracy} & within one interval & resolution \\",
            r"\cmidrule(lr){2-3}", r"Pretraining & class token & mean token & mean token & mean token \\"]
    cap = (r"Opening angle in $X\to b\bar b$ decays and jet mass predicted from frozen networks, in percent. For the opening angle, a small network is trained to predict one of ten intervals from the class token or from "
           r"the mean of the particle tokens (mean token). The first two columns give the fraction of jets assigned to the correct interval, and the third column also includes the two neighboring intervals. The last "
           r"column gives the resolution of the jet mass (equation~\eqref{eq:resolution}) for equal numbers of jets from the \Kfull{} classes, for which the soft-drop mass alone has a resolution of \VTaSoftDrop\%. "
           r"Lower values are better for the resolution and higher values for all other columns. " + SETS + r" The self-supervised model has no trained class token. " + SAME + r"\CapAwaitedUnnamed")
    return table(cap, "tab:unnamed", "lcccc", head, body(ROWS, cols, "random weights", {(SSL, 0)}, late))


def sizes(V: Values, S) -> str:
    """Fine-tuned accuracy at every number of labeled jets (S: v2_sizes.Sizes)."""
    out, rows = [], ("L188", "L188_GEN", "L162", "R42_Q1", "R16_Q1", "R16_Q1_GEN", SSL)
    for t, key, title in (("jc2b", "jc2", r"JetClass-II, \Kfull{} classes"), ("jc1", "jc1", "JetClass, 10 classes")):
        ns = S.sizes(t)

        def col(n):
            def get(a):
                if a in MATCH:
                    cells = GEN.fine_tuned(DATA, a, key, n)
                    return cells and [100 * c["accuracy"] for c in cells]
                v = [100 * r["accuracy"] for r in S.records(t, n, {BASE: "SCRATCH", SSL: SS.SSL}.get(a, a)).values()]
                return v if len(v) == 3 else None
            return get
        late = {(SSL, k) for k, n in enumerate(ns) if (t, n) in S.B.SSL_NOT_READ}
        out += [r"\midrule" if out else "", rf"\multicolumn{{{1 + len(ns)}}}{{@{{}}l}}{{\textit{{{title}}}}} \\", *body(rows, [
            (V.named(col(n), f"{DATASET[key]} accuracy (%)", TUNED, n, "SCRATCH"), 1) for n in ns], "trained from scratch", (), late)]
    head = [r" & \multicolumn{7}{c}{Number of labeled jets} \\", r"\cmidrule(l){2-8}", "Pretraining & " + " & ".join(f"{n:,}".replace(",", "{,}") for n in ns) + r" \\"]
    cap = (r"Accuracy (\%) after fine-tuning for different numbers of labeled jets. In the last row of each block, the network is trained from scratch on the same jets. Because some classes of JetClass-II contain "
           r"fewer jets, its samples of \VSzShortN{} and \FtSizeESix{} jets consist of only \VSzJcTwoShortJets{} and \VProbeNTrain{} jets. " + SETS + r" "
           r"Higher values are better. All values are given as the mean $\pm$ one standard deviation over \CapRuns.\CapAwaitedSizes")
    return table(cap, "tab:sizes", "lccccccc", head, [x for x in out if x], 3)


def resonances(V: Values) -> str:
    """X->bb and X->bs against QCD jets: class token and mean particle token, and the network trained from scratch."""
    mem = {a: V.runs[a] for a in LABELS if a not in MATCH}

    def pooled(sig):
        eff = RO.meantoken_eff(DATA, mem, sig)
        linear = lambda m: 100 * json.loads((XD.path(DATA, "meantoken/xbx") / sig / f"{m}.json").read_text())["signals"][sig]["linear"]["eps_s_at_star"]      # noqa: E731
        init = None if sig in GEN.untrained_late(DATA) else [linear(m) for m in INIT]
        return lambda a: GEN.runs_of(DATA, a, sig) if a in MATCH else SS.resonance(DATA, V.ssl, sig) if a == SSL else init if a == BASE else eff[a]
    name = {s: f"X->{s[1:]} resonance, signal efficiency at 1% QCD (%)" for s in ("xbb", "xbs")}
    cols = [x for sig in ("xbb", "xbs") for x in ((V.named(V.file(f"{sig}_class"), name[sig], SMALL.format("class token")), 1), (V.named(pooled(sig), name[sig], MEAN), 1))]
    alone = lambda sig: lambda a: [100 * _json(f"{XD.path(DATA, 'xbx_scratch').relative_to(DATA)}/{sig}/s{k}.json")["eps_s_at_star"] for k in (1, 2, 3)]      # noqa: E731
    scratch = [pm(V.named(alone(sig), name[sig], "whole network", "", "SCRATCH")(BASE), 1) for sig in ("xbb", "xbs")]
    head = [r" & \multicolumn{2}{c}{$X\to b\bar b$} & \multicolumn{2}{c}{$X\to bs$} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r"Pretraining & class token & mean token & class token & mean token \\"]
    cap = (r"Signal efficiency (\%) for two decays of a heavy resonance $X$ at a background efficiency of \VXbxEpsB\% for QCD jets. All jets have a soft-drop mass between \XbxWindowLo{} and \XbxWindowHi~GeV. The "
           r"pretrained networks are frozen and are evaluated with a small network on the class token or with a linear classifier on the mean of the particle tokens (mean token), so that the two columns for each "
           r"decay also differ in the classifier. The network in the last row is trained from scratch on the same jets. Higher values are better. "
           + SETS + r" The self-supervised model has no trained class token, and that of the network with random weights was not evaluated. " + SAME + r"\CapAwaitedResonance")
    rows = body(ROWS, cols, "random weights", {(SSL, 0), (SSL, 2), (BASE, 0), (BASE, 2)},
                {(BASE, k) for k, r in ((1, "xbb"), (3, "xbs")) if r in GEN.untrained_late(DATA)})
    return table(cap, "tab:resonance", "lcccc", head, [*rows, r"\addlinespace",
                                                     rf"trained from scratch & \multicolumn{{2}}{{c}}{{{scratch[0]}}} & \multicolumn{{2}}{{c}}{{{scratch[1]}}} \\"], 7)


def mass_target(V: Values) -> str:
    """The models with and without the mass target in every test made with them: tests as rows (two runs with the target)."""
    arms = ("L162", "L162_MASS", "R16_Q1", "R16_Q1_MASS")
    one, rate = "signal efficiency at 1% background (%)", "signal efficiency at 1% QCD (%)"
    res = lambda est: lambda a: [100 * _json(f"head/atlas_res_v3/{m}.json")["estimators"][est]["all"]["inclusive"]["resolution"] for m in V.runs[a]]      # noqa: E731
    acc = SS.attn_accuracy(DATA)

    def line(get, places, *name, without=()):
        get = V.named(get, *name)
        return [NONE if a in without else pm(get(a), places) for a in arms]
    mass, token, top, qg = "jet mass resolution, natural proportions (%)", SMALL.format("class token"), *(n for k, n, *_ in V.R.SUMMARY_PANELS if k in ("top", "qg"))
    rows = [(r"Resolution of the jet mass (\%), lower is better", None),
            (r"mass output of the network", line(res("regressed"), 1, mass, "mass output of the network", without=("L162", "R16_Q1"))),
            (r"small network on the class token", line(res("mlp"), 1, mass, token)),
            (r"Accuracy for the opening angle of $X\to b\bar b$ (\%)", None),
            (r"small network on the class token", line(V.angle("class"), 1, "opening angle of X->bb, jets in the correct interval (%)", token)),
            (r"Accuracy on the \Kfull{} classes of JetClass-II (\%)", None),
            (r"frozen, attentive probe", line(lambda a: [100 * acc[m] for m in V.runs[a]], 2, "JetClass-II accuracy (%)", ATTN, 1_000_000)),
            (r"fine-tuned", line(V.tuned("jc2"), 2, "JetClass-II accuracy (%)", TUNED, 1_000_000)),
            (r"Accuracy on the ten classes of JetClass (\%)", None), (r"fine-tuned", line(V.tuned("jc1"), 2, "JetClass accuracy (%)", TUNED, 1_000_000)),
            (r"Bottom efficiency at a charm efficiency of 1\% (\%)", None),
            (r"frozen, attentive probe", line(V.file("low_bb_vs_cc_attn"), 1, f"{PAIR['bb_vs_cc']}, {one}", ATTN, 1_000_000)),
            (r"fine-tuned", line(V.file("low_bb_vs_cc_ft"), 1, f"{PAIR['bb_vs_cc']}, {one}", TUNED, 1_000_000)),
            (r"Signal efficiency at a background efficiency of \VXbxEpsB\% for QCD jets (\%)", None),
            (r"$X\to b\bar b$, small network on the class token", line(V.file("xbb_class"), 1, f"X->bb resonance, {rate}", token)),
            (r"$X\to bs$, small network on the class token", line(V.file("xbs_class"), 1, f"X->bs resonance, {rate}", token)),
            (r"Background rejection at a signal efficiency of 30\%, fine-tuned", None),
            (r"top quark tagging", line(V.tuned("top", "r30"), -1, f"{DATASET['top']} {METRIC['r30']}", TUNED, top)),
            (r"quark--gluon discrimination", line(V.tuned("qg", "r30"), 1, f"{DATASET['qg']} {METRIC['r30']}", TUNED, qg))]
    tex = [rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{n}}}}} \\" if c is None else rf"\quad {n} & " + " & ".join(c) + r" \\" for n, c in rows]
    tex = [x if i == 0 or not x.startswith(r"\multicolumn") else r"\addlinespace " + x for i, x in enumerate(tex)]
    head = [r" & \multicolumn{2}{c}{\Kres{} classes} & \multicolumn{2}{c}{\Kcoarse{} classes} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
            r" & labels only & + mass regression & labels only & + mass regression \\"]
    cap = (r"Comparison of models pretrained on the same label set with and without the auxiliary mass regression of equation~\eqref{eq:mass}. Higher values are better except for the "
           r"resolution (equation~\eqref{eq:resolution}). For comparison, the soft-drop mass has a resolution of \VResSoftDrop\% on the same test jets, which are sampled in the natural "
           r"proportions of JetClass-II. The bottom efficiencies are measured with 5{,}000 jets of each type, a smaller sample than in table~\ref{tab:charm}. The set with \Kres{} classes combines all QCD jets, and the set with \Kcoarse{} classes also does not distinguish quark flavors. All values are given as the mean $\pm$ one standard "
           r"deviation over \VRunsWord{} runs without and \VMassRunsWord{} runs with mass regression. A dash indicates that the model has no mass output.")
    return table(cap, "tab:masstarget", "lcccc", head, tex)


def fresh(V: Values) -> str:
    """Fine-tuning from the stored and from new class-attention layers: one run each on JetClass-II, three on JetClass."""
    small, big = _json("fresh_cls/points_small.json")["sizes"], _json("fresh_cls/points.json")["models"]
    at = lambda m, k: [*(100 * small[n][m][k] for n in ("N1000", "N10000")), 100 * big[m][k]["accuracy"]]      # noqa: E731
    got = {(m, k): at(m, k) for m in ("mtx-l188-s1", "mtx-r16q1-s1") for k in ("stored", "fresh")}
    rows = [rf"JetClass-II & {n} & one & " + " & ".join(f"{got[m, k][i]:.1f}" for m in ("mtx-l188-s1", "mtx-r16q1-s1") for k in ("stored", "fresh")) + r" \\"
            for i, n in enumerate((r"1{,}000", r"10{,}000", r"\VProbeNTrain{}"))]
    rows += [r"JetClass & \FtSizeESix{} & \VRunsWord{} & " + rf"{NONE} & {NONE} & \VFreshJcStored{{}} & \VFreshJcFresh{{}} \\"]
    head = [r" & & & \multicolumn{2}{c}{\Kfull{} classes} & \multicolumn{2}{c}{\Kcoarse{} classes} \\", r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
            r"Dataset & Labeled jets & Runs & pretrained & reinitialized & pretrained & reinitialized \\"]
    cap = (r"Accuracy (\%) after fine-tuning with pretrained and with randomly initialized class-attention blocks. The particle-attention blocks start from their pretrained weights in all cases, whereas the "
           r"two class-attention blocks start either from their pretrained weights or from random weights. The label set used for pretraining on JetClass-II is given at the top. The values for JetClass-II are "
           r"obtained from single runs, and those for JetClass are given as the mean $\pm$ one standard deviation over \VRunsWord{} runs. A dash indicates a combination that was not trained.")
    return table(cap, "tab:fresh", "lcccccc", head, rows, 6)


# ------------------------------------------------------------------ the statements and the numbers of the appendix text
SETS5 = ("188", "162", "43", "17", "random")                 # v2_text's names of the label sets
PAIRS5 = [(a, b) for i, a in enumerate(SETS5) for b in SETS5[i + 1:]]
# (measure, a, b, True: a significantly above b | None: no significant difference), as v2_text.CLAIMS
CLAIMS = [*(("light_ft", a, b, None) for a, b in (("17", "ssl"), ("17", "scratch"), ("ssl", "scratch"))), ("light_ft", "188", "17", True), ("light_ft", "188", "162", True),
          *(("angle_distance", a, "ssl", None) for a in SETS5),
          *((t, a, b, None) for t in ("top", "qg") for a, b in PAIRS5), *(("bbqq_vs_ccqq", a, "ssl", True) for a in ("188", "17")),
          *((f"{s}_mean", a, b, None) for s in ("xbb", "xbs") for a, b in PAIRS5), *((f"{s}_mean", a, "ssl", True) for s in ("xbb", "xbs") for a in SETS5),
          *((f"{s}_class", a, "17", True) for s in ("xbb", "xbs") for a in ("188", "162", "43")),
          *((f"{s}_class", a, "scratch", True) for s in ("xbb", "xbs") for a in ("188", "162")), *((f"{s}_class", "17", "scratch", None) for s in ("xbb", "xbs")),
          *(("mass", a, b, None) for a, b in PAIRS5),
          *(("sizes", f"188 N{n}", f"162 N{n}", None) for n in SIZES), *(("sizes", f"188 N{n}", f"43 N{n}", True) for n in SIZES)]


def _variance(e: float, n_s: int, n_b: int, eps_b, eps_s) -> float:
    """The test sample's variance (points squared) of a signal efficiency e at 1% background: the signal jets and, through the
    slope of the curve (eps_b, eps_s) there, the background jets that set the threshold (equation eq:resonancevariance)."""
    b, s = np.asarray(eps_b, float), np.asarray(eps_s, float)
    i = int(np.argmin(abs(b - 0.01)))
    lo, hi = max(i - 2, 0), min(i + 2, len(b) - 1)
    return 1e4 * (e * (1 - e) / n_s + ((s[hi] - s[lo]) / (b[hi] - b[lo])) ** 2 * 0.01 * 0.99 / n_b)


def measures(S) -> dict:
    """v2_text.measures and what only the appendix compares: the further pairs, the resonances from scratch, the sample sizes."""
    m = VT.measures(DATA)
    for pair, *_ in OTHER:
        values, var = {}, {}
        for k, runs in VT.MODELS.items():
            docs = [_json(f"curves_v2/pairs188_attn/{r}.json") for r in runs]
            cs = [(d["eps_grid"], d["curves"][pair]) for d in docs]
            values[k] = [100 * c[GEN.LOW] for _, c in cs]
            var[k] = float(np.mean([_variance(c[GEN.LOW], c["n_signal"], c["n_background"], *zip(*[(1 / x, e) for e, x in zip(g, c["rejection"]) if x]))
                                    for g, c in cs]))
        m[pair] = values, lambda a, b, v=var: float(np.sqrt(v[a] + v[b]))
    for s in ("xbb", "xbs"):
        values, test = m[f"{s}_class"]
        docs = [_json(f"xbx_v3/scratch/{s}/s{k}.json") for k in (1, 2, 3)]
        var = float(np.mean([_variance(d["eps_s_at_star"], d["n_s"], d["n_b"], d["curve"]["eps_b"], d["curve"]["eps_s"]) for d in docs]))
        m[f"{s}_class"] = ({**values, "scratch": [100 * d["eps_s_at_star"] for d in docs]},
                           lambda a, b, t=test, v=var: float(np.sqrt(v + t(a, a) ** 2 / 2)) if b == "scratch" else t(a, b))      # t(a, a)^2: twice a's variance
    acc = {f"{k} N{n}": [100 * x["accuracy"] for x in S.records("jc2b", n, arm).values()] for k, arm in (("188", "L188"), ("162", "L162"), ("43", "R42_Q1"))
           for n in SIZES}
    m["sizes"] = acc, lambda a, b: VT.binomial(VT.N_TEST["jc2"])(acc[a], acc[b])
    return m


def macros(V: Values, S) -> dict:
    """The numbers the appendix text quotes; the build stops when one of its statements does not hold."""
    m = measures(S)
    for name, a, b, above in CLAIMS:
        v, test = m[name]
        print(VT.hold(f"appendix, {name}, {a} - {b}", v[a], v[b], test(a, b), above))
    sets = [a for a in LABELS if a not in MATCH]
    mean = lambda get, a: float(np.mean(get(a)))                                                                  # noqa: E731
    attn = lambda a: [100 * SS.attn_accuracy(DATA)[x] for x in V.runs[a]]                                        # noqa: E731
    token = V.file("mean", {a: MERGED for a in sets})
    gap = lambda get: f"{mean(get, 'L188') - mean(get, 'R16_Q1'):.1f}"                                           # noqa: E731
    gain = {a: mean(attn, a) - mean(token, a) for a in (*sets, SSL)}
    small = _json("fresh_cls/points_small.json")["sizes"]
    big = {k: {w: v[w]["accuracy"] for w in ("stored", "fresh")} for k, v in _json("fresh_cls/points.json")["models"].items()}
    cost = lambda d, model: 100 * (d[model]["stored"] - d[model]["fresh"])                                       # noqa: E731
    full, coarse = "mtx-l188-s1", "mtx-r16q1-s1"
    naming = (attn, V.tuned("jc2"), V.tuned("jc1"), V.file("low_bb_vs_cc_attn"), V.file("low_bb_vs_cc_ft"), V.tuned("top", "r30"), V.tuned("qg", "r30"))
    facts = {"C.1: the order 188, 17, self-supervised in every column": all(mean(g, "L188") > mean(g, "R16_Q1") > (mean(g, SSL) if s else -1) for g, s in (
                 (V.file("lin"), 0), (token, 1), (attn, 1), (V.tuned("jc2"), 1), (V.file("lin_jc1"), 0), (V.file("mean_jc1"), 1), (V.tuned("jc1"), 1))),
             "C.1: the self-supervised model loses most by the mean token": gain[SSL] == max(gain.values()),
             "C.2: every label set keeps more than nine in ten bottom jets at 1% charm": all(
                 mean(V.file(f"big_bb_vs_cc_{w}"), a) > 90 for w in ("attn", "ft") for a in (*sets, *(f[0] for f in FLAV))),
             "C.6: no gain from the mass target in naming a class": all(mean(g, a + "_MASS") <= mean(g, a) for g in naming for a in ("L162", "R16_Q1")),
             "C.6: the opening angle is easier to read with the mass target": all(
                 mean(V.angle("class"), a + "_MASS") > mean(V.angle("class"), a) for a in ("L162", "R16_Q1")),
             "C.8: about a third of the accuracy at 1,000 jets, 188 classes": 0.28 < cost(small["N1000"], full) / 100 / small["N1000"][full]["stored"] < 0.38,
             "C.8: 17 classes, about one point or less": max(abs(cost(d, coarse)) for d in (small["N1000"], small["N10000"], big)) < 1.2}
    facts["C.4: the self-supervised model is lowest in every further pair"] = all(
        np.mean(m[p][0]["ssl"]) < min(np.mean(m[p][0][k]) for k in SETS5) for p, *_ in OTHER)
    if bad := [k for k, ok in facts.items() if not ok]:
        raise SystemExit(f"FATAL: app_tables: {bad}")
    light = V.rejection("light", "Ft")
    far = {k: float(np.mean(v)) for k, v in m["angle_distance"][0].items()}
    span = max(np.ptp([np.mean(m[f"{s}_mean"][0][k]) for k in SETS5]) for s in ("xbb", "xbs"))
    ratio = _json("large_pairs/sizes.json")["bb_vs_cc"]["fine-tuned"]["0.9"]["ratios"]

    def bench(key):
        """The largest share (%) of a mean rejection at 30% signal efficiency that the number of background test jets leaves open."""
        n = {c["n_background"] for by_n in V.own[key].values() for cells in by_n.values() for c in cells}
        if len(n) != 1:
            raise SystemExit(f"FATAL: app_tables: {key}: test samples with {n} background jets")
        return f"{100 * (max(mean(V.tuned(key, 'r30'), a) for a in (*sets, SSL, BASE)) / n.pop()) ** 0.5:.0f}"
    hours = r"\pending{GPU-hours of the models with matching}" if GEN.GPU_HOURS is None else \
        "The models with matching took {} hours on {}.".format(f"{GEN.GPU_HOURS[0]:,.0f}".replace(",", "{,}"), GEN.GPU_HOURS[1])
    return {"VTaGapAttn": gap(attn), "VTaGapFt": gap(V.tuned("jc2")), "VTaGapMlp": gap(V.file("mlp")), "VTaMeanGainSsl": f"{gain[SSL]:.1f}",
            "VTaMeanGainFull": f"{gain['L188']:.1f}", "VTaLightRatio": f"{mean(light, 'L188') / mean(light, 'R16_Q1'):.1f}", "VTaPairsWord": VT.WORDS[len(OTHER)],
            "VTaRatioTen": f"{ratio['188_N10000/17_N10000']['ratio']:.1f}", "VTaRatioHundred": f"{ratio['188_N100000/17_N100000']['ratio']:.1f}",
            "VTaFreshTenFull": f"{cost(small['N10000'], full):.1f}", "VTaFreshLargestFull": f"{cost(big, full):.1f}",
            "VTaTestJcTwoPts": f"{VT.binomial(VT.N_TEST['jc2'])(attn('L188'), [0]):.2f}", "VTaMeanSpan": VT.WORDS[int(np.ceil(span))],
            "VTaAngleDistSsl": f"{far['ssl']:.2f}", "VTaAngleDistLo": f"{min(far[k] for k in SETS5):.2f}", "VTaAngleDistHi": f"{max(far[k] for k in SETS5):.2f}",
            "VTaRejTop": bench("top"), "VTaRejQg": bench("qg"),
            "VTaSoftDrop": f"{_json('mass_meantoken/summary.json')['soft_drop']['resolution']:.1f}", "VTaAngleTest": f"{_json('bb_angle/summary.json')['pooled']['n_test']:,}".replace(",", "{,}"), "VTaGenHours": hours}


def tables(V: Values, S) -> dict:
    return {"table_readouts.tex": readouts(V), "table_charm.tex": pair_table(V, "charm"), "table_light.tex": pair_table(V, "light"), "table_otherpairs.tex": other_pairs(V),
            "table_datasets.tex": datasets(V), "table_unnamed.tex": unnamed(V), "table_sizes.tex": sizes(V, S), "table_resonance.tex": resonances(V),
            "table_masstarget.tex": mass_target(V), "table_fresh.tex": fresh(V)}
