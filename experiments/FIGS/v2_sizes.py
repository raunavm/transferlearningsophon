"""The half-decade fine-tuning sizes in the tables and the text (user 2026-12-13 18:40, item 6, the writing session's
side of HANDOFF SIZEFIGS): Table C7 (tab:size) at every JetClass-II and JetClass size, the rates of Table B1
(tab:rates), the numbers of section 4.5, Methods and appendix B, and the tests of their clauses.

The rule of the size figures (figstyle/v2_main.ft_size_runs): final when every new row (build_ft_budget_jobs.SIZES_NEW)
has both rates recorded (SIZES_ROW_RATE, SIZES_ROW_RATE_SCRATCH), the rows' read-out budget/sizes_metrics.json lists
nothing missing and every cell of sizes_row_cells(with_search=True) is read; the search's seed-1 cells at the row's
rate (budget/sizes_search_metrics.json) are the row's own. Otherwise FATAL, unless MLST_SIZES_PREVIEW=1: a draft, in
which a cell or a rate not read prints DRAFT_CELL, a number of the text DRAFT_MACRO, and the build prints
"DRAFT TABLE: <label>". A cell prints only when every run of its row is read, so nothing single-seed is printed. The
kept sizes (SIZES_KEPT, 10^4 and 10^6) are Table 3's one-rule cells (budget/fixed_metrics.json, mlst_results._ft);
on JetClass-II and JetClass the new 10^5 cells replace the one rule's 10^5 column."""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re

import numpy as np

import make_tables as MT
from v2_ssl import SSL      # the self-supervised model, from its own read-out (Sizes.ssl)

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA = REPO / "experiments/FIGS/data/v2"
SIZES_METRICS = DATA / "budget" / "sizes_metrics.json"
SIZES_SEARCH_METRICS = DATA / "budget" / "sizes_search_metrics.json"
PROBE_SCALING = DATA / "probe_scaling"
JC2BAL = DATA / "jc2bal"
PREVIEW_ENV = "MLST_SIZES_PREVIEW"
FT_ROOT = "/data/results/ft_v2/"
# (builder task, the build's fine-tuning key, macro word)
TASKS = (("jc2b", "jc2", "JcTwo"), ("jc1", "jc1", "JcOne"))
NETS = {"l188": "L188", "l162": "L162", "r42q1": "R42_Q1", "r16q1": "R16_Q1"}   # the mass-regression models: Fig. E3
MASS_NETS = {"l162mass": "L162_MASS", "r16q1mass": "R16_Q1_MASS"}   # read for claims_report only (tab:size omits them)
SCRATCH = "trained from scratch"      # the row of tab:size (mlst_v2_tables.appendix_tables)
DRAFT_CELL = r"\pending{--}"
DRAFT_MACRO = r"\pending{draft}"
SIGMA = 3.0                           # the meaning of "significant" (STYLE section 4)
SHORT_N = 300_000                     # the class-balanced JetClass-II set whose count appendix B and tab:size state (B6)


def builder():
    spec = importlib.util.spec_from_file_location("build_ft_budget_jobs", REPO / "scripts" / "build_ft_budget_jobs.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    return b


def preview() -> bool:
    return os.environ.get(PREVIEW_ENV) == "1"


def power(n) -> str:
    """10^3 or 3 x 10^5, as mlst_results._power prints a size."""
    m, e = f"{float(n):e}".split("e")
    m = float(m)
    return rf"\ensuremath{{10^{{{int(e)}}}}}" if m == 1 else rf"\ensuremath{{{m:g}\times10^{{{int(e)}}}}}"


def _readout(path: pathlib.Path) -> tuple:
    """({key under /data/results/ft_v2/: record}, its missing list) of a budget_metrics.py read-out, or ({}, None)."""
    if not path.exists():
        return {}, None
    doc = json.loads(path.read_text())
    return {f"{pathlib.PurePosixPath(doc['root']).name}/{k}": v for k, v in doc["cells"].items()}, doc["missing"]


def new_cells(B) -> tuple:
    """({(task, n): {label set or "SCRATCH": {run: record}}}, final): every cell of the new rows that is read, checked
    to have run at its row's recorded rate and schedule. FATAL unless final or a preview."""
    rows, missing = _readout(SIZES_METRICS)
    search, _ = _readout(SIZES_SEARCH_METRICS)
    have = {**search, **rows}
    want = B.sizes_row_cells(with_search=True)
    unsettled = [(t, n, k) for t, *_ in TASKS for n in B.SIZES_NEW[t] for k in ("pre", "scratch")
                 if B.sizes_row_rate(t, n, k) is None]
    absent = [c["out"] for c in want if c["out"].removeprefix(FT_ROOT) not in have]
    final = missing == [] and not unsettled and not absent
    if not final and not preview():
        raise SystemExit(f"FATAL: fine-tuning sizes incomplete ({len(unsettled)} rows not settled, {len(absent)} cells "
                         f"not read{', no rows read-out' if missing is None else f', {len(missing)} missing'}); "
                         f"{PREVIEW_ENV}=1 builds a draft")
    out = {}
    for c in want:
        rec = have.get(c["out"].removeprefix(FT_ROOT))
        if rec is None:
            continue
        got = rec.get("recipe") or {}
        if (float(got.get("lr", "nan")) != float(c["lr"]) or str(got.get("max_epochs")) != str(c["epochs"])
                or str(got.get("steps_per_epoch")) != str(c["spe"] // B.BATCH) or f"_N{c['n']}_" not in str(got.get("subset"))):
            raise SystemExit(f"FATAL: {c['out']}: read at {got}; its row's rate is {c['lr']}, {c['epochs']} checks of "
                             f"{c['spe'] // B.BATCH} steps on N={c['n']}")
        arm = re.sub(r"-s\d+$", "", c["init"])
        net = "SCRATCH" if not c["init"] else NETS.get(arm) or MASS_NETS.get(arm)
        if net is not None:
            run = f"mtx-{c['init']}" if c["init"] else f"scratch-s{c['s']}"
            out.setdefault((c["task"], c["n"]), {}).setdefault(net, {})[run] = rec
    return out, final


class Sizes:
    """The fine-tuned cells of JetClass-II and JetClass at every size: the kept sizes from the build (per, runs: the
    capture of mlst_v2_tables), the new ones from the rows' read-out; the self-supervised model's at every size from ssl
    (v2_ssl.ssl_ft, its own rate search and read-out; {} until that is pulled)."""

    def __init__(self, R, per: dict, runs: dict, B=None, ssl: dict | None = None):
        self.R, self.per, self.runs, self.B, self.ssl = R, per, runs, B or builder(), ssl or {}
        self.new, self.final = new_cells(self.B)

    def sizes(self, t: str) -> list:
        return sorted({*self.B.SIZES_KEPT, *self.B.SIZES_NEW[t]})

    def records(self, t: str, n: int, net: str) -> dict:
        """{run: record} of a label set (L188 ...), SCRATCH or SSL at size n of task t, the runs that are read."""
        if net == SSL:
            key = dict((a, b) for a, b, _ in TASKS)[t]
            return {f"mtx-{init}": by_n[n][0] for init, by_n in sorted(self.ssl.get(key, {}).items()) if by_n.get(n)}
        if n in self.B.SIZES_NEW[t]:
            return dict(self.new.get((t, n), {}).get(net, {}))
        key = dict((a, b) for a, b, _ in TASKS)[t]
        if net == "SCRATCH":
            recs = self.per.get(key, {}).get(self.R.SCRATCH, {}).get(n, [])
            return {f"scratch-{i}": r for i, r in enumerate(recs, 1)}
        return {m: r for m in self.runs.get(net, []) if (r := self.R._ft_rec(self.per, key, m, n)) is not None}

    def column(self, t: str, n: int):
        """tab:size's f(row) -> its run values at size n (value_table prints a cell only when every run is read)."""
        return lambda a: [r["accuracy"] for r in self.records(t, n, "SCRATCH" if a == SCRATCH else a).values()]


def _seed(run: str) -> str:
    return re.search(r"-s(\d+)$", run).group(1)


def paired(a: dict, b: dict) -> list:
    """a minus b in points, run by run of the same pretraining seed; FATAL if their seeds differ."""
    sa, sb = {_seed(m): r for m, r in a.items()}, {_seed(m): r for m, r in b.items()}
    if set(sa) != set(sb):
        raise SystemExit(f"FATAL: paired runs of seeds {sorted(sa)} and {sorted(sb)}")
    return [100 * (sa[s]["accuracy"] - sb[s]["accuracy"]) for s in sorted(sa)]


def side(recs: dict, n_test: int | None = None) -> tuple:
    """(mean accuracy, variance) in points of one side of a test: its run SD squared plus the binomial variance of the
    accuracy on its test jets, an unpaired analytic term that may back a pass (DECISIONS SC-2)."""
    acc = np.array([r["accuracy"] for r in recs.values()])
    n = n_test or int(np.mean([r["n_jets"] for r in recs.values()]))
    p = float(acc.mean())
    return 100 * p, 1e4 * (float(acc.var(ddof=1)) + p * (1 - p) / n)


def test(a, b) -> tuple:
    """(delta, sigma) of side a minus side b (each a (mean, variance) of side())."""
    return a[0] - b[0], float(np.sqrt(a[1] + b[1]))


def _complete(*groups: dict, want: int = 3) -> bool:
    return all(len(g) >= want for g in groups)


def text_macros(S: Sizes) -> tuple:
    """(the macros of section 4.5, Methods and appendix B, the clause lines, the failed clauses). Paired differences of
    the 17-class model from the 188-class model of the same seed (points, mean +- SD), at the smallest size and the
    largest new size below 10^6, on JetClass-II and JetClass; a value not complete is DRAFT_MACRO."""
    B, out, lines, bad = S.B, {}, [], []
    new = sorted({n for t, *_ in TASKS for n in B.SIZES_NEW[t]})
    if any(sorted(B.SIZES_NEW[t]) != new for t, *_ in TASKS):
        raise SystemExit("FATAL: JetClass-II and JetClass differ in their new sizes; the text names them once")
    small, large, six = new[0], new[-1], max(B.SIZES_KEPT)
    below = sorted({n for t, *_ in TASKS for n in S.sizes(t) if n < six})
    out.update({"VSzSmallestN": power(small), "VSzSmallestNum": MT.fmt_int(small), "VSzLargestNewN": power(large), "VSzNSmallerWord": MT.words(len(below))})

    def clause(what, a, b, want="below"):
        if a is None:
            lines.append(f"{what}: UNTESTED (cells not read; draft)")
            return
        d, s = test(a, b)
        ok = d < -SIGMA * s if want == "below" else d > SIGMA * s
        lines.append(f"{what}: delta {d:+.3f} sigma {s:.3f} delta/sigma {d / s:+.2f} wants {want}: "
                     f"{'passes' if ok else 'FAILS'}")
        if not ok:
            bad.append(lines[-1])

    gap = {}
    for t, _, w in TASKS:
        for n, tag in ((small, "Smallest"), (large, "Largest"), (six, None)):
            fine, coarse = S.records(t, n, "L188"), S.records(t, n, "R16_Q1")
            ok = _complete(fine, coarse)
            if tag:
                d = paired(coarse, fine) if ok else None
                out[f"VSz{w}CoarseFull{tag}"] = MT.fmt_pm(float(np.mean(d)), float(np.std(d, ddof=1))) if ok else DRAFT_MACRO
                clause(f"{t} N={n}: 17 classes below 188 classes, fine-tuned",
                       side(coarse) if ok else None, side(fine) if ok else None)
            gap[t, n] = test(side(coarse), side(fine)) if ok else None
    # "the label set matters more when labeled jets are few": the JetClass-II gap at the smallest size exceeds that at 10^6
    g, h = gap["jc2b", small], gap["jc2b", six]
    clause(f"jc2b: the 17 - 188 gap at N={small} is larger than at N={six}",
           None if g is None or h is None else (g[0], g[1] ** 2), None if g is None or h is None else (h[0], h[1] ** 2))
    # section 4: the self-supervised model lies between training from scratch and the 17-class model at every size
    for t, *_ in TASKS if S.ssl else ():
        for n in S.sizes(t):
            s, base, coarse = (S.records(t, n, k) for k in (SSL, "SCRATCH", "R16_Q1"))
            ok = _complete(s, base, coarse)
            clause(f"{t} N={n}: self-supervised above training from scratch", side(s) if ok else None, side(base) if ok else None, "above")
            clause(f"{t} N={n}: self-supervised below 17 classes", side(s) if ok else None, side(coarse) if ok else None)
            if (t, n) == ("jc1", small):
                out["VSzJcOneSslGain"] = f"{test(side(s), side(base))[0]:.0f}" if ok else DRAFT_MACRO
    return out, lines, bad


JC1_PROBE_TEST = 2_000_000     # JetClass test jets of the probes' binomial term (the fine-tuned cells' test set)


def _probe_sides(t: str) -> dict:
    """{n: {net: (mean, variance)}} of the linear probes against size (Fig. E4) on JetClass-II or JetClass, 188 and 17."""
    key = {"jc2b": "jc2bal", "jc1": "jc1"}[t]
    n_test = json.loads((JC2BAL / "manifest.json").read_text())["outputs"]["test.parquet"]["rows"] if t == "jc2b" \
        else JC1_PROBE_TEST
    runs = {}
    for p in sorted(PROBE_SCALING.glob("mtx-*.json")):
        net = NETS.get(re.sub(r"^mtx-|-s\d+$", "", p.stem))
        if net in ("L188", "R16_Q1"):
            runs.setdefault(net, {})[p.stem] = json.loads(p.read_text())["cells"][key]
    ns = sorted({int(n) for c in runs["L188"].values() for n in c})
    return {n: {net: side({m: c[str(n)] for m, c in rr.items()}, n_test) for net, rr in runs.items()} for n in ns}


def claims_report(S: Sizes) -> list:
    """User 14 Dec ~18:15 (2): every fine-tuning statement of the abstract, introduction and conclusion, at every size
    (report lines, read before the text is final; nothing here stops the build). Per task and size: the fine-tuned gap
    17 - 188 (paired mean, delta/sigma: "without closing it"), the linear probe's at the same size and the fraction of it
    fine-tuning closes ("narrows"; "most ... on the pretraining classes and less ... on JetClass"), the gap against the
    one at 10^6 ("more points when labeled jets are few"), and the mass regression after fine-tuning at 17 and 162
    classes ("lowers the accuracy ... by about half a point", "a small cost")."""
    out, six = [], max(S.B.SIZES_KEPT)
    for t, *_ in TASKS:
        lp = _probe_sides(t)
        g6 = None
        for n in reversed(S.sizes(t)):
            fine, coarse = S.records(t, n, "L188"), S.records(t, n, "R16_Q1")
            if not _complete(fine, coarse):
                out.append(f"{t} N={n}: fine-tuned 188/17 not complete; UNTESTED")
                continue
            pd = paired(coarse, fine)
            d, sg = test(side(coarse), side(fine))
            g6 = (d, sg) if n == six else g6
            line = (f"{t} N={n}: fine-tuned 17-188 {np.mean(pd):+.3f}+-{np.std(pd, ddof=1):.3f} pt, "
                    f"delta/sigma {d / sg:+.2f} ({'resolved' if d < -SIGMA * sg else 'NOT resolved'})")
            if n in lp:
                ld, ls = test(lp[n]["R16_Q1"], lp[n]["L188"])
                z = (d - ld) / np.hypot(sg, ls)
                line += (f"; probe {ld:+.3f}, fine-tuning closes {1 - d / ld:.0%} of it, narrower by "
                         f"{(d - ld) / np.hypot(sg, ls):+.2f} sigma ({'resolved' if z > SIGMA else 'NOT resolved'})")
            if g6 and n != six:
                z = (g6[0] - d) / np.hypot(g6[1], sg)
                line += f"; larger than at 10^6 by {g6[0] - d:+.3f} pt, {z:+.2f} sigma"
            for m, base in (("R16_Q1_MASS", "R16_Q1"), ("L162_MASS", "L162")):
                a, b = S.records(t, n, m), S.records(t, n, base)
                b = {k: v for k, v in b.items() if _seed(k) in {_seed(x) for x in a}}
                if len(a) >= 2 and len(b) == len(a):
                    md = paired(a, b)
                    dd, ss = test(side(a), side(b))
                    line += (f"; {m[:-5]} mass-regression {np.mean(md):+.3f} pt ({dd / ss:+.2f} sigma, "
                             f"{'resolved' if abs(dd) > SIGMA * ss else 'not resolved'})")
            out.append(line)
    return out


def schedule_macros(B) -> dict:
    """The JetClass-II and JetClass schedule of appendix B, S = max(floor, rate N) steps with a check every
    max(least, S / div) steps, from the builder's functions, checked against every size it covers (the kept sizes are
    the one rule's cells: FIXED_STEPS and FIXED_CHECK)."""
    big = 10 ** 9
    floor, per_jet = B.SIZES_FLOOR, B.sizes_steps(big) / big
    div, least = B.sizes_steps(big) // B.sizes_check(big), B.sizes_check(1)
    for t, *_ in TASKS:
        for n in {*B.SIZES_KEPT, *B.SIZES_NEW[t]}:
            s = max(floor, round(per_jet * n))
            if B.sizes_steps(n) != s or B.sizes_check(n) != max(least, s // div):
                raise SystemExit(f"FATAL: the stated schedule gives {s} steps at N={n}, the builder {B.sizes_steps(n)}")
            if n in B.SIZES_KEPT and (B.FIXED_STEPS[n], B.FIXED_CHECK[n]) != (s, B.sizes_check(n)):
                raise SystemExit(f"FATAL: the rule does not reproduce the one rule's cells at N={n}")
    return {"VSzStepsFloor": MT.fmt_int(floor), "VSzStepsPerJet": f"{per_jet:g}", "VSzCheckDiv": str(div),
            "VSzCheckMin": str(least)}


def jc2_set_jets() -> dict:
    """{n: jets} of the class-balanced JetClass-II training sets at every size: an equal quota per class and all the
    jets of a class with fewer (experiments/FT/stage_jc2_balanced.plan, from the census's counts alone), checked against
    the staged sets' manifest and against the jets the probes at 3 x 10^5 trained on (probe_scaling n_train)."""
    spec = importlib.util.spec_from_file_location("stage_jc2_balanced", REPO / "experiments/FT/stage_jc2_balanced.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    avail = np.array(json.loads((JC2BAL / "census.json").read_text())["counts"]["ft_heldout"])
    man = json.loads((JC2BAL / "manifest.json").read_text())["outputs"]
    sizes = sorted({*st.SIZES, *builder().SIZES_NEW["jc2b"], SHORT_N})
    big, prev, out = st.quotas(max(sizes), avail, st.rng("extra")), None, {}
    for n in sizes:
        q = np.minimum(st.quotas(n, avail, st.rng("extra")), big)
        q = q if prev is None else np.maximum(q, prev)
        out[n], prev = int(q.sum()), q
        staged = man.get(f"train_N{n}_s1.parquet", {}).get("rows")
        if staged is not None and staged != out[n]:
            raise SystemExit(f"FATAL: the plan gives {out[n]} jets at N={n}, the staged set {staged}")
    probed = {json.loads(p.read_text())["cells"]["jc2bal"][str(SHORT_N)]["n_train"] for p in PROBE_SCALING.glob("*.json")}
    if probed != {out[SHORT_N]}:
        raise SystemExit(f"FATAL: the probes at N={SHORT_N} trained on {sorted(probed)} jets, the plan gives {out[SHORT_N]}")
    return out


def set_macros() -> dict:
    jets = jc2_set_jets()
    short = [n for n in sorted(jets) if jets[n] < n]
    if SHORT_N not in short or any(n not in short for n in jets if n > short[0]):
        raise SystemExit(f"FATAL: the sets short of their size are {short}; appendix B says those from the first one up")
    return {"VSzJcTwoShortFromN": power(short[0]), "VSzJcTwoShortFromJets": MT.fmt_int(jets[short[0]]), "VSzShortN": power(SHORT_N), "VSzJcTwoShortJets": MT.fmt_int(jets[SHORT_N])}


def probe_macros() -> tuple:
    """(macros, clause lines, failed clauses) of the linear probes against size (Fig. E4): the smallest and largest
    JetClass-II size, the full top and quark-gluon sets, and the smallest and largest |17 - 188| over the JetClass-II
    sizes, each tested below 188 classes (binomial term on the class-balanced test jets)."""
    runs = {}
    for p in sorted(PROBE_SCALING.glob("mtx-*.json")):
        net = NETS.get(re.sub(r"^mtx-|-s\d+$", "", p.stem))
        if net:
            runs.setdefault(net, {})[p.stem] = json.loads(p.read_text())["cells"]
    n_test = json.loads((JC2BAL / "manifest.json").read_text())["outputs"]["test.parquet"]["rows"]
    lines, bad, gaps = [], [], []
    ns = sorted({int(n) for c in runs["L188"].values() for n in c["jc2bal"]})
    for n in ns:
        fine = {m: c["jc2bal"][str(n)] for m, c in runs["L188"].items()}
        coarse = {m: c["jc2bal"][str(n)] for m, c in runs["R16_Q1"].items()}
        if len(fine) != 3 or len(coarse) != 3:
            raise SystemExit(f"FATAL: probe scaling N={n}: {len(fine)} and {len(coarse)} runs")
        gaps.append(abs(float(np.mean(paired(coarse, fine)))))
        d, s = test(side(coarse, n_test), side(fine, n_test))
        line = f"jc2bal N={n}: 17 classes below 188 classes, linear probe: delta {d:+.3f} sigma {s:.3f} " \
               f"delta/sigma {d / s:+.2f}: {'passes' if d < -SIGMA * s else 'FAILS'}"
        lines.append(line)
        if d >= -SIGMA * s:
            bad.append(line)
    full = {t: max(int(n) for n in next(iter(runs["L188"].values()))[t]) for t in ("top", "qg")}
    return ({"VPsSmallestN": power(ns[0]), "VPsLargestN": power(ns[-1]), "VPsFullTopN": power(full["top"]),
             "VPsFullQgN": power(full["qg"]), "VPsJcTwoCoarseMin": f"{min(gaps):.1f}",
             "VPsJcTwoCoarseMax": f"{max(gaps):.1f}"}, lines, bad)


def rate_cell(B, t: str, n: int, kind: str) -> str | None:
    """The recorded rate of a task's row at size n (None: the task has no such size; DRAFT_CELL: not settled)."""
    if t in B.SIZES_NEW and n in B.SIZES_NEW[t]:
        return B.sizes_row_rate(t, n, kind) or DRAFT_CELL
    if n in B.FIXED_SIZES[t]:
        return B.row_rate(t, n, kind) or B.original_rate(t, kind)
    return None


def rate_sizes(B, tasks) -> list:
    return sorted({n for t in tasks for n in (B.FIXED_SIZES[t] if t not in B.SIZES_NEW
                                               else {*B.SIZES_KEPT, *B.SIZES_NEW[t]})})


def macros(S: Sizes) -> tuple:
    """(numbers.tex lines, report lines): every macro above; FATAL on a failed clause of a final build or of the
    probes, which are complete."""
    text, lines, bad = text_macros(S)
    pm, plines, pbad = probe_macros()
    out = {**text, **schedule_macros(S.B), **set_macros(), **pm}
    if pbad or (bad and S.final):
        raise SystemExit("FATAL: a clause of the training-size text fails its test:\n" + "\n".join(pbad + bad))
    lines = lines + plines + [f"DRAFT CLAUSE FAILS: {x}" for x in bad] + [f"CLAIM {x}" for x in claims_report(S)]
    return "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in out.items()), lines
