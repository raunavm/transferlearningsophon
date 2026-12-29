"""Every comparison the text could make with the present resonance study (xbx_data.py), by the paper's rule: a difference is
significant if it is more than three times sqrt(sd1^2 + sd2^2 + test^2), sd over the runs, test the two models' variances
from the numbers of test jets (appendix A, eq. resonancevariance) added.

    python3 experiments/FIGS/xbx_compare.py                      # the study in experiments/FIGS/data/v2
    python3 experiments/FIGS/xbx_compare.py --data DIR --part    # what pull_xbx_v3.py --part DIR copied: a look at
                                                                 # unfinished models, never a result

Signal efficiency in percent at 1% background efficiency. The classifier and the linear probe on the class token, and the
linear probe on the mean particle token, are three separate tests; the self-supervised model is in the last one only.
Models with a mass target have two runs: values and uncertainty, no verdict."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rev35_stats as RV  # noqa: E402
import xbx_data as XD  # noqa: E402

DATA = XD.REPO / "experiments/FIGS/data/v2"
SIGMA = 3.0
NESTED = ("188", "162", "43", "17")
FLAV = ("one label", "split at random", "split by b quarks")       # the four-quark decays (17 classes)
STEM = {"188": "mtx-l188-s", "162": "mtx-l162-s", "43": "mtx-r42q1-s", "17": "mtx-r16q1-s", "17 (random)": "mtx-rand2p",
        "one label": "mtx-flavf0-s", "split at random": "mtx-flavf1r-s", "split by b quarks": "mtx-flavf1-s",
        "162 + mass": "mtx-l162mass-s", "17 + mass": "mtx-r16q1mass-s", "untrained": "init-s"}
MASS = (("162 + mass", "162"), ("17 + mass", "17"))
SSL, SCRATCH, OUTPUT = "self-supervised", "from scratch", "output scores"
CLASSIFIER, LINEAR, MEAN = "classifier, class token", "linear probe, class token", "linear probe, mean particle token"


def network(recs: list) -> tuple[float, float]:
    """(signal efficiency in percent, its test-sample SD) of one network, the mean over its trainings (rev35_stats._xbx_net)."""
    v = [RV.xbx_eff(r) for r in recs]
    return 100 * statistics.fmean(e for e, _ in v), 100 * math.sqrt(statistics.fmean(t for _, t in v))


def values(data: pathlib.Path, sig: str) -> dict:
    """{test: {model: [(efficiency, test SD) of each run]}} of the files that are there."""
    def docs(kind: str, names: list) -> dict:
        return {m: json.loads(p.read_text())["signals"][sig] for m in names if (p := data / XD.ROOT / kind / sig / f"{m}.json").exists()}

    def side(d: dict, get) -> dict:
        out = {}
        for k, stem in STEM.items():
            if v := [network(r) for m, doc in d.items() if m.startswith(stem) and (r := get(doc))]:
                out[k] = v
        return out
    cls, mean = docs("class", XD.class_models()), docs("pooled", XD.pooled_models())
    one = lambda name: lambda doc: [doc[name]] if doc.get(name) else []       # noqa: E731
    out = {CLASSIFIER: side(cls, lambda doc: doc.get("head") or []), LINEAR: side(cls, one("linear")), MEAN: side(mean, one("linear"))}
    if v := [network([json.loads(p.read_text())]) for k in XD.SCRATCH_SEEDS if (p := data / XD.ROOT / f"scratch/{sig}/s{k}.json").exists()]:
        out[CLASSIFIER][SCRATCH] = v
    score = side(cls, one("zero_shot_xbb" if sig == "xbb" else "zero_shot_xbq"))
    out[CLASSIFIER] |= {f"{k}, {OUTPUT}": score[k] for k in ("188", "162") if k in score}
    if d := docs("ssl", XD._runs("v2_ssl_runs.txt")):
        out[MEAN][SSL] = [network([doc["linear"]]) for doc in d.values()]
    return out


def pairs(test: str) -> list[tuple[str, str, str]]:
    """(question, first model, second model)."""
    out = [("nested label sets", a, b) for i, a in enumerate(NESTED) for b in NESTED[i + 1:]]
    out += [("random groupings", "17 (random)", b) for b in ("17", "43", "162", "188")]
    if test != MEAN:
        out += [("flavor-boundary groupings", FLAV[2], FLAV[1]), ("flavor-boundary groupings", FLAV[2], FLAV[0]),
                ("flavor-boundary groupings", FLAV[1], FLAV[0])] + [("flavor-boundary groupings", f, "17") for f in FLAV]
        out += [("mass target", *p) for p in MASS]
    if test == CLASSIFIER:
        out += [("training from scratch", a, SCRATCH) for a in (*NESTED, "17 (random)")]
        out += [("output scores", a, f"{a}, {OUTPUT}") for a in ("188", "162")]
    else:
        out += [("untrained network", a, "untrained") for a in (*NESTED, "17 (random)")]
    if test == MEAN:
        out += [("self-supervised pretraining", SSL, b) for b in (*NESTED, "17 (random)", "untrained")]
    return out


def compare(a: list, b: list) -> dict:
    """The difference of two models' means, its uncertainty by the paper's rule and the verdict (None with fewer than
    three runs a side)."""
    va, vb = ([v for v, _ in x] for x in (a, b))
    sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0          # noqa: E731
    test = math.hypot(*(statistics.fmean(t for _, t in x) for x in (a, b)))
    d, s = statistics.fmean(va) - statistics.fmean(vb), math.sqrt(sd(va) ** 2 + sd(vb) ** 2 + test ** 2)
    return {"difference": d, "uncertainty": s, "test": test, "significant": abs(d) > SIGMA * s if min(len(va), len(vb)) >= 3 else None}


def verdict(c: dict) -> str:
    return "no verdict" if c["significant"] is None else "not significant" if not c["significant"] else \
        "significantly " + ("higher" if c["difference"] > 0 else "lower")


def results(data: pathlib.Path) -> dict:
    """{signal: {test: {"values": ..., "pairs": {(first, second): compare}}}}."""
    out = {}
    for sig in XD.SIGNALS:
        out[sig] = {t: {"values": v, "pairs": {(a, b): compare(v[a], v[b]) for _, a, b in pairs(t) if a in v and b in v}}
                    for t, v in values(data, sig).items()}
    return out


def coarse_labels(res: dict, test: str = CLASSIFIER) -> tuple[str, list]:
    """The case of a sentence on the nested label sets: ('none' | 'coarsest' | 'steps' | 'all', the significant pairs)."""
    p = res[test]["pairs"]
    bad = [k for k in p if k[0] in NESTED and k[1] in NESTED and p[k]["significant"]]
    if any(p[k]["difference"] < 0 for k in bad):
        return "reversed", bad
    against = [b for b in NESTED[1:] if ("188", b) in bad]
    return {(): "none" if not bad else "steps", ("17",): "coarsest", ("162", "43", "17"): "all"}.get(tuple(against), "steps"), bad


def ssl_case(res: dict) -> str:
    """The self-supervised model against every model pretrained with labels, mean particle token."""
    p, v = res[MEAN]["pairs"], []
    for b in (*NESTED, "17 (random)"):
        if (SSL, b) not in p:
            return "not there"
        c = p[SSL, b]
        v.append(0 if not c["significant"] else math.copysign(1, c["difference"]))
    return "below all" if max(v) < 0 else "above all" if min(v) > 0 else "no difference resolved" if set(v) == {0} else "mixed"


def report(data: pathlib.Path) -> list[str]:
    res, lines = results(data), []
    for sig, name in (("xbb", "X -> bb"), ("xbs", "X -> bs")):
        for t, r in res[sig].items():
            lines += [f"## {name}, {t}: signal efficiency at 1% background efficiency (%)"]
            lines += [f"  {k:22s} {statistics.fmean(e for e, _ in v):6.2f} +- "
                      f"{statistics.stdev([e for e, _ in v]) if len(v) > 1 else 0:.2f}  ({len(v)} runs, test sample "
                      f"{statistics.fmean(s for _, s in v):.2f})" for k, v in r["values"].items()]
            for q in dict.fromkeys(q for q, _, _ in pairs(t)):
                rows = [(a, b) for q_, a, b in pairs(t) if q_ == q and (a, b) in r["pairs"]]
                lines += [f"  -- {q}"] * bool(rows)
                for a, b in rows:
                    c = r["pairs"][a, b]
                    lines.append(f"     {a} - {b}: {c['difference']:+.2f} +- {c['uncertainty']:.2f}  {verdict(c)}")
        for t in (CLASSIFIER, LINEAR, MEAN):
            case, which = coarse_labels(res[sig], t)
            lines.append(f"  case, nested label sets, {t}: {case} {[f'{a} - {b}' for a, b in which]}")
        lines += [f"  case, self-supervised against the labels, mean particle token: {ssl_case(res[sig])}", ""]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--part", action="store_true", help="also when models are missing")
    a = ap.parse_args()
    if lack := XD.missing(a.data):
        if not a.part:
            raise SystemExit(f"FATAL: {len(lack)} files of the study are not there: {lack[:5]}")
        print(f"UNFINISHED, {len(lack)} files missing: not a result\n")
    else:
        XD.check(a.data)
    print("\n".join(report(a.data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
