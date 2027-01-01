"""The numbers of the paper's main text that no table macro holds, and the checks of its statements (text of January 2027).

macros(data) gives {name: LaTeX value}; mlst_v2_tables.py appends them to numbers.tex. Every sentence that calls a difference
significant or not significant has a line in CLAIMS, and the build stops when one does not hold: significant means above three
times the uncertainty, which adds the standard deviations of both models over their runs and the test sample's error of the
difference in quadrature (the paper's equation eq:significance)."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

SIGMA = 3.0
LARGEST = 1_000_000
PAIRED = {"top": 0.016, "qg": 0.031}      # points: mlst_v2_tables.TEST_PAIRED, the bootstrap of both models on the same jets
N_TEST = {"attn": 903_922, "jc2": 903_922, "jc1": 2_000_000}
WORDS = dict(enumerate("zero one two three four five six seven eight nine ten eleven twelve".split()))
MODELS = {"188": [f"mtx-l188-s{k}" for k in (1, 2, 3)], "162": [f"mtx-l162-s{k}" for k in (1, 2, 3)],
          "43": [f"mtx-r42q1-s{k}" for k in (1, 2, 3)], "17": [f"mtx-r16q1-s{k}" for k in (1, 2, 3)],
          "random": ["mtx-rand2p1-s1", "mtx-rand2p2-s2", "mtx-rand2p3-s1", "mtx-rand2p4-s2", "mtx-rand2p5-s2"],
          "ssl": [f"mtx-mpmcfm-s{k}" for k in (1, 2, 3)]}

# (measure, a, b, True: a significantly above b | False: significantly below | None: no significant difference)
CLAIMS = [
    # section 4, the order of the models
    *((m, a, b, True) for m in ("attn", "jc2", "jc1") for a, b in (("188", "17"), ("17", "ssl"), ("188", "ssl"))),
    ("attn", "ssl", "untrained", True), ("jc2", "ssl", "scratch", True), ("jc1", "ssl", "scratch", True),
    ("top", "188", "17", None), ("qg", "188", "17", None), ("top", "188", "scratch", True), ("qg", "188", "scratch", True),
    ("top", "ssl", "scratch", False), ("qg", "ssl", "scratch", None),
    # section 5
    *((f"charm_{w}", a, b, True) for w in ("frozen", "ft") for a, b in (("188", "17"), ("17", "ssl"))),
    *((m, a, "ssl", True) for m in ("attn", "jc2", "charm_frozen", "charm_ft") for a in ("162", "43")),             # introduction: below all four label sets
    ("charm_ft", "ssl", "scratch", True), ("light_frozen", "17", "ssl", None), ("light_ft", "17", "ssl", None),
    # section 6
    *(("angle", "ssl", b, True) for b in ("188", "162", "43", "17", "random")), ("angle", "188", "17", None),
    *(("near", "ssl", b, False) for b in ("188", "162", "43", "17", "random")),
    *(("angle", "17", b, True) for b in ("162", "43")),
    *((m, a, "untrained", m != "mass") for m in ("angle", "mass", "xbs_mean") for a in MODELS),                     # every pretrained model is better
    *(("mass", "ssl", b, False) for b in ("188", "162", "43", "17", "random")), ("mass", "188", "17", None),      # a smaller resolution is better
    *((f"{s}_mean", a, "ssl", True) for s in ("xbs", "xbb") for a in ("188", "17")),
    *((f"{s}_mean", "188", "17", None) for s in ("xbs", "xbb")), *((f"{s}_class", "188", "17", True) for s in ("xbs", "xbb")),
    *(("angle_distance", "ssl", b, None) for b in ("188", "162", "43", "17", "random")),
    ("charm_frozen", "43", "random", True), ("charm_ft", "43", "random", True),
    # section 7
    *((m, "188", "162", None) for m in ("attn", "jc2", "charm_frozen", "charm_ft")),
    *((m, "188", "43", v) for m, v in (("attn", True), ("jc2", True), ("charm_frozen", None), ("charm_ft", True))),
    *((m, "162", "43", v) for m, v in (("attn", True), ("jc2", True), ("charm_frozen", None), ("charm_ft", None))),
    *((m, "43", "17", True) for m in ("attn", "jc2", "charm_frozen", "charm_ft")),
    *((m, "random", "17", v) for m, v in (("attn", True), ("jc2", True), ("charm_frozen", True), ("charm_ft", None))),
    *(("charm_frozen", "flavf1", b, True) for b in ("flavf0", "flavf1r")), ("charm_frozen", "flavf1r", "flavf0", None),
    *(("charm_ft", a, b, None) for a, b in (("flavf1", "flavf0"), ("flavf1", "flavf1r"), ("flavf1r", "flavf0"))),
]


def difference(a: list, b: list, test: float) -> tuple[float, float]:
    """(mean of a minus mean of b, its uncertainty) from the values of the runs and the test sample's error of the difference."""
    return float(np.mean(a) - np.mean(b)), math.sqrt(np.var(a, ddof=1) + np.var(b, ddof=1) + test ** 2)


def hold(name: str, a: list, b: list, test: float, above: bool | None) -> str:
    """One line for the build log. above: True when a is significantly above b, False when it is significantly below, None when
    the difference is not significant; FATAL when the values say otherwise."""
    d, e = difference(a, b, test)
    got = None if abs(d) <= SIGMA * e else d > 0
    if got is not above:
        raise SystemExit(f"FATAL: v2_text: {name}: {d:.3g} +- {e:.2g}, the text says {above}")
    return f"TEXT {name}: {d:.3g} +- {e:.2g}"


def binomial(n: int):
    """The test sample's error (points) of a difference of two shares, as if the two models had different test jets."""
    return lambda a, b: math.sqrt(sum(x * (100 - x) for x in (np.mean(a), np.mean(b))) / n)


def angle(data: pathlib.Path) -> dict:
    """The opening-angle test on the mean particle token (scripts/ops/bb_angle_summary.py), percent."""
    d = json.loads((data / "bb_angle/summary.json").read_text())["pooled"]
    test = {k: 100 * v for k, v in d["test_difference"].items()}
    return {"sets": {k: [100 * x for x in v["accuracy"]] for k, v in d["sets"].items()},
            "near": {k: [100 * x for x in v["within_one_bin"]] for k, v in d["sets"].items()}, "n": d["n_test"],
            "distance": {k: v["distance"] for k, v in d["sets"].items()}, "distance_sd": {k: float(np.mean(v["distance_sd"])) for k, v in d["sets"].items()},
            "test": {**test, **{"/".join(k.split("/")[::-1]): v for k, v in test.items()}}}


def accuracy(data: pathlib.Path) -> dict:
    """{attn, jc2, jc1, top, qg: {model: accuracy of each run, percent}} at the largest samples."""
    import mlst_results as R
    import v2_ssl as SS
    attn = SS.attn_accuracy(data)
    out = {"attn": {k: [100 * attn[m] for m in ms] for k, ms in MODELS.items()}}
    out["attn"]["untrained"] = [100 * attn[f"initbn-s{k}"] for k in (1, 2, 3)]
    per, own = R.load_ft(data)[1], SS.ssl_ft(R, data)
    for task in ("jc2", "jc1", "top", "qg"):
        n = R.FULL_N.get(task, LARGEST)
        out[task] = {k: [100 * R._ft(own if k == "ssl" else per, task, m, n, "accuracy") for m in ms] for k, ms in MODELS.items()}
        out[task]["scratch"] = [100 * r["accuracy"] for r in per[task][R.SCRATCH][n]]
    return out


def rejection(data: pathlib.Path, pair: str, readout: str) -> tuple[dict, callable]:
    """({model: rejection of each run at 90% signal efficiency}, the test sample's error of the difference of two of them)."""
    docs = [json.loads((data / f"large_pairs/{f}.json").read_text())[pair][readout]["0.9"] for f in ("rejection", "rejection_ssl", "rejection_188_43")]
    sets = {**docs[0]["sets"], "ssl": docs[1]["sets"]["ssl"]}
    ratios = {k: r for d in docs for k, r in d["ratios"].items()}

    def test(a: str, b: str) -> float:
        r = ratios.get(f"{a}/{b}") or ratios.get(f"{b}/{a}")
        return r["test_difference"] if r else math.hypot(sets[a]["test"], sets[b]["test"])
    return {k: s["rejection"] for k, s in sets.items()}, test


def resonance(data: pathlib.Path, signal: str, token: str) -> tuple[dict, callable]:
    """({model: signal efficiency of each run at 1% QCD, percent}, the test sample's error of a difference: the signal jets and,
    through the slope of the stored curve, the QCD jets that set the threshold). token mean: the linear probe on the mean
    particle token; class: the small network on the class token (its trainings averaged)."""
    def one(rec: dict) -> tuple[float, float]:
        b, s, e = np.array(rec["curve"]["eps_b"]), np.array(rec["curve"]["eps_s"]), rec["eps_s_at_star"]
        i = int(np.argmin(abs(b - 0.01)))
        slope = (s[i + 1] - s[i - 1]) / (b[i + 1] - b[i - 1])
        return 100 * e, 1e4 * (e * (1 - e) / rec["n_s"] + slope ** 2 * 0.01 * 0.99 / rec["n_b"])
    values, var = {}, {}
    for k, ms in {**MODELS, "untrained": [f"init-s{k}" for k in (1, 2, 3)]}.items():
        if k in ("ssl", "untrained") and token == "class":
            continue
        folder = "class" if token == "class" else "ssl" if k == "ssl" else "pooled"
        docs = [json.loads((data / f"xbx_v3/{folder}/{signal}/{m}.json").read_text())["signals"][signal] for m in ms]
        runs = [[one(r) for r in (d["head"] if token == "class" else [d["linear"]])] for d in docs]
        values[k] = [float(np.mean([e for e, _ in r])) for r in runs]
        var[k] = float(np.mean([v for r in runs for _, v in r]))
    return values, lambda a, b: math.sqrt(var[a] + var[b])


def measures(data: pathlib.Path) -> dict:
    """{measure: (values of each model's runs, error of a difference from the test sample as a function of two names)}"""
    acc, a = accuracy(data), angle(data)
    out = {m: (acc[m], lambda x, y, m=m: binomial(N_TEST[m])(acc[m][x], acc[m][y])) for m in N_TEST}
    out |= {m: (acc[m], lambda x, y, m=m: PAIRED[m]) for m in PAIRED}
    for name, pair in (("charm", "bb_vs_cc"), ("light", "qcd_b_vs_light")):
        out |= {f"{name}_{w}": rejection(data, pair, r) for w, r in (("frozen", "attentive"), ("ft", "fine-tuned"))}
    far = lambda x, y: math.hypot(a["distance_sd"][x], a["distance_sd"][y]) / math.sqrt(a["n"])      # noqa: E731
    out |= {"angle_distance": (a["distance"], far), "angle": (a["sets"], lambda x, y: a["test"][f"{x}/{y}"]), "near": (a["near"], lambda x, y: binomial(a["n"])(a["near"][x], a["near"][y]))}
    mass = json.loads((data / "mass_meantoken/summary.json").read_text())          # experiments/EVAL/mass_meantoken_summary.py, paired resampling
    t = {**mass["test_difference"], **{"/".join(k.split("/")[::-1]): v for k, v in mass["test_difference"].items()}}
    out["mass"] = ({k: v["resolution"] for k, v in mass["sets"].items()}, lambda x, y: t[f"{x}/{y}"])
    return out | {f"{s}_{t}": resonance(data, s, t) for s in ("xbb", "xbs") for t in ("mean", "class")}


def two_digits(x: float) -> str:
    """1299 -> 1{,}300, 357 -> 360."""
    return f"{float(f'{x:.1e}'):,.0f}".replace(",", "{,}")


def macros(data: pathlib.Path) -> dict:
    m = measures(data)
    for name, a, b, above in CLAIMS:
        v, test = m[name]
        print(hold(f"{name}, {a} - {b}", v[a], v[b], test(a, b), above))
    mean = lambda name, k: float(np.mean(m[name][0][k]))                                      # noqa: E731
    gap = lambda name, a, b: round(mean(name, a) - mean(name, b))                             # noqa: E731
    low = {k: float(np.mean([100 * json.loads((data / f"curves_v2/large_ft/{r}.json").read_text())["curves"]["bb_vs_cc"]["eps_s_at_eps_b_0.01"] for r in MODELS[k]])) for k in ("188", "17")}
    soft = json.loads((data / "mass_meantoken/summary.json").read_text())["soft_drop"]["resolution"]
    facts = {  # statements with no uncertainty of their own
        "section 7: every random grouping rejects less charm than every run of 43 classes": all(max(m[c][0]["random"]) < min(m[c][0]["43"]) for c in ("charm_frozen", "charm_ft")),
        "section 6: more than twice as many X->bs jets": min(mean("xbs_mean", k) for k in ("188", "17")) > 2 * mean("xbs_mean", "ssl"),
        "section 6: the spread of the models in the mass is smaller than the gain of every model over the measured mass": max(mean("mass", k) for k in MODELS) - mean("mass", "ssl") < 0.5 * (soft - max(mean("mass", k) for k in MODELS)),
        "section 4: JetClass, all models within little more than the stated points": 0 < mean("jc1", "188") - mean("jc1", "scratch") - gap("jc1", "188", "scratch") < 0.2,
    }
    if bad := [k for k, ok in facts.items() if not ok]:
        raise SystemExit(f"FATAL: v2_text: {bad}")
    return {"VTxAttnGapWord": WORDS[gap("attn", "188", "17")], "VTxFtGapWord": WORDS[gap("jc2", "188", "17")],
            "VTxJcSpanWord": WORDS[gap("jc1", "188", "scratch")], "VTxAttnCoarse": f"{mean('attn', '17'):.0f}",
            "VTxGainTop": f"{mean('top', '188') - mean('top', 'scratch'):.1f}", "VTxGainQg": f"{mean('qg', '188') - mean('qg', 'scratch'):.1f}",
            "VTxMidRatio": f"{max(mean('charm_ft', '188') / mean('charm_ft', k) for k in ('162', '43')):.1f}", "VTxLowGapWord": WORDS[round(low["188"] - low["17"])],
            "VTxOneInFull": two_digits(mean("charm_ft", "188")),
            "VTxOneInCoarse": two_digits(mean("charm_ft", "17"))}
