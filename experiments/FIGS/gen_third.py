"""The two models with generator matching (188 and 17 nested classes, three runs each; the strategy of arXiv 2612.37540) in the
v2 build. Their results arrive one readout at a time. A readout of a model is used only when it is pulled for all three of its
runs: runs_of() then gives the runs' values, and None until then, which a figure draws as an empty row or curve marked
AWAITED and a table as the word. No value is ever filled in by hand.

  attn           attn/<run>.json                              attentive probe, JetClass-II accuracy (%)
  jc2, jc1, top, qg   budget/gen_metrics.json                 fine-tuned accuracy (%), the format of budget/ssl_metrics.json
  charm_frozen, charm_ft   large_pairs/rejection_gen.json     charm rejection at 90% bottom efficiency, sets "188m", "17m"
  curves_frozen, curves_ft  curves_v2/{large_attentive,large_ft}/<run>.json   (runs_of gives the paths)
  angle          bb_angle/summary.json                        opening angle, accuracy in ten intervals (%), mean particle token
  xbb, xbs       xbx_v3/pooled/<signal>/<run>.json            signal efficiency at 1% background (%), mean particle token
  mass           mass_meantoken/<run>.json                    jet-mass resolution (%), mean particle token
  validation     compute/<pretraining run>.json               accuracy on the validation jets after each epoch (figB1), its epochs
  FILES          one file a run each, as for every other model: the readouts of the appendix alone (app_tables.py)
"""
from __future__ import annotations

import json
import pathlib

# arm in the figures and tables: its name there, its runs (the matching branch: experiments/MTX/export_branch.py)
NAMES = {"L188_GEN": "188 classes + matching", "R16_Q1_GEN": "17 classes + matching"}
RUNS = {"L188_GEN": [f"mtx-l188gcont-s{k}" for k in (1, 2, 3)], "R16_Q1_GEN": [f"mtx-r16q1gcont-s{k}" for k in (1, 2, 3)]}
SET = {"L188_GEN": "188m", "R16_Q1_GEN": "17m"}
PRETRAIN = {"L188_GEN": [f"mtx-l188gen-s{k}" for k in (1, 2, 3)], "R16_Q1_GEN": [f"mtx-r16q1gen-s{k}" for k in (1, 2, 3)]}      # the pretraining runs
GPU_HOURS = None                       # (hours, "types of GPU") of the six pretraining runs, metered when all have ended
AWAITED = "awaited"
# The networks with random weights have the running averages of their normalization recomputed (app:probes). False prints AWAITED for
# their opening angle (bb_angle/) and their resonances (xbx_v3/pooled/): the files of networks without this step are not used.
UNTRAINED_BN = True
UNTRAINED = [f"init-s{k}" for k in (1, 2, 3)]
LEG = {"jc2": "leg_jc2b", "jc1": "leg2", "top": "leg_top", "qg": "leg_qg"}
LARGEST = {"jc2": 1_000_000, "jc1": 1_000_000, "top": 1_200_000, "qg": 1_600_000}
CURVES = {"curves_frozen": "large_attentive", "curves_ft": "large_ft"}
CHARM = {"charm_frozen": "attentive", "charm_ft": "fine-tuned"}
READOUTS = ("attn", *LEG, *CHARM, *CURVES, "angle", "xbb", "xbs", "mass", "validation")
RATE = {"charm": "bb_vs_cc", "light": "qcd_b_vs_light"}                      # pairs of jet types, large samples
LOW = "eps_s_at_eps_b_0.01"                                                 # signal efficiency at 1% background
_pairs = lambda pair: (lambda d: d["curves"][pair][LOW])                     # noqa: E731
_head = lambda s: (lambda d: sum(x["eps_s_at_star"] for x in d["signals"][s]["head"]) / len(d["signals"][s]["head"]))      # noqa: E731
# {readout: (file of a run, its value as a share)}: class token (lin, mlp), mean particle token, pairs at 1% background
FILES = {"lin": ("linprobe/fits_v5/{}.json", lambda d: d["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"]),
         "lin_jc1": ("linprobe/fits_v5/{}.json", lambda d: d["cells"]["best70"]["jc1"]["1000000"]["accuracy"]),
         "mlp": ("linprobe/fits_v5_mlp/{}.json", lambda d: d["cells"]["best70"]["jc2bal"]["accuracy"]),
         "mean": ("linprobe/pooled/{}.json", lambda d: d["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"]),
         "mean_jc1": ("meantoken/jc1/{}.json", lambda d: d["cells"]["best70"]["jc1"]["1000000"]["accuracy"]),
         **{f"big_{p}_{w}": (f"curves_v2/{x}/{{}}.json", _pairs(p)) for w, x in (("attn", "large_attentive"), ("ft", "large_ft")) for p in
            ("bb_vs_cc", "qcd_b_vs_light")},                                 # the same pairs on the large samples
         **{f"low_{p}_{w}": (f"curves_v2/pairs188_{x}/{{}}.json", _pairs(p)) for w, x in (("attn", "attn"), ("ft", "ft_rwc")) for p in
            ("bb_vs_cc", "qcd_b_vs_light", "bbqq_vs_ccqq", "ee_vs_mm", "qcd_c_vs_light", "gg_vs_qq", "bb_vs_bbbb")},
         **{f"{s}_class": (f"xbx_v3/class/{s}/{{}}.json", _head(s)) for s in ("xbb", "xbs")}}
OWN_FILES = {"lin_jc1": "meantoken/jc1_class/{}.json"}                     # the matching models' own, where it is not the file of FILES


def _json(p: pathlib.Path):
    return json.loads(p.read_text()) if p.exists() else None


def file_of(readout: str) -> str:
    """The file of a run with matching that holds this readout of FILES."""
    return OWN_FILES.get(readout, FILES[readout][0])


def fine_tuned(data: pathlib.Path, arm: str, task: str, n: int | None = None) -> list | None:
    """Each run's cell of budget/gen_metrics.json at n labeled jets (the largest sample by default), or None."""
    cells = (_json(data / "budget/gen_metrics.json") or {}).get("cells", {})
    got = [cells.get(f"{LEG[task]}/{m.removeprefix('mtx-')}/N{n or LARGEST[task]}/s1") for m in RUNS[arm]]
    return None if None in got else got


def rejection(data: pathlib.Path, arm: str, pair: str, test: str) -> list | None:
    """The runs' background rejection at 90% signal efficiency on the large samples: pair a key of RATE, test linear, attentive or fine-tuned."""
    s = ((_json(data / "large_pairs/rejection_gen.json") or {}).get(RATE[pair], {}).get(test, {}).get("0.9", {}).get("sets", {}).get(SET[arm]))
    return s["rejection"] if s and s["runs"] == len(RUNS[arm]) else None


def angle(data: pathlib.Path, arm: str, token: str, what: str = "accuracy") -> list | None:
    """The opening angle (%), token "pooled" (the mean particle token) or "class", what accuracy or within_one_bin."""
    s = (_json(data / "bb_angle/summary.json") or {}).get(token, {}).get("sets", {}).get(SET[arm])
    return [100 * x for x in s[what]] if s and s["models"] == RUNS[arm] else None


def runs_of(data: pathlib.Path, arm: str, readout: str) -> list | None:
    """The three runs' values of one readout, run 1 first, or None while one of them is not pulled."""
    runs = RUNS[arm]
    if readout in LEG:
        cells = fine_tuned(data, arm, readout)
        return cells and [100 * c["accuracy"] for c in cells]
    if readout in CHARM:
        return rejection(data, arm, "charm", CHARM[readout])
    if readout in CURVES:
        ps = [data / "curves_v2" / CURVES[readout] / f"{m}.json" for m in runs]
        return ps if all(p.exists() for p in ps) else None
    if readout == "angle":
        return angle(data, arm, "pooled")
    if readout in FILES:
        docs = [_json(data / file_of(readout).format(m)) for m in runs]
        return None if None in docs else [100 * FILES[readout][1](d) for d in docs]
    if readout == "validation":
        docs = [_json(data / f"compute/{m}.json") for m in PRETRAIN[arm]]
        return None if None in docs else [[100 * e["val_acc"] for e in d["epochs"]] for d in docs]
    if readout not in READOUTS:
        raise SystemExit(f"FATAL: gen_third: no readout {readout}")
    where = {"attn": "attn", "mass": "mass_meantoken"}.get(readout, f"xbx_v3/pooled/{readout}")
    docs = [_json(data / where / f"{m}.json") for m in runs]
    if None in docs:
        return None
    if readout == "attn":
        return [100 * d["test_accuracy"] for d in docs]
    if readout == "mass":
        return [100 * d["estimators"]["mlp"]["all"]["inclusive"]["resolution"] for d in docs]
    return [100 * d["signals"][readout]["linear"]["eps_s_at_star"] for d in docs]


def untrained_late(data: pathlib.Path) -> list:
    """The readouts of the untrained networks that the paper still waits for."""
    mass = all((data / f"mass_meantoken/{m}.json").exists() for m in UNTRAINED)
    return [*(() if UNTRAINED_BN else ("angle", "xbb", "xbs")), *(() if mass else ("mass",))]


def awaited(data: pathlib.Path) -> list:
    """['188 classes + matching: attn', ...]: what the paper still waits for, for the build log and the list of open places."""
    late = [f"{NAMES[a]}: {r}" for a in RUNS for r in (*READOUTS, *FILES) if runs_of(data, a, r) is None]
    late += [f"{NAMES[a]}: {p} rejection, {w}" for a in RUNS for p in RATE for w in ("linear", "attentive", "fine-tuned")
             if (p, w) not in {("charm", x) for x in CHARM.values()} and rejection(data, a, p, w) is None]
    return late + [f"{NAMES[a]}: opening angle, class token" for a in RUNS if angle(data, a, "class") is None]


if __name__ == "__main__":
    here = pathlib.Path(__file__).resolve().parent / "data/v2"
    print("\n".join([*awaited(here), *(f"untrained network: {r}" for r in untrained_late(here))]) or "nothing awaited")
