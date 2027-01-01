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
"""
from __future__ import annotations

import json
import pathlib

# arm in the figures and tables: its name there, its runs (the matching branch: experiments/MTX/export_branch.py)
NAMES = {"L188_GEN": "188 classes + matching", "R16_Q1_GEN": "17 classes + matching"}
RUNS = {"L188_GEN": [f"mtx-l188gcont-s{k}" for k in (1, 2, 3)], "R16_Q1_GEN": [f"mtx-r16q1gcont-s{k}" for k in (1, 2, 3)]}
SET = {"L188_GEN": "188m", "R16_Q1_GEN": "17m"}
AWAITED = "awaited"
LEG = {"jc2": "leg_jc2b", "jc1": "leg2", "top": "leg_top", "qg": "leg_qg"}
LARGEST = {"jc2": 1_000_000, "jc1": 1_000_000, "top": 1_200_000, "qg": 1_600_000}
CURVES = {"curves_frozen": "large_attentive", "curves_ft": "large_ft"}
CHARM = {"charm_frozen": "attentive", "charm_ft": "fine-tuned"}
READOUTS = ("attn", *LEG, *CHARM, *CURVES, "angle", "xbb", "xbs", "mass")


def _json(p: pathlib.Path):
    return json.loads(p.read_text()) if p.exists() else None


def fine_tuned(data: pathlib.Path, arm: str, task: str, n: int | None = None) -> list | None:
    """Each run's cell of budget/gen_metrics.json at n labeled jets (the largest sample by default), or None."""
    cells = (_json(data / "budget/gen_metrics.json") or {}).get("cells", {})
    got = [cells.get(f"{LEG[task]}/{m.removeprefix('mtx-')}/N{n or LARGEST[task]}/s1") for m in RUNS[arm]]
    return None if None in got else got


def runs_of(data: pathlib.Path, arm: str, readout: str) -> list | None:
    """The three runs' values of one readout, run 1 first, or None while one of them is not pulled."""
    runs = RUNS[arm]
    if readout in LEG:
        cells = fine_tuned(data, arm, readout)
        return cells and [100 * c["accuracy"] for c in cells]
    if readout in CHARM:
        s = ((_json(data / "large_pairs/rejection_gen.json") or {}).get("bb_vs_cc", {}).get(CHARM[readout], {}).get("0.9", {})
             .get("sets", {}).get(SET[arm]))
        return s["rejection"] if s and s["runs"] == len(runs) else None
    if readout in CURVES:
        ps = [data / "curves_v2" / CURVES[readout] / f"{m}.json" for m in runs]
        return ps if all(p.exists() for p in ps) else None
    if readout == "angle":
        s = (_json(data / "bb_angle/summary.json") or {}).get("pooled", {}).get("sets", {}).get(SET[arm])
        return [100 * x for x in s["accuracy"]] if s and s["models"] == runs else None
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


def awaited(data: pathlib.Path) -> list:
    """['188 classes + matching: attn', ...]: what the paper still waits for, for the build log and the list of open places."""
    return [f"{NAMES[a]}: {r}" for a in RUNS for r in READOUTS if runs_of(data, a, r) is None]


if __name__ == "__main__":
    print("\n".join(awaited(pathlib.Path(__file__).resolve().parent / "data/v2")) or "nothing awaited")
