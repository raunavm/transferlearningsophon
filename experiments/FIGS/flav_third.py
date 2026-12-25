"""The third runs of the flavor-boundary groupings (configs/arms/v2_flav_runs.txt; LEDGER 2026-12-21, scope B).

configs/arms/v2_paper_runs.txt keeps its 27 runs. The flavor consumers (v2_rev38.e2 and its guard, Table 1,
rev35_stats.accuracy, the VLpJcTwoFlav* and VFlavRunsWord macros; experiments/EVAL/readout_table.py per read-out) add a
grouping's third run only when every product below is pulled for all three third runs. Otherwise, a part pulled
included, each grouping keeps its two runs and the build is that of two runs, unchanged: no table or figure mixes two-
and three-run means."""
from __future__ import annotations

import json
import pathlib
import re

RUN_LIST = "configs/arms/v2_flav_runs.txt"
ARM = {"flavf0": "FLAV_F0", "flavf1": "FLAV_F1", "flavf1r": "FLAV_F1R"}
# the pairs of e38/rej90_flav_<pair>.json (Table A3, v2_rev38.PAIRS), X->gg vs X->qq included
E38_PAIRS = ("bb_vs_cc", "bc_vs_bq_cs", "bbqq_vs_ccqq", "gg_vs_qq", "qcd_bb_vs_cc", "qcd_b_vs_light", "qcd_c_vs_light")

CURVES = ("pairs_v5", "pairs188_attn", "pairs188_ft_rwc", "large_linear", "large_attentive", "large_ft")


def arm(model: str) -> str:
    m = re.fullmatch(r"mtx-(flavf0|flavf1|flavf1r)-s\d+", model)
    if not m:
        raise SystemExit(f"FATAL: {RUN_LIST}: {model} is not a flavor-boundary run")
    return ARM[m.group(1)]


def listed(root: pathlib.Path) -> list[str]:
    """The third runs, one per flavor-boundary grouping."""
    runs = [ln.strip() for ln in (root / RUN_LIST).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    if sorted(arm(m) for m in runs) != sorted(ARM.values()):
        raise SystemExit(f"FATAL: {RUN_LIST} must list one run per flavor-boundary grouping: {runs}")
    return runs


def e38_file(data: pathlib.Path, pair: str, model: str) -> pathlib.Path:
    """A third run's own Rej90 file (scripts/build_boot_tests_jobs.py e38_rej90_out: rej90_flav_<pair>_flavf0-s3.json)."""
    return data / "e38" / f"rej90_flav_{pair}_{model.removeprefix('mtx-')}.json"


def fits_file(data: pathlib.Path, model: str) -> pathlib.Path:
    return data / "linprobe/fits_v5" / f"{model}.json"


def products(data: pathlib.Path, model: str) -> list[pathlib.Path]:
    """What the paper reads of a third run: its v5 linear probe (Table 1's count, the VLpJcTwoFlav* macros, S(L)), its
    Rej90 of every pair (Table A3, section 4.2), its curves (the binary probes', the 188-class scores' of the attentive
    probe and after fine-tuning, those on the large samples: Fig. 3, Tables A3 and C2) and its pretraining record (Fig. B1)."""
    return [fits_file(data, model), *(e38_file(data, p, model) for p in E38_PAIRS),
            *(data / "curves_v2" / d / f"{model}.json" for d in CURVES), data / "compute" / f"{model}.json"]


def missing(root: pathlib.Path, data: pathlib.Path) -> list[str]:
    """The products of the third runs not pulled, relative to data."""
    return [str(p.relative_to(data)) for m in listed(root) for p in products(data, m) if not p.exists()]


def third(root: pathlib.Path, data: pathlib.Path) -> dict:
    """{flavor-boundary grouping: [its third run]} when every product of every third run is pulled, else {}."""
    return {} if missing(root, data) else {arm(m): [m] for m in listed(root)}


def status(root: pathlib.Path, data: pathlib.Path) -> str | None:
    """A line for the build log when part of the third runs' products is pulled (two runs are used then), else None."""
    lack = missing(root, data)
    n = sum(len(products(data, m)) for m in listed(root))
    return None if not lack or len(lack) == n else \
        f"flavor-boundary third runs: {n - len(lack)} of {n} products pulled, two runs per grouping; missing {lack}"


def fits_accuracy(data: pathlib.Path, model: str) -> float:
    """A run's frozen JetClass-II linear-probe accuracy: the v5 fit at 10^6 jets (what Table 2 and rev35_stats read)."""
    return json.loads(fits_file(data, model).read_text())["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"]
