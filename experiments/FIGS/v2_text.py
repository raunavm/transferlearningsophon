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


def angle(data: pathlib.Path) -> dict:
    """The opening-angle test on the mean particle token (scripts/ops/bb_angle_summary.py), percent."""
    d = json.loads((data / "bb_angle/summary.json").read_text())["pooled"]
    test = {k: 100 * v for k, v in d["test_difference"].items()}
    return {"sets": {k: [100 * x for x in v["accuracy"]] for k, v in d["sets"].items()},
            "near": {k: [100 * x for x in v["within_one_bin"]] for k, v in d["sets"].items()},
            "test": {**test, **{"/".join(k.split("/")[::-1]): v for k, v in test.items()}}}


def macros(data: pathlib.Path) -> dict:
    a = angle(data)
    for x, y, above in (("ssl", "17", True), ("ssl", "188", True), ("188", "17", None), ("188", "untrained", True)):
        print(hold(f"opening angle, {x} - {y}", a["sets"][x], a["sets"][y], a["test"][f"{x}/{y}"], above))
    return {}
