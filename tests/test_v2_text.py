"""The numbers and the checked statements of the paper's main text (experiments/FIGS/v2_text.py)."""
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/FIGS"))
import v2_text as VT  # noqa: E402

SECTIONS = ("intro", "objectives", "tests", "decay", "flavor", "unnamed", "labels", "discussion", "conclusion")


def test_hold_follows_the_rule_of_the_paper():
    assert "TEXT" in VT.hold("x", [1.0, 1.1, 0.9], [0.0, 0.1, -0.1], 0.0, True)
    assert "TEXT" in VT.hold("x", [0.1, 0.2, 0.0], [0.0, 0.1, -0.1], 0.0, None)
    for a, b, above in (([1.0, 1.1, 0.9], [0.0, 0.1, -0.1], None), ([1.0, 1.1, 0.9], [0.0, 0.1, -0.1], False), ([0.1, 0.2, 0.0], [0.0, 0.1, -0.1], True)):
        with pytest.raises(SystemExit):
            VT.hold("x", a, b, 0.0, above)


def test_every_statement_holds_and_every_number_is_printed():
    out = VT.macros(ROOT / "experiments/FIGS/data/v2")
    assert all(out.values())
    used = set()
    for s in SECTIONS:
        p = ROOT / f"paper/journal/v2/sec_{s}.tex"
        used |= set(re.findall(r"\\(VTx[A-Za-z]+)", p.read_text())) if p.exists() else set()
    assert used == set(out)
