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
    for s in ("abstract", *(f"sec_{s}" for s in SECTIONS)):
        p = ROOT / f"paper/journal/v2/{s}.tex"
        used |= set(re.findall(r"\\(VTx[A-Za-z]+)", p.read_text())) if p.exists() else set()
    assert used == set(out)


def test_every_citation_of_the_main_text_is_in_the_bibliography():
    keys = set(re.findall(r"^@\w+\{([^,\s]+),", (ROOT / "paper/journal/refs.bib").read_text(), re.M))
    for s in SECTIONS:
        cited = re.findall(r"\\cite(?:\[[^]]*\])?\{([^}]*)\}", (ROOT / f"paper/journal/v2/sec_{s}.tex").read_text())
        assert not {k.strip() for c in cited for k in c.split(",")} - keys, s


def test_the_abstract_has_at_most_200_words():
    t = re.sub(r"(?m)^%.*$", "", (ROOT / "paper/journal/v2/abstract.tex").read_text())
    t = re.sub(r"\\(abs)?mean\{[^}]*\}|\\V\w+(\{\})?", " N ", t).replace("\\pending", "")
    assert len([w for w in t.split() if re.search(r"\w", w)]) <= 200
