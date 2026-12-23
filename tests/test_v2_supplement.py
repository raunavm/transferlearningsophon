"""The numerical supplement (experiments/FIGS/v2_supplement.py) and the IOP source (scripts/build_iop.py)."""
import csv
import importlib.util
import pathlib
import re
import shutil
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "experiments/FIGS"), str(REPO / "scripts")]
import build_iop as IOP  # noqa: E402
import v2_supplement as SU  # noqa: E402

DATA = REPO / "experiments/FIGS/data/v2"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    shutil.copy(SU.OUT / "reproduce.py", tmp_path)
    monkeypatch.setattr(SU, "OUT", tmp_path)
    SU.label_files(DATA)
    return tmp_path


def rows(p):
    return list(csv.DictReader(p.open()))


def test_label_files(folder):
    maps, groups, counts = (rows(folder / f) for f in ("label_maps.csv", "sampling_groups.csv", "sample_counts.csv"))
    assert len(maps) == len(counts) == 188 and len(groups) == 30
    assert sum(float(r["training_fraction"]) for r in maps) == pytest.approx(1, abs=1e-6)
    assert sum(int(r["test_jets"]) for r in counts) == 903_922
    # each group's share of the training jets is its normalized weight
    total = sum(float(g["relative_weight"]) for g in groups)
    for g in groups:
        share = sum(float(r["training_fraction"]) for r in maps if r["sampling_group"] == g["sampling_group"])
        assert share == pytest.approx(float(g["relative_weight"]) / total, abs=2e-4)
    assert not any(re.search(r"L188|R42|R16|RAND|FLAV|mtx-", k) for k in maps[0])
    SU._reproduce().check_maps()


def test_reproduce_pairs_runs_and_adds_random_spreads_in_quadrature(folder):
    v = {"188 classes": (43, 44, 45), "17 classes": (33, 33, 36), "43 classes": (36, 36, 36), "17 classes (random)": (42, 42, 42, 42, 47)}
    SU._csv("measurements.csv", SU.FIELDS, [("JetClass-II accuracy (%)", "fine-tuned", 1000, a, i, x)
                                            for a, xs in v.items() for i, x in enumerate(xs, 1)])
    got = {name: (m, s) for _, name, m, s, _ in SU._reproduce().summary()}
    assert got["188 classes minus 17 classes"] == (pytest.approx(10), pytest.approx(1))          # 10, 11, 9
    assert got["17 classes (random) minus 43 classes"] == (pytest.approx(7), pytest.approx(5 ** 0.5))
    # a value of the paper is found at its printed decimals, another is reported
    text = "falls by 10.0 ± 1.0 points\nand 12.0 ± 1.0 points\n"
    assert [x for x, _ in SU.uncovered(text, list(SU._reproduce().summary()))] == ["12.0 ± 1.0"]


def test_recall_changes_by_category_are_table_c1s(folder):
    R = importlib.import_module("mlst_results")
    runs = {a: [f"mtx-{b}-s{k}" for k in (1, 2, 3)] for a, b in
            (("L188", "l188"), ("L162", "l162"), ("R42_Q1", "r42q1"), ("R16_Q1", "r16q1"))}
    runs.update({a: [f"mtx-{a.lower().replace('_', '')}-s{s}"] for a, s in zip(R.RAND, (1, 2, 1, 2, 2))})
    SU._csv("jetclass2_recall.csv", *SU.recalls(R, DATA, runs))
    got = {(a, b): (round(m, 1), round(s, 1), n) for a, b, m, s, n in SU._reproduce().recall_changes()}
    assert got["43 classes minus 188 classes", "lepton flavor"] == (-16.5, 1.4, 34)
    assert got["17 classes minus 188 classes", "quark flavor"] == (-7.7, 0.2, 77)


def test_rounded_whole_numbers_are_matched():
    pool = [("k", "a", 1465.7, 70.4, 3)]
    assert SU.uncovered("1,470 ± 70", pool) == []
    assert SU.uncovered("1,480 ± 70", pool) != []


def test_readme_tokens_are_labels_of_the_paper():
    tex = "".join(p.read_text() for p in (REPO / "paper/journal/v2").glob("*.tex"))
    code = "".join((REPO / f"experiments/FIGS/{f}.py").read_text() for f in ("mlst_v2_tables", "v2_rev38", "v2_readouts", "v2_checks"))
    for k in re.findall(r"@([^@\s]+)@", (REPO / "paper/journal/supplement/README.txt").read_text()):
        assert k in ("title", "N1e5", "VProbeNTrain", "VSzJcTwoShortJets") or f"{{{k}}}" in tex + code or f'"{k}"' in code, k


def test_the_iop_source_has_every_input_in_place():
    if not (IOP.V2 / "tables/numbers.tex").exists():
        pytest.skip("the tables are written by the build")
    tex = IOP.manuscript(IOP.defined())
    assert set(re.findall(r"\\input\{([^}]+)\}", tex)) == set(IOP.MACROS)
    assert r"\data{" in tex and r"\ack{" in tex and "\\ifdefined\\VSsl" not in tex


def test_inline_keeps_a_conditional_part_only_with_its_macro(tmp_path, monkeypatch):
    monkeypatch.setattr(IOP, "V2", tmp_path)
    (tmp_path / "part.tex").write_text("text % note\n% line\n")
    src = r"a\ifdefined\VSslName\input{part}\fi b"
    assert IOP.inline(src, set()) == "ab"                       # as TeX reads it: the space after \\fi ends the word
    assert IOP.inline(src, {"VSslName"}).split() == ["a", "text", "b"]
    src = "p. \\ifdefined\\VSslName one \\else\ntwo \\fi\nq.\\ifdefined\\VSslName\nrow\n\\fi\n\nend"
    assert IOP.inline(src, set()) == "p. two q.\n\nend" and IOP.inline(src, {"VSslName"}) == "p. one q.row\n\n\nend"


def test_the_iop_source_prints_the_sentence_of_the_case(tmp_path, monkeypatch):
    (tmp_path / "tables").mkdir()
    (tmp_path / "ssl_cases.tex").write_text((IOP.V2 / "ssl_cases.tex").read_text())
    used = [m for f in sorted(IOP.V2.glob("*.tex")) for m in re.findall(r"\\sslcase\{\w+\}\{\\\w+\}", f.read_text())]
    monkeypatch.setattr(IOP, "V2", tmp_path)
    assert len(used) >= 8
    case_macros = {m for one in used for m in re.findall(r"\\(VSsl\w+)", one)} | {"VSslCaseFtAcc", "VSslCaseFtBb"}
    for case, same in ((c, s) for c in ("below", "level", "above", "full") for s in ("yes", "no")):
        (tmp_path / "tables/numbers.tex").write_text(
            "".join(f"\\newcommand{{\\{m}}}{{{same if 'Same' in m else case}}}\n" for m in sorted(case_macros)))
        for one in used:
            text = IOP.inline(one, set())
            assert (text or (same == "yes" and "AbsProbe" in one)) and "sslcase" not in text and "newcommand" not in text and text.count("{") == text.count("}")
