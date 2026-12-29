"""experiments/FIGS/v2_checks.py: the probes on smaller samples and fine-tuning from random class-attention layers."""
import copy
import json
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/FIGS"))
import v2_checks as CK  # noqa: E402

DATA = ROOT / "experiments/FIGS/data/v2"
MEM = {a: [f"mtx-{b}-s{k}" for k in (1, 2, 3)] for a, b in (("L188", "l188"), ("R42_Q1", "r42q1"), ("R16_Q1", "r16q1"))}
MEM["INIT"] = [f"initbn-s{k}" for k in (1, 2, 3)]
FT = {f"mtx-{m}-s1": json.loads((DATA / "budget/fixed_metrics.json").read_text())["cells"][f"leg_jc2b/{m}-s1/N1000000/s1"]["accuracy"]
      for m in ("l188", "r16q1")}


@pytest.fixture(scope="module")
def small():
    return CK.small(DATA, MEM)


def test_a_set_enters_the_table_only_with_all_its_runs(small, tmp_path):
    doc = json.loads((DATA / CK.SMALL).read_text())
    full = all(set(doc["sets"]["43"][p][str(n)]["runs"]) == set(MEM["R42_Q1"]) for p, _, _ in CK.PROBES for n in CK.SIZES)
    assert {a for v in small.values() for a in v} == {"L188", "R16_Q1", "INIT"} | ({"R42_Q1"} if full else set())
    tex = CK.small_table(small)
    assert (r"\Kmid{} classes" in tex) == full and tex.count(r"\Kfull{} $-$ \Kcoarse{} classes") == 2


def test_the_table_gives_the_means_and_paired_differences(small):
    x, y = (np.array(small["attentive"][a][10_000]) for a in ("L188", "R16_Q1"))
    tex = CK.small_table(small)
    assert rf"{x.mean():.2f}\,$\pm$\,{x.std(ddof=1):.2f}" in tex
    assert rf"{(x - y).mean():.2f}\,$\pm$\,{(x - y).std(ddof=1):.2f}" in tex
    assert CK.small_macros(small)["VSmallAttnGapEFourRaw"].startswith(f"{(x - y).mean():.4f}")


def test_the_build_stops_when_a_statement_on_the_small_samples_fails(small):
    v = copy.deepcopy(small)
    v["attentive"]["L188"][1_000] = [40.0, 40.0, 40.0]          # the attentive probe above the linear one at 10^3 jets
    with pytest.raises(SystemExit, match="do not hold"):
        CK.small_macros(v)
    v = copy.deepcopy(small)
    v["attentive"]["L188"][10_000] = [x - 3 for x in v["attentive"]["L188"][10_000]]      # no wider gap at 10^4 jets
    with pytest.raises(SystemExit, match="do not hold"):
        CK.small_macros(v)


def test_the_build_stops_when_a_value_differs_from_the_papers(tmp_path):
    doc = json.loads((DATA / CK.SMALL).read_text())
    doc["sets"]["188"]["attentive"]["1000000"]["runs"]["mtx-l188-s1"]["accuracy"] += 0.001
    for d in ("attn", "probe_scaling"):
        (tmp_path / d).symlink_to(DATA / d)
    (tmp_path / "attn_small").mkdir()
    (tmp_path / CK.SMALL).write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="paper's own probes"):
        CK.small(tmp_path, MEM)


def test_fresh_layers_are_one_run_of_each_model(tmp_path):
    out = CK.fresh_macros(DATA, FT)
    assert (out["VFreshGapStored"], out["VFreshGapFresh"]) == ("2.11", "1.54")
    used = set(re.findall(r"\\(VFresh\w+)", (ROOT / "paper/journal/v2/appendix_fresh.tex").read_text()))
    assert used == set(out)
    doc = json.loads((DATA / CK.FRESH).read_text())
    doc["models"]["mtx-l188-s2"] = doc["models"]["mtx-l188-s1"]
    (tmp_path / "fresh_cls").mkdir()
    (tmp_path / CK.FRESH).write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="one run of each"):
        CK.fresh_macros(tmp_path, FT)


def test_a_close_fine_tuned_comparison_needs_the_control_in_three_runs(tmp_path):
    sets = {"R16_Q1": [41.0, 41.1, 41.2], "L188": [43.2, 43.2, 43.3]}
    with pytest.raises(SystemExit, match="R16_Q1.*mtx-l188-s2.*mtx-r16q1-s3"):
        CK.control_line(DATA, [40.3, 40.4, 40.5], sets, test=False)
    assert "R16_Q1" in CK.control_line(DATA, [40.3, 40.4, 40.5], sets, test=True)
    assert "no label set" in CK.control_line(DATA, [38.0, 38.1, 38.2], sets, test=False)
    doc = json.loads((DATA / CK.FRESH).read_text())["models"]
    (tmp_path / "fresh_cls").mkdir()
    (tmp_path / CK.FRESH).write_text(json.dumps({"models": {f"mtx-{b}-s{k}": doc["mtx-l188-s1"] for b in ("l188", "r16q1") for k in (1, 2, 3)}}))
    assert "control without no run" in CK.control_line(tmp_path, [40.3, 40.4, 40.5], sets, test=False)
