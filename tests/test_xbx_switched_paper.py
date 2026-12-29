"""The paper with the switch of xbx_data.py on: a copy of the repository with test numbers of the present resonance study
builds its tables, and the tests that read the paper's data pass there. Minutes; skipped once the study is in."""
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/FIGS"))
import xbx_data as XD  # noqa: E402

FILES = ("test_v2_tables", "test_v2_readouts", "test_v2_rev35", "test_v2_rev38", "test_v2_main_figures", "test_v2_generation",
         "test_v2_supplement", "test_ev38_stats", "test_uncertainty_rules", "test_xbx_claims_l3", "test_v2_error_bars", "test_v2_checks")
WRITE = """import sys, pathlib; sys.path.insert(0, 'experiments/FIGS')
import ssl_test_numbers as TN, xbx_test_numbers as XT
d = pathlib.Path('experiments/FIGS/data/v2'); TN.index(d, XT.write(d))
p = pathlib.Path('paper/journal/v2/checkpoint.tex'); p.write_text('% TEST NUMBERS\\n' + p.read_text())"""


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    if XD.new(ROOT / "experiments/FIGS/data/v2"):
        pytest.skip("the present study is in the paper")
    d = tmp_path_factory.mktemp("paper") / "repo"
    subprocess.run(["git", "clone", "-q", "--shared", str(ROOT), str(d)], check=True)
    subprocess.run([sys.executable, "-c", WRITE], cwd=d, check=True)
    return d


def test_the_tables_are_built_from_the_present_study(copy):
    data = copy / "experiments/FIGS/data/v2"
    index = json.loads((data / "index.json").read_text())
    assert all(index[p] == hashlib.sha256((data / p).read_bytes()).hexdigest() for p in XD.products())
    r = subprocess.run([sys.executable, "experiments/FIGS/mlst_v2_tables.py"], cwd=copy, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-3000:]
    assert "resonance study: the present one, every model" in r.stdout
    out = copy / "paper/journal/v2/tables"
    numbers = (out / "numbers.tex").read_text()
    assert r"\newcommand{\VXbxNew}{}" in numbers and r"\newcommand{\VXbsNSigWindow}{49{,}743}" in numbers
    clauses = ("with the 17-class model the resonance benchmark", "transfer learning on the frozen features")
    assert sum(ln.startswith(clauses) and "wants measure" in ln for ln in (out / "claims.txt").read_text().splitlines()) == 3


def test_the_papers_tests_pass_with_the_present_study(copy):
    env = {**os.environ, "PYTHONPATH": ""}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", "-rfE", *(f"tests/{f}.py" for f in FILES)],
                       cwd=copy, capture_output=True, text=True, env=env)
    assert r.returncode == 0, "\n".join(ln for ln in r.stdout.splitlines() if ln.startswith(("FAILED", "ERROR", "E  ")))[-9000:]
