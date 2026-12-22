"""large_pairs/jets_ssl.json comes from the score records, not from a hand (experiments/EVAL/large_pair_jets.py)."""
import hashlib
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("large_pair_jets", ROOT / "experiments/EVAL/large_pair_jets.py")
J = importlib.util.module_from_spec(_s)
_s.loader.exec_module(J)
RUNS = ["mtx-mpmcfm-s1", "mtx-mpmcfm-s2", "mtx-mpmcfm-s3"]
JETS = {"bb_vs_cc": {"signal": 2, "background": 3, "rows_sha256": "r"}}


def _scores(d):
    for f in ("frozen", "ft"):
        for m in RUNS:
            z = d / f"{f}__{m}__bb_vs_cc.npz"
            z.write_bytes(f"{f}{m}".encode())
            (d / f"{f}__{m}.json").write_text(json.dumps({"network": f"{f}__{m}", "checkpoint_sha256": f"{f}{m[-1]}", "jets": JETS,
                                                          "npz_sha256": {"bb_vs_cc": hashlib.sha256(z.read_bytes()).hexdigest()}}))
    return d


def test_the_record_holds_the_jets_and_the_six_checkpoints(tmp_path):
    d = _scores(tmp_path)
    assert J.main(["--scores", str(d), "--out", str(d / "jets_ssl.json")]) == 0
    doc = json.loads((d / "jets_ssl.json").read_text())
    assert doc["bb_vs_cc"] == JETS["bb_vs_cc"] and doc["networks"]["ft__mtx-mpmcfm-s2"] == "ft2" and len(doc["networks"]) == 6


def _change(d, **k):
    p = d / "ft__mtx-mpmcfm-s3.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), **k}))


@pytest.mark.parametrize("spoil, says", [
    (lambda d: (d / "ft__mtx-mpmcfm-s3.json").unlink(), "has not finished"),
    (lambda d: _change(d, jets={"bb_vs_cc": {**JETS["bb_vs_cc"], "rows_sha256": "x"}}), "other jets"),
    (lambda d: (d / "frozen__mtx-mpmcfm-s1__bb_vs_cc.npz").write_bytes(b"x"), "is not the file")])
def test_an_incomplete_or_mixed_set_stops(spoil, says, tmp_path):
    d = _scores(tmp_path)
    spoil(d)
    with pytest.raises(SystemExit, match=says):
        J.jets(d, RUNS)
