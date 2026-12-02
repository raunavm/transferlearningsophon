"""experiments/FIGS/v2_rev38.py (ledger 38 evidence): seed pairing, training-size names, the pair confusion ratio of E3
and the E10 share on a toy label map."""
import importlib.util
import json
import math
import pathlib
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v2_rev38", ROOT / "experiments/FIGS/v2_rev38.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


def test_runs_pair_by_seed_not_by_position():
    runs = {"a": ["mtx-a-s2", "mtx-a-s1"], "b": ["mtx-b-s1", "mtx-b-s2", "mtx-b-s3"], "c": ["mtx-c-s1"]}
    assert V._seeds(runs, "a", "b") == [("mtx-a-s2", "mtx-b-s2"), ("mtx-a-s1", "mtx-b-s1")]
    with pytest.raises(SystemExit):
        V._seeds(runs, "a", "c")
    with pytest.raises(SystemExit):
        V._seeds(runs, "b", "a")


def test_training_size_names_are_letters():
    assert V._nword(10_000) == "EFour" and V._nword(300_000) == "ThreeEFive"
    assert V._nword(1_200_000) == "OneTwoEFive"


def test_e3_ratio_and_e10_share_on_a_toy_map(tmp_path):
    names = [f"label_X_c{i}" for i in range(180)] + [f"label_QCD_k{i}" for i in range(8)]
    d = tmp_path / "configs/labelmaps"
    d.mkdir(parents=True)
    (d / "rung_label_maps.v1.csv").write_text("jet_label,class_name\n" + "".join(f"{i},{n}\n" for i, n in enumerate(names)))
    own = {n: n for n in names}
    groups = {"A": {**own, names[1]: names[0]}, "B": dict(own),
              "R16_Q1": {**own, names[1]: names[0], names[2]: names[0]}}
    R = types.SimpleNamespace(RAND=("A", "B"), _groups=lambda root: groups,
                              _orbits=lambda root: ({names[0]: "o", names[1]: "o"}, {}))
    a = np.eye(188) * 100
    a[0, 0] = a[1, 1] = 90
    a[0, 1] = a[1, 0] = 10
    (tmp_path / "e38").mkdir()
    (tmp_path / "e38/confusion_rand.json").write_text(json.dumps(
        {"models": {"ma": {"counts": a.tolist()}, "mb": {"counts": (np.eye(188) * 100).tolist()}}}))
    out, _ = V.e3(R, tmp_path, tmp_path, {"A": ["ma"], "B": ["mb"]})
    # only (0, 1) is merged in one grouping and apart in the other: c_A = 10.5 / 100, c_B = 0.5 / 100
    assert out["VEThreeAllN"] == "1" and out["VEThreeHeavyN"] == "1" and out["VEThreeSeenN"] == "1"
    assert out["VEThreeAllMedian"] == f"{math.log(21):.2f}" and out["VEThreeAllMedianRatio"] == "21.00"
    # the 17-class set merges (0,1), (0,2), (1,2): A keeps two of three apart, B all three
    assert out["VETenPairs"] == "3" and out["VETenSharePOne"] == "67" and out["VETenSharePTwo"] == "100"
    assert out["VETenShareMean"] == "83"


def test_a_value_that_rounds_to_zero_prints_without_a_sign():
    import sys
    sys.path.insert(0, str(ROOT / "experiments/FIGS"))
    import make_tables as MT
    assert MT.fmt_pm(-0.004, 2.1) == "0.0\\,$\\pm$\\,2.1" and MT._fixed(-0.04, 1) == "0.0"
