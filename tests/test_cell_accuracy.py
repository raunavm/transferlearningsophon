"""experiments/EVAL/cell_accuracy.py (PI 2026-12-01, LEDGER 37 1.11): the argmax share of a cell's stored logits."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cell_accuracy", ROOT / "experiments/EVAL/cell_accuracy.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def _cell(d, z, y):
    (d / "features").mkdir(parents=True)
    np.save(d / "features" / "logits.npy", z.astype(np.float32))
    np.save(d / "features" / "label188.npy", y.astype(np.int16))
    (d / "ft_manifest.json").write_text(json.dumps({"init": "x", "head_lr_mult": "1.0"}))
    (d / "DONE").write_text("")


def test_accuracy_is_the_argmax_share(tmp_path):
    y = np.arange(10) % 188
    z = np.zeros((10, 188))
    z[np.arange(10), y] = 1
    z[0, 5] = 2                       # one wrong
    _cell(tmp_path / "c", z, y)
    r = C.accuracy(tmp_path / "c")
    assert r["n_jets"] == 10 and r["n_correct"] == 9 and r["accuracy"] == 0.9 and r["recipe"]["head_lr_mult"] == "1.0"
    with pytest.raises(SystemExit):
        C.accuracy(tmp_path / "nothing")
