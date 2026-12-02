"""experiments/EVAL/probe_confusion.py (ledger 38, E3): rows the true class, columns the argmax."""
import importlib.util
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe_confusion", ROOT / "experiments/EVAL/probe_confusion.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def test_counts(tmp_path):
    y = np.array([0, 0, 1, 2, 187])
    p = np.zeros((5, 188), np.float16)
    p[[0, 1, 2, 3, 4], [0, 5, 1, 1, 187]] = 1
    np.savez(tmp_path / "m.npz", y=y.astype(np.int16), p=p, rows=np.arange(5))
    c, _ = C.confusion(tmp_path / "m.npz", chunk=2)
    assert c.sum() == 5 and c[0, 0] == 1 and c[0, 5] == 1 and c[1, 1] == 1 and c[2, 1] == 1 and c[187, 187] == 1
