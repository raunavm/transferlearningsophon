"""experiments/EVAL/pairs_rej90.py (PI 2026-12-01, LEDGER 37 1.3): the background jets through the 90%-efficiency cut and
Rej90 on a hand-made sample."""
import importlib.util
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pairs_rej90", ROOT / "experiments/EVAL/pairs_rej90.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_pass_count_and_rejection(tmp_path):
    # 10 signal jets scored 1..10, 100 background jets scored 0.025 .. 2.5: 90% of the signal is kept by s >= 2, which the
    # 21 background jets scored 2.000 .. 2.500 pass
    y = np.r_[np.ones(10), np.zeros(100)].astype(int)
    s = np.r_[np.arange(1, 11), np.arange(1, 101) / 40].astype(float)
    assert P.n_pass(y, s) == 21
    np.savez(tmp_path / "m.npz", rows=np.arange(y.size), y=y, s=s)
    r = P.one(P._pb(), tmp_path / "m.npz")
    assert r["n_bkg"] == 100 and r["n_sig"] == 10 and r["n_bkg_pass"] == 21
    assert 100 / 21 <= r["rej90"] <= 100 / 20      # eps_B between the jets above the cut and those strictly above
