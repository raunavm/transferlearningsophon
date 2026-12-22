"""experiments/XBS/merge_length.py: the classifier's record of lowest validation loss replaces the fixed-length one."""
import importlib.util
import json
import pathlib

import pytest

spec = importlib.util.spec_from_file_location("merge_length", pathlib.Path(__file__).resolve().parents[1]
                                              / "experiments/XBS/merge_length.py")
ML = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ML)


def files(tmp, losses=(0.55, 0.50, 0.52), diff=1e-4):
    for sig in ("xbb", "xbs"):
        (tmp / "fits" / sig).mkdir(parents=True)
        (tmp / "len" / sig).mkdir(parents=True)
        (tmp / "fits" / sig / "mtx-m.json").write_text(json.dumps({"model": "mtx-m", "signals": {sig: {
            "linear": {"C": 1}, "head": [{"seed": s, "n_b": 9, "eps_s_at_star": 0.6} for s in (1, 2)]}}}))
        marks = [{"examples": n, "val_loss": v, "n_b": 9, "eps_s_at_star": 0.6 + i / 10}
                 for i, (n, v) in enumerate(zip((1, 2, 3), losses))]
        (tmp / "len" / sig / "mtx-m.json").write_text(json.dumps({"model": "mtx-m", "signal": sig, "fits": {"1": marks, "2": marks},
                                                              "largest_difference_from_stored": diff}))
    return ["--fits", str(tmp / "fits"), "--length", str(tmp / "len"), "--out", str(tmp / "out")]


def test_the_lowest_validation_loss_is_taken_and_the_rest_kept(tmp_path):
    assert ML.main(files(tmp_path)) == 0
    v = json.loads((tmp_path / "out/xbs/mtx-m.json").read_text())["signals"]["xbs"]
    assert [(h["seed"], h["examples"], h["eps_s_at_star"]) for h in v["head"]] == [(1, 2, 0.7), (2, 2, 0.7)]
    assert v["linear"] == {"C": 1} and v["head_samples_max"] == 3


@pytest.mark.parametrize("kw,match", [({"losses": (0.55, 0.50, 0.49)}, "last length"), ({"diff": 1e-2}, "stored fit back")])
def test_a_fit_too_short_or_not_reproduced_stops_and_writes_nothing(tmp_path, kw, match):
    with pytest.raises(SystemExit, match=match):
        ML.main(files(tmp_path, **kw))
    assert not (tmp_path / "out").exists()
