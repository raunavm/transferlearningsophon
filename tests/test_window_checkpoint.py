"""ft_v2.window_best: the highest validation accuracy of the last ten epochs, the first of a tie, equal to the run's own record."""
import json, pathlib, sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from experiments.FT import ft_v2


def run(tmp_path, stated, tie=False):
    (tmp_path / "metrics").mkdir()
    acc = {e: 0.30 + 0.001 * e for e in range(80)}
    acc.update({3: 0.9, 74: 0.5, 77: 0.5 if tie else 0.45, 71: 0.2})       # epoch 3 is best overall but outside the window
    for e, v in acc.items():
        (tmp_path / "metrics" / f"epoch-{e:03d}.json").write_text(json.dumps({"epoch": e, "selection": {"value": v}}))
    (tmp_path / "best_window_epoch.json").write_text(json.dumps({"epoch": stated, "window": [70, 79], "metric": "acc"}))
    return tmp_path


def test_highest_of_the_last_ten(tmp_path):
    got = ft_v2.window_best(run(tmp_path, 74))
    assert got["epoch"] == 74 and got["value"] == 0.5 and got["window"] == [70, 79]


def test_first_of_a_tie(tmp_path):
    assert ft_v2.window_best(run(tmp_path, 74, tie=True))["epoch"] == 74


@pytest.mark.parametrize("stated", [3, 71, 79])
def test_a_record_that_disagrees_stops(tmp_path, stated):
    with pytest.raises(SystemExit):
        ft_v2.window_best(run(tmp_path, stated))
