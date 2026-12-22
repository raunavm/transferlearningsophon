"""experiments/EVAL/small_sample_pairs.py: the draws are disjoint, of the right size and repeatable."""
import importlib.util
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("small_sample_pairs", ROOT / "experiments/EVAL/small_sample_pairs.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_the_draws_are_disjoint_and_the_same_for_every_model():
    d = S.draws(100_000, 1000, S.DRAWS, [1, 2, 3])
    assert [x.size for x in d] == [500] * S.DRAWS and np.unique(np.concatenate(d)).size == 500 * S.DRAWS
    assert all(np.array_equal(a, b) for a, b in zip(d, S.draws(100_000, 1000, S.DRAWS, [1, 2, 3])))
    with pytest.raises(SystemExit):
        S.draws(2000, 1000, S.DRAWS, [1])
