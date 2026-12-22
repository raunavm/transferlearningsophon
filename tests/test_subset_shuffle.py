"""make_subsets.nested_prefixes: sizes are prefixes of ONE shuffle, never of the pool's own (class-ordered) order."""
import pathlib, sys

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from experiments.FT import make_subsets as ms


def test_prefixes_of_one_shuffle():
    n = 10_000
    pool = pa.table({"i": np.arange(n), "label": np.repeat(np.arange(10), n // 10)})      # ordered by class
    out = ms.nested_prefixes(pool, [300, 1000, n], np.random.default_rng(1))
    i = {k: v.column("i").to_numpy() for k, v in out.items()}
    assert {k: len(v) for k, v in i.items()} == {300: 300, 1000: 1000, n: n}
    assert np.array_equal(i[1000][:300], i[300]) and np.array_equal(i[n][:1000], i[1000])
    assert np.array_equal(np.sort(i[n]), np.arange(n)) and not np.array_equal(i[n], np.arange(n))
    count = np.bincount(out[1000].column("label").to_numpy(), minlength=10)
    assert count.min() > 60 and count.max() < 140                                        # every class, near its share
