"""experiments/FT/stage_val_fixed.py: the fixed validation set is the source file's rows, in their order, with the
surplus taken from the most populous classes."""
import importlib.util
import json
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("stage_val_fixed", ROOT / "experiments/FT/stage_val_fixed.py")
sv = importlib.util.module_from_spec(s)
s.loader.exec_module(sv)


def test_the_surplus_comes_from_the_largest_classes_and_the_rows_keep_their_order(tmp_path):
    lab = np.random.default_rng(1).permutation(np.repeat([0, 1, 2, 3], [50, 40, 40, 7]))
    pq.write_table(pa.table({"label": lab, "id": np.arange(lab.size)}), tmp_path / "val.parquet")
    run = lambda: sv.main(["--src", str(tmp_path / "val.parquet"), "--label", "label", "--out", str(tmp_path / "f.parquet"), "--n", "100"])
    assert run() == 0
    t = pq.read_table(tmp_path / "f.parquet")
    ids, y = t["id"].to_numpy(), t["label"].to_numpy()
    assert np.bincount(y).tolist() == [31, 31, 31, 7]            # 137 -> 100: classes 0-2 cut to one level, class 3 whole
    assert (np.diff(ids) > 0).all() and np.array_equal(y, lab[ids])
    rec = json.loads((tmp_path / "f.json").read_text())
    assert sorted(ids.tolist() + rec["removed_rows"]) == list(range(lab.size)) and rec["rows"] == 100
    with pytest.raises(SystemExit, match="never rebuilt"):
        run()
