#!/usr/bin/env python3
"""Ledger 38 E8: the X->bb vs X->cc jets of the class-pair sets, staged alone so their pooled tokens can be extracted
without reading the other six pairs' jets. The rows are exactly those of pairs_index.npz's bb_vs_cc (train: signal and
background; test: signal and background, rows into pairs_test_part0..2 read in order), kept in file order.

Writes <bal>/pairs_bbcc_train.parquet, pairs_bbcc_test.parquet and pairs_bbcc_index.npz (train_rows, test_rows: the
original row of each staged row, ascending), each written atomically; a file that exists is left alone.

    python3 experiments/EVAL/stage_bbcc_pairs.py --bal /data/finetune/jc2_bal
"""
from __future__ import annotations

import argparse
import os
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PAIR = "bb_vs_cc"
TEST_PARTS = ("pairs_test_part0.parquet", "pairs_test_part1.parquet", "pairs_test_part2.parquet")


def wanted(index: dict, split: str) -> np.ndarray:
    rows = np.concatenate([index[f"{split}/{PAIR}/signal"], index[f"{split}/{PAIR}/background"]]).astype(np.int64)
    if np.unique(rows).size != rows.size:
        raise SystemExit(f"FATAL: {split}/{PAIR}: a row is both signal and background")
    return np.sort(rows)


def subset(files: list[pathlib.Path], rows: np.ndarray, out: pathlib.Path) -> int:
    """Write the rows (global indices over the files read in order) of files into out; returns the rows written."""
    tmp = out.with_suffix(".tmp.parquet")
    writer, offset, n = None, 0, 0
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=65536):
            lo, hi = offset, offset + batch.num_rows
            take = rows[(rows >= lo) & (rows < hi)] - lo
            if take.size:
                t = pa.Table.from_batches([batch]).take(pa.array(take))
                writer = writer or pq.ParquetWriter(tmp, t.schema)
                writer.write_table(t)
                n += take.size
            offset = hi
    if writer is None or n != rows.size or rows.max() >= offset:
        raise SystemExit(f"FATAL: {out}: {n} of {rows.size} rows found in {offset}")
    writer.close()
    os.replace(tmp, out)
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bal", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    z = np.load(a.bal / "pairs_index.npz")
    index = {k: z[k] for k in z.files}
    rows = {"train": wanted(index, "train"), "test": wanted(index, "test")}
    files = {"train": [a.bal / "pairs_train.parquet"], "test": [a.bal / p for p in TEST_PARTS]}
    for split in ("train", "test"):
        out = a.bal / f"pairs_bbcc_{split}.parquet"
        if out.exists():
            print(f"{out} exists")
            continue
        print(f"{out}: {subset(files[split], rows[split], out)} rows", flush=True)
    idx = a.bal / "pairs_bbcc_index.npz"
    if not idx.exists():
        np.savez(a.bal / "pairs_bbcc_index.tmp.npz", train_rows=rows["train"], test_rows=rows["test"])
        os.replace(a.bal / "pairs_bbcc_index.tmp.npz", idx)
    print("STAGE BBCC COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
