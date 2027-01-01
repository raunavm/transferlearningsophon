"""Recompute the means, spreads and differences of the paper from the tabulated runs.

Python 3.9 or later, standard library only:  python3 reproduce.py
"""
import csv
from math import hypot
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
NESTED = ("188 classes", "162 classes", "43 classes", "17 classes")
RANDOM, FLAVOR = "17 classes (random)", tuple(
    "17 classes, four-quark decays " + s for s in ("in one label", "split at random", "split by b quarks"))
MASS, MATCHING, NO_LABELS, SCRATCH = " + mass target", " + matching", "self-supervised", "trained from scratch"


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def blocks():
    """{(quantity, readout, training jets): {label set: values in the order of the runs}}, file order."""
    out = {}
    for r in rows("measurements.csv"):
        values = out.setdefault((r["quantity"], r["readout"], r["training_jets"]), {}).setdefault(r["label_set"], [])
        assert int(r["run"]) == len(values) + 1
        values.append(float(r["value"]))
    return out


def differences(sets):
    """(name, mean, standard deviation): the two standard deviations add in quadrature, as in the paper's rule for a significant
    difference (without the part of the test jets). The nested label sets share their seeds, so for them also the mean and
    the standard deviation of the differences between equal runs, as in the lower panels of the accuracy figure."""
    nested = [(a, b) for i, a in enumerate(NESTED) for b in NESTED[i + 1:]]
    pairs = nested + [(NESTED[0], RANDOM), (RANDOM, NESTED[3]), (NESTED[1] + MASS, NESTED[1]), (NESTED[3] + MASS, NESTED[3]),
                      (NESTED[0] + MATCHING, NESTED[0]), (NESTED[3] + MATCHING, NESTED[3]), (FLAVOR[2], FLAVOR[1]), (FLAVOR[2], FLAVOR[0]),
                      (NESTED[0], SCRATCH), (NESTED[3], SCRATCH), (NESTED[3], NO_LABELS), (NO_LABELS, SCRATCH)]
    for a, b in pairs:
        if a in sets and b in sets:
            yield f"{a} minus {b}", mean(sets[a]) - mean(sets[b]), hypot(stdev(sets[a]), stdev(sets[b]))
            if (a, b) in nested:
                d = [x - y for x, y in zip(sets[a], sets[b])]
                yield f"{a} minus {b}, equal runs", mean(d), stdev(d)


def summary():
    """(block, line, mean, standard deviation or None, number of runs) for every line of the output."""
    for key, sets in blocks().items():
        for a, v in sets.items():
            yield key, a, mean(v), stdev(v) if len(v) > 1 else None, len(v)
        for name, m, s in differences(sets):
            yield key, name, m, s, None
        if "rejection" in key[0]:
            for a, b in ((NESTED[0], NESTED[3]), (RANDOM, NESTED[3]), (NESTED[2], RANDOM), (NESTED[2], NESTED[3])):
                if a in sets and b in sets:
                    yield key, f"ratio {a} / {b}", mean(sets[a]) / mean(sets[b]), None, None


def check_maps():
    maps, columns = rows("label_maps.csv"), NESTED + tuple(f"{RANDOM} {i}" for i in range(1, 6)) + FLAVOR
    assert len(maps) == 188
    for name in columns:
        assert len({r[name] for r in maps}) == (int(name.split()[0]) if name[0].isdigit() else 17)
    for fine, coarse in zip(NESTED, NESTED[1:]):
        assert len({(r[fine], r[coarse]) for r in maps}) == len({r[fine] for r in maps})
    assert {r["sampling_group"] for r in maps} == {r["sampling_group"] for r in rows("sampling_groups.csv")}


def main():
    check_maps()
    last = None
    for key, name, m, s, n in summary():
        if key != last:
            quantity, readout, jets = key
            print(f"\n{quantity}\n  {readout}" + (f", {int(jets):,} training jets" if jets else ""))
            last = key
        print(f"    {name:62} {m:10.4f}" + (f" +/- {s:8.4f}" if s is not None else "") + (f"   n={n}" if n else ""))


if __name__ == "__main__":
    main()
