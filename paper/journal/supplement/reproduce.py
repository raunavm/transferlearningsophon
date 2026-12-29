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
MASS = " + mass target"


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
    # the mass resolution, half the central 68% interval of the response over its median, in percent
    for key in [k for k in out if k[0] == "mass response, median"]:
        low, high = (out[("mass response, " + q,) + key[1:]] for q in ("q159", "q841"))
        out[("mass resolution (%)",) + key[1:]] = {
            a: [100 * (h - lo) / (2 * m) for lo, m, h in zip(low[a], v, high[a])] for a, v in out[key].items()}
    # the random groupings that give two decays one label, and those that keep them apart
    maps = {r["class_name"]: r for r in rows("label_maps.csv")}
    same = [maps["label_X_bb"][f"{RANDOM} {i}"] == maps["label_X_cc"][f"{RANDOM} {i}"] for i in range(1, 6)]
    for key in [k for k in out if k[0].startswith("X->bb vs X->cc, background rejection") and RANDOM in out[k]]:
        v = out[key][RANDOM]
        out[key][RANDOM + ", X->bb and X->cc share a label"] = [x for x, s in zip(v, same) if s]
        out[key][RANDOM + ", X->bb and X->cc apart"] = [x for x, s in zip(v, same) if not s]
    return out


def differences(sets, quantity=""):
    """(name, mean, standard deviation): runs of the nested label sets share a seed and are paired; for every other
    pair the two standard deviations add in quadrature."""
    pairs = [(NESTED[0], NESTED[1]), (NESTED[1], NESTED[2]), (NESTED[2], NESTED[3]), (NESTED[0], NESTED[2]),
             (NESTED[0], NESTED[3])]
    if "own classes" in quantity:      # each label set on its own classes: only the mass regression compares
        pairs = []
    for a, b in pairs:
        if a in sets and b in sets:
            d = [x - y for x, y in zip(sets[a], sets[b])]
            yield f"{a} minus {b}", mean(d), stdev(d)
    loose = [(NESTED[0], RANDOM), (RANDOM, NESTED[2]), (NESTED[1] + MASS, NESTED[1]), (NESTED[3] + MASS, NESTED[3]),
             (NESTED[0], "trained from scratch"), (NESTED[3], "self-supervised"), ("self-supervised", "trained from scratch")]
    if "own classes" in quantity:
        loose = [p for p in loose if MASS in p[0]]
    for a, b in loose:
        if a in sets and b in sets:
            yield f"{a} minus {b}", mean(sets[a]) - mean(sets[b]), hypot(stdev(sets[a]), stdev(sets[b]))


def summary():
    """(block, line, mean, standard deviation or None, number of runs) for every line of the output."""
    for key, sets in blocks().items():
        for a, v in sets.items():
            yield key, a, mean(v), stdev(v) if len(v) > 1 else None, len(v)
        for name, m, s in differences(sets, key[0]):
            yield key, name, m, s, None
        if "rejection" in key[0]:
            for a, b in ((NESTED[0], NESTED[3]), (RANDOM, NESTED[3]), (NESTED[2], RANDOM), (NESTED[2], NESTED[3])):
                if a in sets and b in sets:
                    yield key, f"ratio {a} / {b}", mean(sets[a]) / mean(sets[b]), None, None


def recall_changes():
    """(comparison, category, mean change of recall in percentage points, standard deviation, number of classes)."""
    table = rows("jetclass2_recall.csv")
    for coarse, base in ((NESTED[2], NESTED[0]), (NESTED[2], NESTED[1]), (NESTED[3], NESTED[0]), (NESTED[3], NESTED[1])):
        category = f"merged in {coarse}"
        for kind in sorted({r[category] for r in table}):
            part = [r for r in table if r[category] == kind]
            d = [mean(float(r[f"{coarse}, run {k}"]) - float(r[f"{base}, run {k}"]) for r in part) for k in (1, 2, 3)]
            yield f"{coarse} minus {base}", kind, mean(d), stdev(d), len(part)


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
    print("\nJetClass-II recall, linear probe on the class token, mean change by category (percentage points)")
    for step, kind, m, s, n in recall_changes():
        print(f"    {step + ', ' + kind:62} {m:10.4f} +/- {s:8.4f}   {n} classes")


if __name__ == "__main__":
    main()
