"""Which file each step reads: the extraction job's own bash loop (validation is val.parquet, test is test.parquet), and the benchmark subsets'
validation jets (from the benchmark's validation file)."""
import importlib.util
import pathlib
import subprocess

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_the_extraction_job_names_each_file_after_its_split(tmp_path):
    import yaml
    B = _load("build_jc2bal_jobs_r", "scripts/build_jc2bal_jobs.py")
    c = yaml.safe_load(B.extract_spec("mtx-s9.99", 1)[1])["spec"]["template"]["spec"]["containers"][0]
    script = next(x for x in [*c.get("command", []), *c.get("args", [])] if "extract ()" in x)
    body = script[script.index("extract () {"):script.index("touch ")].replace(B.LP_BAL, str(tmp_path / "out"))
    head = 'MODEL=m; RUN_DIR=r; RUNG=L188; K=188; REG=0; CKPTS=best70; VARIANTS="itop"\npython3 () { echo "$@"; }\n'
    calls = [a.split() for a in subprocess.run(["bash", "-euc", head + body], capture_output=True, text=True, check=True).stdout.splitlines()]
    got = {a[a.index("--out") + 1].removeprefix(f"{tmp_path}/out/m/"): a[a.index("--data-test") + 1] for a in calls}
    want = {f"jc2bal/train_N{n}": f"{B.BAL}/train_N{n}_s1.parquet" for n in (1000, 10000, 100000, 1000000)}
    want |= {"jc2bal/val": f"{B.BAL}/val.parquet", "jc2bal/test": f"{B.BAL}/test.parquet", "jc2bal_pairs/train": f"{B.BAL}/pairs_train.parquet",
             "jc2bal_pairs/test": f"{B.BAL}/{B.PAIRS_TEST_PARTS[0]}"}
    assert got == want


def test_the_top_validation_jets_come_from_the_validation_file(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    M = _load("make_subsets_r", "experiments/FT/make_subsets.py")
    src = tmp_path / "src"
    src.mkdir()
    r = np.random.default_rng(0)
    for k, (f, n) in enumerate((("top_train", 4000), ("top_val", 1000), ("top_test", 1000))):
        pq.write_table(pa.table({"label": r.permutation(np.arange(n) % 2), "id": np.arange(n) + 10_000 * k}), src / f"{f}.parquet")
    M.build_bench("top", str(src), tmp_path / "o", [100, 1000], [1], 500, skip_existing=False)
    ids = lambda f: pq.read_table(tmp_path / "o" / f)["id"].to_numpy()  # noqa: E731
    val, train = ids("val.parquet"), ids("train_N1000_s1.parquet")
    assert val.size == 500 and (val // 10_000 == 1).all() and (train // 10_000 == 0).all()
