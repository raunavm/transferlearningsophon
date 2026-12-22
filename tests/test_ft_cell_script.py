"""The fine-tuning cell's own bash script (build_ft_budget_jobs.cell_script), run with stand-ins for its Python steps:
which weights are loaded and left out, which files train, select and test, which epoch is scored."""
import importlib.util
import json
import pathlib
import re
import subprocess

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("build_ft_budget_jobs", ROOT / "scripts/build_ft_budget_jobs.py")
BJ = importlib.util.module_from_spec(s)
s.loader.exec_module(BJ)

STUB = r"""#!/usr/bin/env python3
import json, os, pathlib, sys
a, T = sys.argv[1:], pathlib.Path(os.environ["STUB_ROOT"])
if a[:1] == ["-c"]:
    sys.argv = a[1:] and ["-c", *a[2:]]
    exec(a[1])
    sys.exit(0)
with (T / "calls.jsonl").open("a") as f:
    f.write(json.dumps([pathlib.Path(sys.argv[0]).name, *a]) + "\n")
name, opt = pathlib.Path(a[0]).name if a else "", lambda k: a[a.index(k) + 1]
if name == "ft_v2.py":
    p = pathlib.Path(opt("--link")); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("init"); pathlib.Path(str(p) + ".json").write_text("{}")
if name == "ft_weaver.py":
    run = pathlib.Path(opt("--model-prefix")).parent
    spe = opt("--steps-per-epoch") if "--steps-per-epoch" in a else "0"
    (run / "train.log").write_text(f"('steps_per_epoch', {spe})\n" + f"Processed {int(opt('--steps-per-epoch-val')) * int(opt('--batch-size'))} entries\n" * 500)
    print("Parameters with lr multiplied by")
    for e in range(12):
        (run / f"net_epoch-{e}_state.pt").write_text(f"epoch {e}")
    (run / "net_best_epoch_state.pt").write_text(os.environ.get("STUB_BEST", "epoch 7"))
if name == "early_stop.py":
    pathlib.Path(opt("--out")).write_text(json.dumps({"best_epoch": 7, "last_epoch": 11}))
if name == "extract_features.py":
    import numpy as np
    d = pathlib.Path(opt("--out")); d.mkdir(parents=True, exist_ok=True)
    (d / "scored").write_text(pathlib.Path(opt("--checkpoint")).read_text())
    for k in ("features", "logits", "label188"):
        np.save(d / f"{k}.npy", np.zeros(3))
"""


def run(tmp_path, cell, **env):
    """(return code, {script: argv}, the cell's directory); /data and /workspace are under tmp_path."""
    script = BJ.cell_script([cell])
    for d in ("/data", "/workspace"):
        script = re.sub(rf"(?<![\w.}}]){d}(?=[/ ])", str(tmp_path) + d, script)
    script = script.replace("df --output=pcent", "echo 1; true")
    b = tmp_path / "bin"
    b.mkdir()
    import sys
    for n in ("python3", "weaver"):
        (b / n).write_text(STUB.replace("#!/usr/bin/env python3", "#!" + sys.executable))
        (b / n).chmod(0o755)
    p = subprocess.run(["bash", "-c", "set -euo pipefail\n" + script], cwd=ROOT, capture_output=True, text=True, timeout=100,
                       env={"PATH": f"{b}:/usr/bin:/bin", "STUB_ROOT": str(tmp_path), "JOB_COMPLETION_INDEX": "0", "POD_NAME": "p",
                            "NODE_NAME": "n", "REPO_REF": "r", **env})
    calls = {}
    for c in map(json.loads, (tmp_path / "calls.jsonl").read_text().splitlines()):
        calls[pathlib.Path(c[1]).name] = c
    return p, calls, pathlib.Path(str(tmp_path) + cell["out"])


def opt(c, k):
    return c[c.index(k) + 1]


@pytest.mark.parametrize("task,n", (("jc2b", 30_000), ("top", 10_000)))
def test_a_pretrained_cell(tmp_path, task, n):
    cell = BJ.sizes_cell(task, "l188-s1", n, 2, "1e-3") if task == "jc2b" else BJ.fixed_cell(task, "l188-s1", n, 2, "1e-3")
    p, c, out = run(tmp_path, cell)
    assert p.returncode == 0 and (out / "DONE").exists(), p.stdout[-800:] + p.stderr[-800:]
    sub, _cfg, _k, _net, _tree, _sizes, test, _mem = BJ.TASKS[task]
    here = lambda path: str(tmp_path) + path  # noqa: E731
    r, w, x = c["ft_v2.py"], c["ft_weaver.py"], c["extract_features.py"]
    assert (opt(r, "--run-dir"), opt(r, "--rule")) == (here("/data/results/mtx_v2/mtx-l188-s1"), "best70")
    assert opt(w, "--load-model-weights") == opt(r, "--link") and opt(w, "--seed") == "2" and opt(w, "--start-lr") == "1e-3"
    assert opt(w, "--data-train") == here(f"{sub}/train_N{n}_s1.parquet")
    val = opt(w, "--data-val")
    assert val == here(cell["valf"] or f"{sub}/val_fixed.parquet") and val not in here(test) and "train" not in pathlib.Path(val).name
    # the output layers are left out of the load and get the higher rate, nothing else
    names = ["mod.fc.0.0.weight", "mod.fc.0.0.bias", "mod.fc.1.weight", "mod.fc.1.bias", "mod.cls_token", "mod.blocks.0.fc1.weight",
             "mod.cls_blocks.1.fc2.bias", "mod.embed.input_bn.weight", "mod.pair_embed.embed.0.weight", "mod.norm.weight"]
    pat, mult = eval(w[w.index("lr_mult") + 1])
    assert [bool(re.match(opt(w, "--exclude-model-weights"), v)) for v in names] == [True] * 4 + [False] * 6
    assert [bool(re.match(pat, v)) for v in names] == [True] * 4 + [False] * 6
    assert np.isclose(mult * 1e-3, 5e-3) and opt(w, "--lr-scheduler") == "none"
    assert opt(x, "--data-test") == here(test) and (out / "features" / "scored").read_text() == "epoch 7"
    assert (out / "net_best_epoch_state.pt").read_text() == "epoch 7"


def test_a_from_scratch_cell_loads_nothing(tmp_path):
    p, c, _ = run(tmp_path, BJ.fixed_cell("top", "", 10_000, 3, "1e-3"))
    assert p.returncode == 0, p.stdout[-800:] + p.stderr[-800:]
    w = c["ft_weaver.py"]
    assert "ft_v2.py" not in c and not {"--load-model-weights", "lr_mult", "--lr-scheduler"} & set(w) and opt(w, "--seed") == "3"


def test_a_kept_state_of_another_epoch_stops_the_cell(tmp_path):
    p, c, out = run(tmp_path, BJ.fixed_cell("top", "l188-s1", 10_000, 1, "1e-3"), STUB_BEST="epoch 6")
    assert p.returncode == 42 and "is not epoch 7" in p.stdout and not (out / "DONE").exists() and "extract_features.py" not in c
