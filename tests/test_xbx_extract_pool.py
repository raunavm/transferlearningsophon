"""experiments/XBS/extract_pool.py: one pod extracts several models with the commands of their own specs."""
import os
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/XBS"))
sys.path.insert(0, str(ROOT / "scripts"))
import build_xbx_ext_jobs as E  # noqa: E402
import extract_pool as P  # noqa: E402


def finish(folder):
    for s in P.SPLITS:
        (folder / s / "best70").mkdir(parents=True)
        (folder / s / "best70/manifest.json").write_text("{}")
        (folder / s / "xbx.json").write_text("{}")


def test_every_model_runs_the_commands_of_its_own_spec():
    for m in E.models():
        stem = m[0].removeprefix("mtx-")
        text = P.script(stem)
        assert P.run_name(stem) == m[0] and f"--run-dir /data/results/mtx_v2/{m[1]}" in text or "init" in stem
        assert text.count("\nextract x") + text.count("\nextract qcd") == 7 and f"--checkpoints {m[5]}" in text and "git clone" not in text


def test_a_claim_is_exclusive_until_it_is_stale(tmp_path):
    lock = tmp_path / "locks/a"
    assert P.claim(lock) and not P.claim(lock)
    os.utime(lock, (time.time() - P.STALE - 5,) * 2)
    assert P.claim(lock) and not P.claim(lock)


def test_two_workers_share_the_list_and_a_failure_does_not_stop_the_rest(tmp_path, monkeypatch):
    ran = tmp_path / "ran"
    root = tmp_path / "root"
    finish(root / "done")
    monkeypatch.setattr(P, "run_name", lambda m: m)
    monkeypatch.setattr(P, "LINE", 1.0)
    body = "mkdir -p {r}/{m}; echo {m} >> {ran}; sleep 0.2; " + "".join(
        "mkdir -p {r}/{m}/" + s + "/best70; touch {r}/{m}/" + s + "/xbx.json {r}/{m}/" + s + "/best70/manifest.json; " for s in P.SPLITS)
    monkeypatch.setattr(P, "script", lambda m: "exit 42" if m == "bad" else body.format(r=root, m=m, ran=ran))
    failed = []
    t = [threading.Thread(target=P.work, args=(["done", "a", "bad", "b", "c"], tmp_path / "locks", failed, root, 0.05)) for _ in range(2)]
    [x.start() for x in t]
    [x.join() for x in t]
    assert sorted(ran.read_text().split()) == ["a", "b", "c"] and set(failed) == {"bad"}
    assert not list((tmp_path / "locks").iterdir())


def test_the_pool_spec_holds_every_open_model_and_enough_memory():
    text = E.pool_spec("mtx-xbx.2", ["r16q1-s2", "l162-s1"], 3)
    d = E.yaml.safe_load(text)
    c = d["spec"]["template"]["spec"]["containers"][0]
    assert d["spec"]["completions"] == d["spec"]["parallelism"] == 3 and d["spec"]["completionMode"] == "Indexed"
    assert "extract_pool.py --at-once 2 --models r16q1-s2 l162-s1" in c["args"][0] and '--branch "mtx-xbx.2"' in c["args"][0]
    assert c["resources"]["requests"] == c["resources"]["limits"] and c["resources"]["requests"]["memory"] == "44Gi"
