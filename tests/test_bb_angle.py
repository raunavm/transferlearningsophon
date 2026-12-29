"""The opening angle of the two b quarks from stored features (experiments/XBS/bb_angle.py)."""
import json
import math
import pathlib
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/XBS"))
sys.path.insert(0, str(ROOT / "tests"))
import bb_angle as A  # noqa: E402
import stage_xbx as S  # noqa: E402
from test_xbx_stage import _jets  # noqa: E402


def test_delta_r_wraps_in_phi_and_refuses_other_decays():
    d = A.delta_r([[5, -5], [-5, 5]], [[0.0, 0.3], [1.0, 1.0]], [[0.0, 0.4], [3.1, -3.1]])
    assert np.allclose(d, [0.5, 2 * math.pi - 6.2])
    for pid in ([[5, 5]], [[4, -4]]):
        with pytest.raises(SystemExit):
            A.delta_r(pid, [[0.0, 0.1]], [[0.0, 0.1]])
    assert A.bins(np.array([0.0, 0.0999, 0.1, 0.55, 0.9, 7])).tolist() == [0, 0, 1, 5, 9, 9]
    assert A.part_of(np.array([-1, 0, 3, 4, 5, 6, 11])).tolist() == [-1, 0, 0, 1, 2, 0, 2]


def _sample(path, rng, n, qcd=False):
    t = _jets(rng, n, 200 if qcd else 0)
    dr = rng.uniform(0, 1.2, n).astype(np.float32)
    if not qcd:
        for c, v in (("genpart_pid", [[5.0, -5.0]] * n), ("genpart_eta", [[0.0, float(x)] for x in dr]), ("genpart_phi", [[0.0, 0.0]] * n)):
            t = t.append_column(c, pa.array(v, pa.list_(pa.float32())))
        t = t.set_column(t.column_names.index("jet_eta"), "jet_eta", pa.array(dr))        # the staged jet carries its truth
    pq.write_table(t, path)


def test_labels_follow_the_staged_jets_and_a_fit_finds_them(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    sig = [str(tmp_path / f"s_{i:02d}.parquet") for i in range(12)]
    for f in sig:
        _sample(f, rng, 1500)
    q = str(tmp_path / "QCD_0.parquet")
    _sample(q, rng, 20000, qcd=True)
    monkeypatch.setattr(S, "jc2_files", lambda role, cls: [q])
    monkeypatch.setattr(S, "class_mask", lambda t, cls: pa.array(np.ones(t.num_rows, bool)))
    monkeypatch.setattr(S, "SHARD_ROWS", 3000)
    root, feats = tmp_path / "root", tmp_path / "feats"
    man = S.pair("xbb", root, n_train=6000, n_val=200, files=sig)
    lab = feats / "bb_angle/labels.npz"
    A.main(["labels", "--root", str(root), "--features", str(feats)])
    staged = pa.concat_tables([pq.read_table(root / "pairs/xbb" / s) for s in man["train_shards"]])
    y, truth = np.asarray(staged.column("xbx_class")), np.asarray(staged.column("jet_eta"))
    L = np.load(lab)
    assert len(man["train_shards"]) > 1 and np.array_equal(L["source"] >= 0, y == 1)
    assert np.allclose(L["dr"][y == 1], truth[y == 1], atol=1e-6) and np.isnan(L["dr"][y == 0]).all()
    def key(t):
        return list(zip(*(np.asarray(t.column(c)).tolist() for c in ("jet_energy", "jet_pt"))))
    src = {k: i for i, f in enumerate(sig) for k in key(pq.read_table(f))}
    assert [src[k] for k, one in zip(key(staged), y == 1) if one] == L["source"][y == 1].tolist()
    with pytest.raises(SystemExit, match="never overwritten"):
        A.main(["labels", "--root", str(root), "--features", str(feats)])

    monkeypatch.setattr(A, "EPOCHS", 20)
    monkeypatch.setattr(A, "BATCH", 128)
    monkeypatch.setattr(A.train, "__defaults__", (20, 1))
    for name, x in (("good", np.where(y == 1, truth, 0)), ("bad", rng.normal(size=y.size))):
        d = feats / name / "xbb/train/best70"
        d.mkdir(parents=True)
        np.save(d / "features.npy", np.stack([x, rng.normal(size=y.size)], 1).astype(np.float16))
        np.savez(d / "observers.npz", **{c: np.asarray(staged.column(c)) for c in A.CHECKED})
        (d / "manifest.json").write_text(json.dumps({"checkpoint_sha256": name}))
    A.main(["fit", "--models", "kinematics", "good", "bad", "absent", "--root", str(root), "--features", str(feats)])
    r = {m: json.loads((feats / f"bb_angle/class/{m}.json").read_text()) for m in ("kinematics", "good", "bad")}
    assert r["good"]["accuracy"] > 0.7 > 0.35 > r["bad"]["accuracy"] and not (feats / "bb_angle/class/absent.json").exists()
    assert sum(r["good"]["n"]) == 6000 and np.load(feats / "bb_angle/class/good.correct.npy").size == r["good"]["n"][2]
    # features of other jets, or in another order, are refused
    np.savez(feats / "bad/xbb/train/best70/observers.npz", **{c: np.asarray(staged.column(c))[::-1] for c in A.CHECKED})
    (feats / "bb_angle/class/bad.json").unlink()
    with pytest.raises(SystemExit, match="in order"):
        A.main(["fit", "--models", "bad", "--root", str(root), "--features", str(feats)])


def test_the_job_covers_every_model_once():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_xbx_ext_jobs as E
    text = E.finish("fit", E.angle_spec("mtx-xbx.3"))
    lines = [ln for ln in text.splitlines() if "bb_angle.py fit" in ln]
    names = [n for ln in lines if "--readout class" in ln for n in ln.split("--models ")[1].split(" ||")[0].split()]
    assert sorted(names) == sorted([m[0] for m in E.models() if "mpmcfm" not in m[0]] + ["kinematics"])
    assert "mtx-mpmcfm-s1" in "".join(ln for ln in lines if "--readout pooled" in ln)
