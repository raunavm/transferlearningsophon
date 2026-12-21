"""The attentive probe (experiments/EVAL/attentive_probe.py) and its job kind (build_jc2bal_jobs.py attn).

A tiny trunk stand-in with an input BatchNorm, dropout, a trimmer and a class-attention block checks: the trunk's
parameters and BatchNorm statistics do not move while the probe trains; padded particles are never attended; the tap
reads the same tokens in weaver's two layouts; shapes; the epoch kept is the lowest validation cross-entropy. One test
runs the real Sophon network (skipped without weaver). The job-spec tests need neither.
"""
import importlib.util
import pathlib
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AP = _load("attentive_probe", "experiments/EVAL/attentive_probe.py")
C, K = 16, 5


class _ClsBlock(torch.nn.Module):
    def forward(self, x, x_cls=None, padding_mask=None):
        return x_cls


class _Part(torch.nn.Module):
    """ParT's shape where it matters: input BatchNorm, per-particle layers with dropout, a trimmer to the longest
    jet of the call, the class-attention blocks called with keyword arguments in either weaver layout, an output
    layer."""

    def __init__(self, seq_first: bool):
        super().__init__()
        self.seq_first = seq_first
        self.bn = torch.nn.BatchNorm1d(3)
        self.embed = torch.nn.Linear(3, C)
        self.drop = torch.nn.Dropout(0.5)
        self.cls_token = torch.nn.Parameter(torch.randn(1, 1, C))
        self.cls_blocks = torch.nn.ModuleList([_ClsBlock()])
        self.fc = torch.nn.Linear(C, 2)

    def forward(self, x, mask):
        p = int(mask.sum(-1).max())
        x, mask = x[:, :, :p], mask[:, :, :p]
        h = self.drop(self.embed(self.bn(x).transpose(1, 2)))
        pad = ~mask.squeeze(1).bool()
        cls = self.cls_token.expand(x.shape[0], 1, -1)
        if self.seq_first:
            h, cls = h.transpose(0, 1), cls.transpose(0, 1)
        out = self.cls_blocks[0](h, x_cls=cls, padding_mask=pad)
        return self.fc(out.reshape(x.shape[0], -1))


class _Trunk(torch.nn.Module):
    def __init__(self, seq_first=True):
        super().__init__()
        self.mod = _Part(seq_first)

    def forward(self, x, mask):
        return self.mod(x, mask)


def _batch(n=12, p=9, seed=0):
    """Inputs (features (n, 3, p), mask (n, 1, p)) with jets of 2..p real particles; padded inputs zero."""
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(2, p + 1, (n,), generator=g)
    lens[0] = p                                                      # the longest jet fills every slot
    mask = (torch.arange(p)[None, :] < lens[:, None]).float().unsqueeze(1)
    return [torch.randn(n, 3, p, generator=g) * mask, mask]


def _trunk(seq_first=True):
    torch.manual_seed(0)
    t = _Trunk(seq_first)
    t.mod.bn.running_mean.fill_(0.3)
    t.mod.bn.running_var.fill_(2.0)
    return AP.freeze(t)


def test_the_tap_reads_the_same_tokens_in_both_weaver_layouts():
    x = _batch()
    out = []
    for seq_first in (True, False):
        t = _trunk(seq_first)
        tap = AP.TokenTap(t)
        out.append(AP.trunk_tokens(t, tap, x, chunk=5))
    (a, pa), (b, pb) = out
    assert torch.equal(a, b) and torch.equal(pa, pb)
    assert a.shape == (12, 9, C) and pa.shape == (12, 9) and pa.dtype == torch.bool
    assert torch.equal(pa, ~x[1].squeeze(1).bool())                # padded = True, across chunks of other lengths
    assert bool((a[pa] == 0).all())                                  # padded tokens zeroed


def test_trunk_parameters_and_batchnorm_statistics_stay_fixed_while_the_probe_trains():
    t = _trunk()
    tap = AP.TokenTap(t)
    before = AP.state_hash(t)
    stats = {k: v.clone() for k, v in t.state_dict().items()}
    probe = AP.AttentiveProbe(dim=C, heads=4, n_classes=K)
    p0 = {k: v.clone() for k, v in probe.state_dict().items()}
    opt = AP.make_optimizer(probe, 1e-3, 1e-4)
    y = torch.arange(12) % K
    for seed in range(3):
        tok, pad = AP.trunk_tokens(t, tap, _batch(seed=seed), chunk=4)
        AP.train_step(probe, opt, tok, pad, y)
    assert AP.state_hash(t) == before
    for k, v in t.state_dict().items():
        assert torch.equal(v, stats[k]), k                           # running_mean/var, num_batches_tracked
    assert not t.training and not any(m.training for m in t.modules())
    assert not any(p.requires_grad for p in t.parameters())
    assert any(not torch.equal(v, p0[k]) for k, v in probe.state_dict().items())
    # the control: the same stand-in in train mode does move its BatchNorm statistics
    t.train()
    with torch.no_grad():
        t(*_batch())
    assert AP.state_hash(t) != before


def test_padded_particles_are_never_attended():
    torch.manual_seed(1)
    probe = AP.AttentiveProbe(dim=C, heads=4, n_classes=K).eval()
    tok = torch.randn(6, 7, C)
    pad = torch.zeros(6, 7, dtype=torch.bool)
    pad[:, 4:] = True
    pad[0, 1:] = True                                                # a jet with one particle
    other = tok.clone()
    other[pad] = 1e4 * torch.randn(int(pad.sum()), C)
    with torch.no_grad():
        assert torch.allclose(probe(tok, pad), probe(other, pad), rtol=1e-6, atol=1e-7)
    # end to end: changing the inputs of padded particles changes nothing
    t = _trunk()
    tap = AP.TokenTap(t)
    x = _batch()
    y = [x[0] + 50.0 * (1 - x[1]), x[1]]
    with torch.no_grad():
        za = probe(*AP.trunk_tokens(t, tap, x, chunk=5))
        zb = probe(*AP.trunk_tokens(t, tap, y, chunk=5))
    assert torch.equal(za, zb)


def test_output_shapes_and_the_default_probe():
    probe = AP.AttentiveProbe()
    tok, pad = torch.randn(3, 11, 128), torch.zeros(3, 11, dtype=torch.bool)
    assert probe(tok, pad).shape == (3, 188)
    names = {n.split(".")[0] for n, _ in probe.named_parameters()}
    assert names == {"query", "attn", "norm", "head"}
    assert probe.attn.num_heads == 8 and probe.attn.embed_dim == 128 and probe.query.shape == (1, 1, 128)


def test_fit_keeps_the_epoch_with_the_lowest_validation_cross_entropy():
    t = _trunk()
    tap = AP.TokenTap(t)
    before = AP.state_hash(t)
    x, mask = _batch(n=200, seed=4)
    y = (x[:, 0, 0] > 0).long().numpy() + 2 * (x[:, 1, 0] > 0).long().numpy()
    cache = {"x": x, "mask": mask}
    rows = np.arange(200)
    a = types.SimpleNamespace(epochs=4, batch_size=32, seed=1, lr=3e-2, weight_decay=1e-4, trunk_chunk=16)
    torch.manual_seed(1)
    probe = AP.AttentiveProbe(dim=C, heads=4, n_classes=K)
    rec = AP.fit(t, tap, probe, cache, ["x", "mask"], y.astype(np.int64), rows[:160], rows[160:], a,
                 torch.device("cpu"), log=lambda *s, **k: None)
    ces = [r["val_ce"] for r in rec["val_curve"]]
    assert len(ces) == 4 and rec["chosen_epoch"] == int(np.argmin(ces)) + 1
    with torch.no_grad():
        ce, _c, n, _z, _y = AP.evaluate(t, tap, probe, [([x[160:], mask[160:]], torch.from_numpy(y[160:]))], 16)
    assert ce / n == pytest.approx(min(ces), rel=1e-5)               # the probe left at the kept epoch
    assert AP.state_hash(t) == before


def test_the_real_sophon_trunk_stays_frozen_and_its_tokens_mean_is_the_pooled_readout():
    pytest.importorskip("weaver")
    from weaver.utils.data.config import DataConfig
    ex = _load("extract_features", "experiments/EVAL/extract_features.py")
    xv = _load("extract_v2", "experiments/EVAL/extract_v2.py")
    dc = DataConfig.load(str(ROOT / "configs/data/JetClassII_massreg.yaml"), load_observers=True)
    torch.manual_seed(0)
    model = AP.freeze(ex.build_model(dc, 1))
    args = ex.synthetic_batch(dc, 6, torch.device("cpu"))
    keep = (torch.arange(args[0].shape[-1])[None, :] < torch.tensor([3, 40, 7, 128, 20, 9])[:, None]).float()
    args = [a * keep.unsqueeze(1) for a in args[:-1]] + [keep.unsqueeze(1)]
    tap, pooled = AP.TokenTap(model), xv.PooledTap(model)
    before = AP.state_hash(model)
    probe = AP.AttentiveProbe()
    opt = AP.make_optimizer(probe, 1e-3, 1e-4)
    for _ in range(7):                                               # past the trimmer's five warm-up calls
        tok, pad = AP.trunk_tokens(model, tap, args, chunk=6)
        AP.train_step(probe, opt, tok, pad, torch.arange(6))
    assert AP.state_hash(model) == before
    assert tok.shape == (6, 128, 128) and torch.equal(pad, ~keep.bool())
    mean = tok.sum(1) / (~pad).sum(1, keepdim=True)
    assert torch.allclose(mean, pooled.buf, atol=1e-5)


# ------------------------------------------------------------------------------------------ the job kind
B = _load("build_jc2bal_jobs", "scripts/build_jc2bal_jobs.py")


def test_the_model_list_and_checkpoints():
    ms = B.attn_models()
    assert len(ms) == 33 and len({m for m, *_ in ms}) == 33
    by = {m: (run, k, reg, c) for m, run, k, reg, c in ms}
    assert by["mtx-l188-s1"] == ("mtx-l188-s1", 188, 0, "best70")
    assert by["mtx-l162mass-s1"] == ("mtx-l162mass-s1", 162, 1, "best70")
    assert by["initbn-s2"] == ("mtx-l188-s2", 0, 0, "init_bn")
    assert by["mtx-mpmcfm-s3"] == ("mtx-mpmcfm-s3", 0, 0, "best70")
    assert [m for m, *_ in B.attn_models(["init-s1", "mtx-r16q1-s2:bestval"])] == ["init-s1", "mtx-r16q1-s2"]
    assert B.attn_models(["init-s1"])[0][4] == "init" and B.attn_models(["mtx-r16q1-s2:bestval"])[0][4] == "bestval"
    with pytest.raises(SystemExit):
        B.attn_models(["mtx-nonsense-s1"])


def test_the_attn_job_spec():
    name, text = B.attn_spec("mtx-s9.99", 3, "64Gi")
    assert name == "jc2bal-attn-raunav" and "completions: 33" in text and "parallelism: 3" in text
    assert "backoffLimitPerIndex: 1" in text and 'nvidia.com/gpu: "1"' in text and 'memory: "64Gi"' in text
    assert "--branch mtx-s9.99 " in text and '[ "${USED}" -le 90 ]' in text and "-le 85" not in text
    assert "gpu.product" not in text and "OUT=/data/results/eval/v2_attn/${MODEL}" in text
    assert "experiments/EVAL/attentive_probe.py" in text and "--epochs 10" in text
    assert "/data/finetune/jc2_bal/train_N1000000_s1.parquet" in text and "/data/finetune/jc2_bal/test.parquet" in text
    assert f"--check-labels {B.ATTN_LABELS}" in text
    for m, run, k, reg, c in B.attn_models():
        assert f"MODEL={m}; RUN_DIR=/data/results/mtx_v2/{run}; K={k}; REG={reg}; CKPT={c};;" in text
    name, text = B.attn_spec("mtx-s9.99", 1, "64Gi", ["mtx-l188-s1"], smoke=True)
    assert name == "jc2bal-attn-smoke-raunav" and "completions: 1" in text and "--epochs 2" in text
    assert "train_N100000_s1.parquet" in text and "OUT=/data/results/eval/v2_attn/smoke/${MODEL}" in text
    with pytest.raises(SystemExit):
        B.attn_spec("mtx-s9.99", 1, "64Gi", ["mtx-l188-s1", "mtx-l188-s2"], smoke=True)


def test_the_attn_kind_from_the_command_line(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "OUT_DIR", tmp_path)
    assert B.main(["--tag", "mtx-s9.99", "attn", "--smoke", "--models", "mtx-l188-s1"]) == 0
    text = (tmp_path / "job-jc2bal-attn-smoke-raunav.yaml").read_text()
    assert 'memory: "64Gi"' in text and "MODEL=mtx-l188-s1;" in text
    assert B.main(["--tag", "mtx-s9.99", "pooledfit"]) == 0
    assert 'memory: "48Gi"' in (tmp_path / "job-jc2bal-pooled-fit-raunav.yaml").read_text()


def test_the_loader_hands_weaver_string_paths():
    """weaver 0.4.17 joins the file list as strings (dataset.py restart): a pathlib.Path broke the 18 Dec smoke."""
    src = (ROOT / "experiments" / "EVAL" / "attentive_probe.py").read_text()
    assert 'SimpleIterDataset({"_": [str(f) for f in files]}' in src
