"""The flow-matching masked-particle model (experiments/MTX/mpm_cfm.py; option H, docs/ops/ssl_redecision_1219.txt).

No GPU and no weaver: the targets and their lifetime signs against jetssl's own function (vendored verbatim below), the
quantile transform, the heads, the toy coin-flip-sign target (L1 learns nothing, flow matching learns |a|), the detached
diagnostic head and the deterministic validation loss. The end-to-end run through pretrain_v2 is in
tests/test_pretrain_v2.py (it needs the image's weaver 0.4.17).
"""
import csv
import importlib.util
import math
import pathlib
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
pytest.importorskip("tqdm")                    # mpm.py imports it at the top

ROOT = pathlib.Path(__file__).resolve().parents[1]
MTX = ROOT / "experiments" / "MTX"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cfm = _load("_mpm_cfm_test", MTX / "mpm_cfm.py")
NAMES = [v[0] for v in yaml.safe_load((ROOT / "configs/arms/L188.yaml").read_text())["inputs"]["pf_features"]["vars"]]


# ------------------------------------------------------------------ jetssl's lifetime_signing, verbatim
# github.com/mattcleigh/jetssl src/setup/root_utils.py (HEAD read 19 Dec 2026). The `vector` package is not in the
# image; _vector below is the part of its API the function uses: array({"pt", "eta", "phi"}) and array({"x", "y",
# "z"}) as cartesian 3-vectors (px = pt cos phi, py = pt sin phi, pz = pt sinh eta), cross, dot and negation.
class _V:
    def __init__(self, a):
        self.a = a

    def cross(self, o):
        return _V(np.cross(self.a, o.a))

    def dot(self, o):
        return (self.a * o.a).sum(-1)

    def __neg__(self):
        return _V(-self.a)


def _array(d):
    if "pt" in d:
        pt, eta, phi = np.broadcast_arrays(d["pt"], d["eta"], d["phi"])
        return _V(np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], -1))
    return _V(np.stack(np.broadcast_arrays(d["x"], d["y"], d["z"]), -1))


vector = types.SimpleNamespace(array=_array)


def lifetime_signing(
    d0: np.ndarray,
    z0: np.ndarray,
    tracks: np.ndarray,
    jets: np.ndarray,
    is_centered: bool = False,
) -> np.ndarray:
    """Change to the lifetime signing convention for the impact parameters.

    See the DIPS paper for details:
    https://cds.cern.ch/record/2718948/files/ATL-PHYS-PUB-2020-014.pdf
    """
    # Break the tracks and jets into their components
    trk_pt = tracks[..., 0]
    trk_eta = tracks[..., 1]
    trk_phi = tracks[..., 2]
    jet_pt = jets[..., 0:1]  # Slice allows for broadcasting
    jet_eta = jets[..., 1:2]
    jet_phi = jets[..., 2:3]

    # If the track coordinates are centered this must be undone
    if is_centered:
        trk_eta = trk_eta + jet_eta
        trk_phi = trk_phi + jet_phi

    # Create the vectors needed for the cross product
    trk = vector.array({"pt": trk_pt, "eta": trk_eta, "phi": trk_phi})
    jet = vector.array({"pt": jet_pt, "eta": jet_eta, "phi": jet_phi})
    dm = vector.array({
        "x": d0 * np.cos(trk_phi - np.pi / 2),
        "y": d0 * np.sin(trk_phi - np.pi / 2),
        "z": z0,
    })

    # Apply the signs using the formula from Rachel's code
    signed_d0 = np.abs(d0) * np.sign((jet.cross(trk)).dot(trk.cross(-dm)))
    signed_z0 = np.abs(z0) * np.sign(z0 * (jet_eta - trk_eta))

    return signed_d0, signed_z0


def test_the_vector_stand_in_is_the_vector_packages_cartesian_algebra():
    vec = pytest.importorskip("vector")
    rng = np.random.default_rng(0)
    a = {"pt": rng.uniform(1, 9, 50), "eta": rng.normal(0, 1.5, 50), "phi": rng.uniform(-3, 3, 50)}
    b = {"x": rng.normal(size=50), "y": rng.normal(size=50), "z": rng.normal(size=50)}
    real = vec.array(a).cross(-vec.array(b))
    mine = _array(a).cross(-_array(b))
    np.testing.assert_allclose(np.stack([real.x, real.y, real.z], -1), mine.a, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(vec.array(a).dot(vec.array(b)), _array(a).dot(_array(b)), rtol=1e-10)


# ------------------------------------------------------------------ synthetic jets in absolute coordinates
def _jets(n=64, p=20, seed=0):
    """Absolute tracks around jet axes with both signs of jet_eta: pt, eta, phi per particle, d0, z0, the real-particle
    mask, and the jet axis as the sum of the real particles' momenta."""
    rng = np.random.default_rng(seed)
    jet_eta = rng.uniform(-2.4, 2.4, n)
    jet_eta[: n // 2] = -np.abs(jet_eta[: n // 2])
    jet_phi = rng.uniform(-np.pi, np.pi, n)
    eta = jet_eta[:, None] + rng.normal(0, 0.25, (n, p))
    phi = jet_phi[:, None] + rng.normal(0, 0.25, (n, p))
    pt = rng.exponential(10, (n, p)) + 0.5
    real = np.arange(p)[None, :] < rng.integers(3, p + 1, n)[:, None]
    d0 = rng.normal(0, 0.3, (n, p)) * rng.choice([1.0, 5.0], (n, p))
    z0 = rng.normal(0, 0.3, (n, p))
    mom = np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], -1) * real[..., None]
    axis = mom.sum(1)                                                     # (n, 3)
    a_pt, a_phi = np.hypot(axis[:, 0], axis[:, 1]), np.arctan2(axis[:, 1], axis[:, 0])
    a_eta = np.arcsinh(axis[:, 2] / a_pt)
    return dict(pt=pt, eta=eta, phi=phi, d0=d0, z0=z0, real=real, mom=mom, axis=axis,
                jet=np.stack([a_pt, a_eta, a_phi], -1), jet_eta_label=jet_eta)


def test_our_signs_are_jetssls_on_absolute_coordinates():
    j = _jets()
    want_d0, want_z0 = lifetime_signing(j["d0"], j["z0"], np.stack([j["pt"], j["eta"], j["phi"]], -1), j["jet"])
    s_d0, s_z0 = cfm.lifetime_signs(torch.from_numpy(j["d0"]), torch.from_numpy(j["z0"]), torch.from_numpy(j["mom"]),
                                    torch.from_numpy(j["axis"])[:, None, :].expand(*j["mom"].shape))
    r = j["real"]
    np.testing.assert_array_equal((np.abs(j["d0"]) * s_d0.numpy())[r], want_d0[r])
    np.testing.assert_array_equal((np.abs(j["z0"]) * s_z0.numpy())[r], want_z0[r])
    # both signs occur: the test is not passed by a constant
    assert 0.1 < (want_d0[r] > 0).mean() < 0.9 and 0.1 < (want_z0[r] > 0).mean() < 0.9


def test_jetssls_centred_path_on_jetclass2s_flipped_deta_mirrors_the_negative_eta_jets():
    """JetClass-II stores part_deta = (eta - jet_eta) * sign(jet_eta) (scripts/stage_downstream.py). jetssl's
    is_centered=True path on it gets every dz sign of a jet with jet_eta < 0 wrong and none of the others; on the
    unflipped difference it is the absolute answer. This is why mpm_cfm signs from the lorentz vectors."""
    j = _jets(seed=1)
    jet = j["jet"]
    tracks = np.stack([j["pt"], j["eta"], j["phi"]], -1)
    want = lifetime_signing(j["d0"], j["z0"], tracks, jet)
    centred = np.stack([j["pt"], j["eta"] - jet[:, 1:2], j["phi"] - jet[:, 2:3]], -1)
    for got, w in zip(lifetime_signing(j["d0"], j["z0"], centred, jet, is_centered=True), want):
        np.testing.assert_allclose(got, w)
    flipped = centred.copy()
    flipped[..., 1] *= np.sign(jet[:, 1:2])
    _, dz = lifetime_signing(j["d0"], j["z0"], flipped, jet, is_centered=True)
    neg, r = jet[:, 1] < 0, j["real"]
    assert (np.sign(dz) != np.sign(want[1]))[neg[:, None] & r].all()
    assert (np.sign(dz) == np.sign(want[1]))[~neg[:, None] & r].all()


def _inputs(j, seed=0):
    """The trunk's inputs for the jets of _jets: pf_features (N, 17, P) as the arm config delivers them (part_d0 =
    tanh d0, part_deta FLIPPED as in JetClass-II) and pf_vectors scaled by 500 / jet_pt."""
    rng = np.random.default_rng(seed)
    n, p = j["pt"].shape
    x = np.zeros((n, len(NAMES), p), dtype=np.float32)
    f = {k: NAMES.index(k) for k in NAMES}
    jet_pt = j["jet"][:, 0:1]
    x[:, f["part_pt_scale_log"]] = np.log(j["pt"] * 500 / jet_pt)
    x[:, f["part_deta"]] = (j["eta"] - j["jet_eta_label"][:, None]) * np.sign(j["jet_eta_label"][:, None])
    x[:, f["part_dphi"]] = j["phi"] - np.arctan2(j["axis"][:, 1], j["axis"][:, 0])[:, None]
    x[:, f["part_d0"]] = np.tanh(j["d0"])
    x[:, f["part_dz"]] = np.tanh(j["z0"])
    x[:, f["part_d0err"]] = rng.uniform(0, 1, (n, p))
    x[:, f["part_dzerr"]] = rng.uniform(0, 1, (n, p))
    x[:, f["part_isChargedHadron"]] = 1.0
    x[:, f["part_charge"]] = 1.0
    x *= j["real"][:, None, :]
    v = np.concatenate([j["mom"], np.linalg.norm(j["mom"], axis=-1, keepdims=True)], -1) * (500 / jet_pt)[..., None]
    v = np.where(j["real"][..., None], v, v[:, :1, :])              # padded slots hold copies (pad_mode wrap)
    mask = j["real"][:, None, :].astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(v.transpose(0, 2, 1).astype(np.float32)), torch.from_numpy(mask)


def test_the_targets_sign_from_the_lorentz_vectors_and_keep_the_inputs_conventions():
    j = _jets(seed=2)
    x, v, mask = _inputs(j)
    tidx = cfm.target_index(NAMES)
    raw = cfm.raw_targets(x, v, cfm.jet_momentum(v, mask), tidx).numpy()           # (N, P, 7)
    want_d0, want_z0 = lifetime_signing(j["d0"], j["z0"], np.stack([j["pt"], j["eta"], j["phi"]], -1), j["jet"])
    r = j["real"]
    np.testing.assert_allclose(raw[..., cfm.D0][r], (np.sign(want_d0) * np.abs(np.tanh(j["d0"])))[r], atol=1e-6)
    np.testing.assert_allclose(raw[..., cfm.DZ][r], (np.sign(want_z0) * np.abs(np.tanh(j["z0"])))[r], atol=1e-6)
    xd = x.double().numpy()
    for c, name in enumerate(cfm.TARGET_VARS):
        if c in (1, 2):                                                  # deta, dphi: the input, clipped to the jet
            np.testing.assert_allclose(raw[..., c][r], np.clip(xd[:, NAMES.index(name)], -0.8, 0.8)[r])
        elif c not in cfm.SIGNED:
            np.testing.assert_allclose(raw[..., c][r], xd[:, NAMES.index(name)][r])
    # the jet axis ignores padded slots (pad_mode wrap fills them with copies of real particles)
    np.testing.assert_allclose(cfm.jet_momentum(v, mask).numpy(), j["axis"] * (500 / j["jet"][:, 0:1]), rtol=1e-5)


def test_a_missing_target_input_is_refused():
    with pytest.raises(RuntimeError, match="part_dz"):
        cfm.target_index([n for n in NAMES if n != "part_dz"])


# ------------------------------------------------------------------ quantile table
def _raw_table(n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    raw = np.stack([rng.normal(1.5, 0.8, n), rng.uniform(-0.8, 0.8, n), rng.normal(0, 0.3, n),
                    np.tanh(rng.laplace(0, 0.05, n)), rng.uniform(0, 1, n), np.tanh(rng.laplace(0, 0.1, n)),
                    rng.uniform(0, 1, n)], -1)
    raw[rng.uniform(size=n) < 0.4, 3:] = np.nan                       # neutral rows: no impact parameters
    return raw


def test_the_quantile_transform_maps_to_a_unit_normal_and_back():
    raw = _raw_table()
    q, refs = cfm.fit_quantiles(raw)
    assert q.shape == (7, 500) and (np.diff(q, axis=1) >= 0).all()
    qt = cfm.QuantileTransform(q, refs)
    x = torch.from_numpy(np.nan_to_num(raw, nan=0.0))
    z = qt.transform(x)
    ok = ~np.isnan(raw)
    for c in range(7):
        zc = z[:, c].numpy()[ok[:, c]]
        assert abs(zc.mean()) < 0.02 and abs(zc.std() - 1) < 0.03, c
    back = qt.inverse(z).numpy()
    inside = ok & (raw >= q[:, 0]) & (raw <= q[:, -1])
    np.testing.assert_allclose(back[inside], raw[inside], rtol=1e-6, atol=1e-6)
    # beyond the fitted range: the clip of sklearn's transform, the ends of the table back
    out = qt.transform(torch.from_numpy(q[:, [0]].T - 1.0))
    assert torch.allclose(qt.inverse(out), torch.from_numpy(q[:, [0]].T))


def test_the_quantile_transform_is_sklearns():
    pre = pytest.importorskip("sklearn.preprocessing")
    raw = _raw_table(n=20_000, seed=3)
    sk = pre.QuantileTransformer(output_distribution="normal", n_quantiles=500, subsample=len(raw) + 1).fit(raw)
    q, refs = cfm.fit_quantiles(raw)
    np.testing.assert_allclose(q.T, sk.quantiles_, rtol=1e-12, atol=1e-12)
    probe = np.nan_to_num(_raw_table(n=5_000, seed=4), nan=0.0)
    qt = cfm.QuantileTransform(q, refs)
    np.testing.assert_allclose(qt.transform(torch.from_numpy(probe)).numpy(), sk.transform(probe), atol=1e-6)
    z = np.random.default_rng(5).normal(size=(5_000, 7))
    np.testing.assert_allclose(qt.inverse(torch.from_numpy(z)).numpy(), sk.inverse_transform(z), atol=1e-6)


def test_the_table_is_used_only_with_its_pinned_sha256(tmp_path):
    q, refs = cfm.fit_quantiles(_raw_table(n=5_000))
    path = tmp_path / "q.npz"
    sha = cfm.write_table(path, q, refs, n_rows=np.ones(7))
    got, _ = cfm.load_table(str(path), sha)
    np.testing.assert_array_equal(got, q)
    for bad in ((str(path), "0" * 64), (str(path), None), (None, sha)):
        with pytest.raises(SystemExit) as e:
            cfm.load_table(*bad)
        assert e.value.code == cfm.EXIT_HALT


def test_the_fit_records_the_share_of_rows_at_the_tables_ends():
    """Audit S6: saturated tanh(dz) (= 1 exactly) and clipped errors pile up at q[-1], where the transform sends them all
    to the clip value; the fit records that share per target."""
    cq = _load("_cfm_quantiles_test", MTX / "cfm_quantiles.py")
    raw = _raw_table(n=20_000, seed=8)
    sat = np.random.default_rng(9).uniform(size=len(raw)) < 0.01
    raw[sat & ~np.isnan(raw[:, cfm.DZ]), cfm.DZ] = 1.0
    q, _ = cfm.fit_quantiles(raw)
    ends = cq.end_shares(raw, q, cfm)
    assert set(ends) == set(cfm.TARGETS) and q[cfm.DZ, -1] == 1.0
    dz = raw[:, cfm.DZ][~np.isnan(raw[:, cfm.DZ])]
    assert ends["dz"]["share_at_last"] == pytest.approx(np.mean(dz == 1.0)) and ends["dz"]["share_at_last"] > 0.005
    assert ends["dz"]["rows"] == len(dz) and ends["pt"]["rows"] == len(raw)
    for name in ("pt", "deta", "d0"):                 # continuous: only the extreme row itself sits at each end
        assert ends[name]["share_at_first"] <= 2 / ends[name]["rows"] and ends[name]["share_at_last"] <= 2 / ends[name]["rows"]


# ------------------------------------------------------------------ heads
def _table():
    q, refs = cfm.fit_quantiles(_raw_table(n=20_000, seed=6))
    return q, refs


def test_the_head_shapes_and_the_ema_copy():
    q, _ = _table()
    head = cfm.CFMHead(dec_dim=32)
    assert head.mlp[0].in_features == 7 + cfm.TIME_DIM + cfm.CTXT_DIM and head.mlp[-1].out_features == 7
    assert sum(isinstance(m, torch.nn.Linear) for m in head.mlp) == cfm.N_BLOCKS + 1
    assert head.mlp[0].out_features == cfm.HIDDEN == 256                   # the paper's width (Sec. 4.1)
    # the EMA copy is buffers only: no optimizer state, no gradient, saved and resumed with the model
    assert not any(n.startswith("ema.") for n, _ in head.named_parameters())
    assert any(n.startswith("ema.") for n in head.state_dict())
    c = head.ctxt(torch.randn(10, 32))
    assert head.velocity(torch.randn(10, 7), torch.rand(10, 1), c).shape == (10, 7)
    assert head.generate(torch.randn(10, 7), c).shape == (10, 7)
    w0 = head.ema[0].weight.clone()
    with torch.no_grad():
        head.mlp[0].weight.add_(1.0)
    head.ema_update()
    torch.testing.assert_close(head.ema[0].weight, w0 + (1 - cfm.EMA_DECAY) * 1.0)
    diag = cfm.DiagHead(32, q)
    outs = diag(torch.randn(10, 32))
    assert [o.shape[1] for o in outs] == diag.sizes and len(outs) == 7


def test_signed_bins_mirror_about_zero_and_fold_to_the_absolute_value():
    q, _ = _table()
    diag = cfm.DiagHead(8, q)
    raw = torch.from_numpy(np.nan_to_num(_raw_table(n=3_000, seed=7), nan=0.0))
    b = diag.bins(raw)
    for c in range(7):
        assert int(b[:, c].min()) >= 0 and int(b[:, c].max()) < diag.sizes[c]
    for c in cfm.SIGNED:
        k = diag.edges(c).numel()
        v = raw[:, c]
        assert ((b[:, c] > k) == (v > 0)).all()
        mirrored = diag.bins(-raw)[:, c]
        nz = v != 0
        assert torch.equal(cfm.fold_bins(b[nz, c], k), cfm.fold_bins(mirrored[nz], k))
        lp = torch.log_softmax(torch.randn(5, 2 * k + 2), -1)
        f = cfm.fold_logprob(lp, k).exp()
        torch.testing.assert_close(f.sum(1), torch.ones(5, dtype=f.dtype))
        torch.testing.assert_close(f[:, 0], lp[:, k].exp() + lp[:, k + 1].exp())


def test_the_flavour_map_is_qcd_hf_rejections():
    qhf = _load("_qcd_hf_for_cfm", ROOT / "experiments" / "EVAL" / "qcd_hf_rejection.py")
    with open(ROOT / "configs" / "labelmaps" / "rung_label_maps.v1.csv", newline="") as fh:
        names = {int(r["jet_label"]): r["class_name"] for r in csv.DictReader(fh)}
    lut = cfm.flavour_lut()
    sub = qhf.qcd_subclasses(names)
    for i, fl in enumerate(cfm.FLAVOURS):
        assert sorted(torch.nonzero(lut == i).flatten().tolist()) == sorted(sub[fl]), fl
    assert set(lut[:161].tolist()) == {-1} and (lut[161:] >= 0).all()


# ------------------------------------------------------------------ the coin-flip sign (why option H)
def _toy(n, gen):
    c = torch.rand(n, 1, generator=gen)
    a = (0.5 + 2.0 * c) * (torch.randint(0, 2, (n, 1), generator=gen) * 2 - 1)      # |a| from c, sign a coin flip
    return c, a


def test_a_coin_flip_sign_defeats_l1_and_flow_matching_learns_the_magnitude():
    """The smokes' failure, reproduced: under L1 a target whose sign is a coin flip given the context is learned no
    better than by the median predictor (0), whatever its magnitude carries. The flow-matching head learns the
    conditional distribution: its samples' |a| follow the context and their signs split evenly."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    l1 = cfm.mlp(1, 64, 2, 1)
    opt = torch.optim.Adam(l1.parameters(), 1e-2)
    for _ in range(600):
        c, a = _toy(512, gen)
        loss = (l1(c) - a).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    c, a = _toy(20_000, gen)
    with torch.no_grad():
        model_l1 = float((l1(c) - a).abs().mean())
    median_l1 = float((a - a.median()).abs().mean())
    assert model_l1 > 0.97 * median_l1                  # the old gate 1: model L1 not below the median predictor's

    head = cfm.CFMHead(dec_dim=1, n_feat=1, ctxt_dim=16, hidden=64)
    opt = torch.optim.Adam(head.parameters(), 1e-3)
    for _ in range(4000):
        c, a = _toy(1024, gen)
        loss = head.loss(a, head.ctxt(c), torch.sigmoid(torch.randn(1024, 1, generator=gen)),
                         torch.randn(1024, 1, generator=gen))
        opt.zero_grad()
        loss.backward()
        opt.step()
    med = {}
    for cv in (0.1, 0.9):
        cc = torch.full((5000, 1), cv)
        with torch.no_grad():
            s = head.generate(torch.randn(5000, 1, generator=gen), head.ctxt(cc), ema=False)
        med[cv] = float(s.abs().median())
        assert 0.4 < float((s > 0).float().mean()) < 0.6
    assert 0.45 < med[0.1] < 0.95 and 1.8 < med[0.9] < 2.8, med       # |a| = 0.7 and 2.3


# ------------------------------------------------------------------ the loss terms without the trunk
class _Dec(torch.nn.Module):
    def __init__(self, dim, q, refs):
        super().__init__()
        self.qt = cfm.QuantileTransform(q, refs)
        self.cfm = cfm.CFMHead(dim)
        self.diag = cfm.DiagHead(dim, q)


def _net(dim=16):
    """MPMCFMNet's terms and validation hooks on a stand-in: an 'encoder' Linear produces the decoder output."""
    q, refs = _table()
    net = cfm.MPMCFMNet.__new__(cfm.MPMCFMNet)
    torch.nn.Module.__init__(net)
    net.decoder = _Dec(dim, q, refs)
    net.enc = torch.nn.Linear(4, dim)
    net.idh = torch.nn.Linear(dim, len(cfm.mpm.ID_CLASSES))
    net.flavour = cfm.flavour_lut()
    return net


def _out(net, n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    raw = torch.from_numpy(np.nan_to_num(_raw_table(n=n, seed=seed), nan=0.0))
    tid = torch.randint(0, 8, (n,), generator=g)
    sel = net.enc(torch.randn(n, 4, generator=g))
    jet = torch.randint(0, 8, (n,), generator=g)
    return {"sel": sel, "id_logits": net.idh(sel), "raw": raw, "tid": tid, "jet": jet}


def test_the_diagnostic_head_sends_no_gradient_upstream():
    net = _net()
    net.train()
    L, _ = net.terms(_out(net))
    L["loss_diag"].backward(retain_graph=True)
    assert net.enc.weight.grad is None and all(p.grad is None for p in net.decoder.cfm.parameters())
    assert net.decoder.diag.net[0].weight.grad.abs().sum() > 0
    L["loss"].backward()
    assert net.enc.weight.grad.abs().sum() > 0                  # the objective (CFM + 0.3 ID) does reach it
    assert set(L) == {"loss", "loss_cfm", "loss_ce", "loss_diag"}
    torch.testing.assert_close(L["loss"], cfm.CFM_WEIGHT * L["loss_cfm"] + cfm.ID_WEIGHT * L["loss_ce"])


def test_the_validation_loss_is_a_function_of_the_seed_alone_and_t_sits_on_the_grid():
    net = _net()
    net.eval()
    out = _out(net, seed=1)
    vals = []
    for _ in range(2):
        torch.manual_seed(11)                     # pretrain_v2 reseeds torch from one fixed value before validation
        with torch.no_grad():
            vals.append(net.terms(out)[0])
    for k in vals[0]:
        assert torch.equal(vals[0][k], vals[1][k]), k
    t = cfm.val_times(40, "cpu")
    torch.testing.assert_close(t[:16], t[16:32])
    u = (torch.arange(16, dtype=torch.float64) + 0.5) / 16
    torch.testing.assert_close(t[:16, 0].double(), torch.sigmoid(torch.special.ndtri(u)), atol=1e-6, rtol=0)


def test_validation_records_the_gate_quantities(monkeypatch):
    net = _net()
    net.eval()
    acc = {}
    labels = torch.tensor([0, 161, 170, 175, 186, 100, 187, 165])
    for seed in (2, 3):
        out = _out(net, seed=seed)
        monkeypatch.setattr(net, "forward", lambda *a, _o=out: _o)
        torch.manual_seed(5)
        with torch.no_grad():
            net.val_batch([torch.zeros(8, 3, 2)], {"_jet_label": labels}, torch.device("cpu"), acc)
    v = net.val_summary(acc)
    assert v["objective"] == "mpm_cfm" and v["n_jets"] == 16 and v["n_drop"] == 800
    assert set(v["diag"]) == set(cfm.TARGETS) | {"abs_d0", "abs_dz"}
    for name, d in v["diag"].items():
        assert math.isfinite(d["ce_nats"]) and 0 < d["marginal_entropy_nats"] <= math.log(d["bins"]) + 1e-9, name
    neutral = sum(int(((o["tid"] == 2) | (o["tid"] == 3)).sum()) for o in (_out(net, seed=2), _out(net, seed=3)))
    assert v["diag"]["d0"]["rows"] == v["diag"]["abs_d0"]["rows"] == 800 - neutral
    assert v["diag"]["pt"]["rows"] == 800
    # gate 1's pT baseline (audit S4): conditioning never raises the plug-in entropy, and the pt target's own bins are
    # nearly fixed by its decile (32 equal-probability bins, 10 deciles: ~3 bins per decile)
    for name, d in v["diag"].items():
        assert d["cond_entropy_pt_decile_nats"] <= d["marginal_entropy_nats"] + 1e-9, name
    assert v["diag"]["pt"]["cond_entropy_pt_decile_nats"] < v["diag"]["pt"]["marginal_entropy_nats"] - 1.5
    assert net._pt_decile_edges().shape == (cfm.PT_DECILES - 1,) and (net._pt_decile_edges().diff() > 0).all()
    assert set(v["gate_samples"]) == set(cfm.FLAVOURS)
    have = [f for f, r in v["gate_samples"].items() if r["n"]]
    assert have
    for f in have:                                   # gate 2 reads the means (audit S3); medians beside them
        r = v["gate_samples"][f]
        for k in ("sample_abs_d0", "true_abs_d0", "sample_abs_dz", "true_abs_dz"):
            assert r[k + "_mean"] >= 0 and r[k + "_median"] >= 0, (f, k)
    assert len(v["id_recall_per_class"]) == 8 and 0 <= v["id_acc"] <= 1
