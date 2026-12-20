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


def ndtri_np(p):
    return float(torch.special.ndtri(torch.tensor(p, dtype=torch.float64)))


def _saturate(raw, seed, shares=((cfm.D0, 0.008, 0.026), (cfm.DZ, 0.011, 0.012))):
    """Charged rows of d0 and dz set to tanh's saturated -1 / +1 at the measured shares (2a: fit sample d0 0.80% /
    2.64%, dz 1.10% / 1.22%); deta's +0.8 clip piles up too, as in the data."""
    raw = raw.copy()
    u = np.random.default_rng(seed).uniform(size=(len(raw), 3))
    for k, (c, lo, hi) in enumerate(shares):
        ok = ~np.isnan(raw[:, c])
        raw[ok & (u[:, k] < lo), c] = -1.0
        raw[ok & (u[:, k] > 1 - hi), c] = 1.0
    raw[u[:, 2] < 0.01, 1] = 0.8
    return raw


def test_the_quantile_transform_is_sklearns():
    """sklearn's transform everywhere but one rule (user 20 Dec): in d0 and dz a value AT the table's edge keeps the
    interpolated value (centre of its tied quantile range) instead of sklearn's bound rule; strictly outside the table
    both clip. deta at its +0.8 pile-up keeps sklearn's rule."""
    pre = pytest.importorskip("sklearn.preprocessing")
    raw = _saturate(_raw_table(n=20_000, seed=3), 10)
    sk = pre.QuantileTransformer(output_distribution="normal", n_quantiles=500, subsample=len(raw) + 1).fit(raw)
    q, refs = cfm.fit_quantiles(raw)
    np.testing.assert_allclose(q.T, sk.quantiles_, rtol=1e-12, atol=1e-12)
    assert q[cfm.D0, 0] == q[cfm.DZ, 0] == -1.0 and q[cfm.D0, -1] == q[cfm.DZ, -1] == 1.0 and q[1, -1] == 0.8
    probe = np.nan_to_num(_saturate(_raw_table(n=5_000, seed=4), 11), nan=0.0)
    probe[:3, [cfm.D0, cfm.DZ]] = [[-1.5, 1.5], [1.5, -1.5], [1.0, -1.0]]            # outside the table, then at it
    qt = cfm.QuantileTransform(q, refs)
    ours, theirs = qt.transform(torch.from_numpy(probe)).numpy(), sk.transform(probe)
    edge = np.zeros_like(probe, dtype=bool)
    for c in cfm.EDGE_INTERPOLATED:
        edge[:, c] = (probe[:, c] == q[c, 0]) | (probe[:, c] == q[c, -1])
    np.testing.assert_allclose(ours[~edge], theirs[~edge], atol=1e-6)
    assert edge[:, cfm.D0].sum() > 100 and np.isin(np.round(np.abs(theirs[edge]), 3), [5.199]).all()
    np.testing.assert_allclose(np.abs(ours[:2, [cfm.D0, cfm.DZ]]), 5.199, atol=1e-3)  # outside: the clip
    for c in cfm.EDGE_INTERPOLATED:                   # at the edge: the centre of the tied references, as numpy's
        for end in (q[c, 0], q[c, -1]):
            tied = refs[q[c] == end]
            want = ndtri_np(0.5 * (np.interp(end, q[c], refs) - np.interp(-end, -q[c][::-1], -refs[::-1])))
            assert want == pytest.approx(ndtri_np(0.5 * (tied[0] + tied[-1])), abs=1e-9)
            np.testing.assert_allclose(ours[probe[:, c] == end, c], want, atol=1e-6)
            assert 1.5 < abs(want) < 3.5
    z = np.random.default_rng(5).normal(size=(5_000, 7))
    np.testing.assert_allclose(qt.inverse(torch.from_numpy(z)).numpy(), sk.inverse_transform(z), atol=1e-6)


def test_saturated_d0_and_dz_do_not_pile_up_at_the_clip_and_keep_unit_sd():
    """[M28: old bound rule restored] With tanh's saturated values at the measured shares, the transformed d0 and dz of
    charged rows have SD within 0.9-1.1 (sklearn's rule sends them to +-5.2: SD ~1.3, 2b on real jets 1.32 / 1.20) and
    none sits at the clip."""
    raw = _saturate(_raw_table(n=40_000, seed=12), 13)
    q, refs = cfm.fit_quantiles(raw)
    qt = cfm.QuantileTransform(q, refs)
    z = qt.transform(torch.from_numpy(np.nan_to_num(raw, nan=0.0))).numpy()
    lo, hi = qt.clip
    for c in (cfm.D0, cfm.DZ):
        charged = ~np.isnan(raw[:, c])
        zc = z[charged, c]
        assert np.mean(np.abs(raw[charged, c]) == 1.0) > 0.02
        assert 0.9 <= zc.std() <= 1.1, (c, zc.std())
        assert not ((zc <= lo + 1e-9) | (zc >= hi - 1e-9)).any()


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


# ------------------------------------------------------------------ the real trunk through MPMCFMNet.forward
# User brief 20 Dec, section 1 (a-g): each test kills one of the planted bugs that survived the fast tests at
# mtx-cfm.2 (mutate.py M1, M11, M20, M4, M17, M22, M16). CPU, synthetic jets as in the user's audit_cfm.py. They
# need the image's weaver 0.4.17 (the decoder's Block takes add_bias_kv); the laptop's weaver skips them.
def _weaver_0417():
    try:
        import inspect
        import weaver.nn.model.ParticleTransformer as part
    except Exception:
        return False
    return "add_bias_kv" in inspect.signature(part.Block.__init__).parameters


needs_0417 = pytest.mark.skipif(not _weaver_0417(), reason="the installed weaver is not the image's 0.4.17")
SLOTS = 64


def _synth(n, seed):
    """[points, pf_features, pf_vectors, pf_mask] of n synthetic jets with the arm's 17 inputs (audit_cfm.py jets()):
    20-49 real particles, pT-ordered, half charged hadrons; charged tracks d0 = +-scale * U(0.5, 1.5) with a fair-coin
    sign, neutral impact parameters 0 (as the files); part_deta flipped by sign(jet_eta) as JetClass-II's."""
    g = torch.Generator().manual_seed(seed)
    f = torch.zeros(n, len(NAMES), SLOTS)
    npart = torch.randint(20, 50, (n,), generator=g)
    m = (torch.arange(SLOTS)[None, :] < npart[:, None]).float()[:, None, :]
    ix = {v: i for i, v in enumerate(NAMES)}
    eta_j = torch.rand(n, generator=g) * 4 - 2
    phi_j = (torch.rand(n, generator=g) * 2 - 1) * math.pi
    deta = torch.randn(n, SLOTS, generator=g) * 0.25
    dphi = torch.randn(n, SLOTS, generator=g) * 0.25
    logpt, _ = (torch.randn(n, SLOTS, generator=g) + 1.5).sort(dim=1, descending=True)
    pt = logpt.exp()
    eta, phi = eta_j[:, None] + deta, phi_j[:, None] + dphi
    e = pt * torch.cosh(eta)
    v = torch.stack([pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta), e], 1) * m
    typ = torch.randint(0, 5, (n, SLOTS), generator=g)
    typ = torch.where(torch.rand(n, SLOTS, generator=g) < 0.5, torch.zeros_like(typ), typ)
    charged = (typ == 0) | (typ >= 3)
    q = torch.where(charged, torch.where(torch.rand(n, SLOTS, generator=g) < 0.5, 1.0, -1.0), torch.zeros(n, SLOTS))
    scale = torch.rand(n, generator=g) * 0.9 + 0.05
    a = scale[:, None] * (0.5 + torch.rand(n, SLOTS, generator=g))
    d0 = torch.where(charged, a * torch.where(torch.rand(n, SLOTS, generator=g) < 0.5, 1.0, -1.0), torch.zeros(n, SLOTS))
    dz = torch.where(charged, 0.7 * a * torch.where(torch.rand(n, SLOTS, generator=g) < 0.5, 1.0, -1.0),
                     torch.zeros(n, SLOTS))
    f[:, ix["part_pt_scale_log"]] = (logpt - 1.7) * 0.7
    f[:, ix["part_e_scale_log"]] = (e.log() - 2.0) * 0.7
    f[:, ix["part_logptrel"]] = (logpt - 1.3) * 0.7
    f[:, ix["part_logerel"]] = (e.log() - 1.3) * 0.7
    f[:, ix["part_deltaR"]] = (torch.hypot(deta, dphi) - 0.2) * 4
    f[:, ix["part_charge"]] = q
    for k, name in enumerate(cfm.mpm._TYPE_VARS):
        f[:, ix[name]] = (typ == k).float()
    f[:, ix["part_d0"]] = torch.tanh(d0)
    f[:, ix["part_dz"]] = torch.tanh(dz)
    f[:, ix["part_d0err"]] = torch.where(charged, 0.05 + 0.1 * torch.rand(n, SLOTS, generator=g), torch.zeros(n, SLOTS))
    f[:, ix["part_dzerr"]] = torch.where(charged, 0.05 + 0.1 * torch.rand(n, SLOTS, generator=g), torch.zeros(n, SLOTS))
    f[:, ix["part_deta"]] = deta * torch.sign(eta_j)[:, None]
    f[:, ix["part_dphi"]] = dphi
    f = f * m
    return [torch.stack([f[:, ix["part_deta"]], f[:, ix["part_dphi"]]], 1), f, v, m]


def _synth_table():
    _, f, v, m = _synth(3000, 123)
    raw = cfm.raw_targets(f, v, cfm.jet_momentum(v, m), cfm.target_index(NAMES))
    real = m[:, 0] > 0
    r = raw[real].numpy()
    tid = cfm.mpm.id_target(f, *cfm.mpm.feature_groups(NAMES)[1:3])[real].numpy()
    r[np.ix_(np.isin(tid, cfm.NEUTRAL_IDS), list(cfm.IP_COLS))] = np.nan
    return cfm.fit_quantiles(r)


@pytest.fixture(scope="module")
def table0417():
    if not _weaver_0417():
        pytest.skip("the installed weaver is not the image's 0.4.17")
    return _synth_table()


@pytest.fixture
def real_net(table0417, monkeypatch):
    """MPMCFMNet on the arms' real trunk (ParT_sophon_arch_mtx, no output layer), the production decoder settings,
    the trimmer past its warm-up as in any real epoch."""
    from weaver.utils.data.config import DataConfig
    monkeypatch.setenv(cfm.mpm.ENV_FLAG, "1")
    dc = DataConfig.load(str(ROOT / "configs" / "arms" / "L188.yaml"), load_observers=False)
    assert list(dc.input_dicts["pf_features"]) == NAMES
    arch = _load("_arch_mtx_cfmtest", MTX / "ParT_sophon_arch_mtx.py")
    torch.manual_seed(0)
    trunk, _ = arch.get_model(dc, num_classes=None, fc_params=None)
    q, refs = table0417
    net = cfm.MPMCFMNet(trunk, NAMES, mask_rate=0.4, dec_layers=cfm.mpm.DEFAULT_DEC_LAYERS,
                        dec_heads=cfm.mpm.DEFAULT_DEC_HEADS, quantiles=q, references=refs)
    for mm in net.modules():
        if type(mm).__name__ == "SequenceTrimmer":
            if torch.is_tensor(mm._counter):
                mm._counter.fill_(10 ** 6)
            else:
                mm._counter = 10 ** 6
    return net


def _replay(net, ins, seed):
    """forward's trimmer and mask, drawn again from the same seed (eval: the trimmer draws nothing)."""
    torch.manual_seed(seed)
    with torch.no_grad():
        x, v, mk, _ = net.trunk.mod.trimmer(ins[1], ins[2], ins[3], None)
        drop = cfm.mpm.draw_mask(mk, net.mask_rate)
    return x, v, mk, drop


def _run(net, ins, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        return net(*ins)


@needs_0417
def test_a_the_decoder_never_sees_the_masked_particles_inputs(real_net):
    """[M1: encode(x, v, mask)] Every input of the masked particles but their pT, and their four-vectors (scaled, so
    finite and physical), changed: decoder output and ID logits bit-identical in evaluation mode; the targets did
    change (the test perturbs what it claims)."""
    net = real_net.eval()
    ins = _synth(8, 1)
    o1 = _run(net, ins, 5)
    _, _, _, drop = _replay(net, ins, 5)
    dm = torch.zeros(ins[1].shape[0], 1, SLOTS, dtype=torch.bool)
    dm[:, 0, :drop.shape[1]] = drop
    g = torch.Generator().manual_seed(9)
    f2 = torch.where(dm, ins[1] + torch.randn(ins[1].shape, generator=g), ins[1])
    f2[:, net.pt_idx] = ins[1][:, net.pt_idx]
    v2 = torch.where(dm, ins[2] * (1.5 + torch.rand(ins[2].shape[0], 1, SLOTS, generator=g)), ins[2])
    p2 = torch.where(dm, ins[0] + torch.randn(ins[0].shape, generator=g), ins[0])
    o2 = _run(net, [p2, f2, v2, ins[3]], 5)
    assert o1["sel"].shape[0] == int(drop.sum()) > 20
    assert torch.equal(o1["sel"], o2["sel"]) and torch.equal(o1["id_logits"], o2["id_logits"])
    assert not torch.equal(o1["raw"], o2["raw"])


@needs_0417
def test_b_mask_tokens_attend_to_each_other_and_to_the_visible_particles(real_net):
    """[M11: decoder given ~enc_mask] Moving one mask token (pT rank 1 among the dropped) changes every other dropped
    particle's decoder output in the jets that hold a rank-1 token, and none in the others; changing one visible
    particle of jet 0 changes every dropped row of jet 0 and no other jet's."""
    net = real_net.eval()
    ins = _synth(16, 2)
    o1 = _run(net, ins, 5)
    x, _, _, drop = _replay(net, ins, 5)
    rank = cfm.mpm.drop_pt_rank(x[:, net.pt_idx, :], drop, net.decoder.max_drop)[drop]
    jet = drop.nonzero()[:, 0]
    saved = net.decoder.mask_tokens.detach().clone()      # restored by copy: x + 1 - 1 is not x in float32
    with torch.no_grad():
        net.decoder.mask_tokens[1] += 1.0
    o2 = _run(net, ins, 5)
    with torch.no_grad():
        net.decoder.mask_tokens.copy_(saved)
    assert torch.equal(_run(net, ins, 5)["sel"], o1["sel"])
    changed = (o1["sel"] != o2["sel"]).any(1)
    has1 = torch.isin(jet, jet[rank == 1])
    assert has1.any()
    assert changed[has1 & (rank != 1)].all()
    assert not changed[~has1].any()
    vis = torch.zeros(ins[1].shape[0], 1, SLOTS, dtype=torch.bool)
    vis[0, 0, :drop.shape[1]] = ~drop[0] & (ins[3][0, 0, :drop.shape[1]] > 0)
    f3 = torch.where(vis, ins[1] + 1.0, ins[1])
    o3 = _run(net, [ins[0], f3, ins[2], ins[3]], 5)
    changed = (o1["sel"] != o3["sel"]).any(1)
    assert changed[jet == 0].all() and not changed[jet != 0].any()


@needs_0417
def test_c_rows_of_targets_ids_and_decoder_output_are_the_same_particles(real_net):
    """[M20: targets from other rows] raw, tid and jet against drop.nonzero(); the decoder rows of jet j move with jet
    j's visible particles and nothing else."""
    net = real_net.eval()
    ins = _synth(12, 3)
    out = _run(net, ins, 7)
    x, v, _, drop = _replay(net, ins, 7)
    nz = drop.nonzero()
    raw = cfm.raw_targets(x, v, cfm.jet_momentum(ins[2], ins[3]), net.target_idx)
    tid = cfm.mpm.id_target(x, net.type_idx, net.charge_idx)
    assert torch.equal(out["raw"], raw[nz[:, 0], nz[:, 1]])
    assert torch.equal(out["tid"], tid[nz[:, 0], nz[:, 1]])
    assert torch.equal(out["jet"], nz[:, 0]) and out["sel"].shape[0] == out["id_logits"].shape[0] == len(nz)
    for j in (0, 5, 11):
        vis = torch.zeros(ins[1].shape[0], 1, SLOTS, dtype=torch.bool)
        vis[j, 0, :drop.shape[1]] = ~drop[j] & (ins[3][j, 0, :drop.shape[1]] > 0)
        o2 = _run(net, [ins[0], torch.where(vis, ins[1] + 1.0, ins[1]), ins[2], ins[3]], 7)
        changed = (out["sel"] != o2["sel"]).any(1) | (out["id_logits"] != o2["id_logits"]).any(1)
        assert torch.equal(changed, nz[:, 0] == j), j


@needs_0417
def test_d_neutral_impact_parameter_targets_are_fresh_unit_normal_draws(real_net, monkeypatch):
    """[M4: noise line removed] The flow-matching target x0: charged rows and the neutral rows' other columns are the
    transform of raw, untouched; the neutral rows' four impact-parameter columns are N(0, 1) draws, fresh per call."""
    net = real_net.eval()
    ins = _synth(128, 4)
    out = _run(net, ins, 3)
    seen, orig = [], net.decoder.cfm.loss
    monkeypatch.setattr(net.decoder.cfm, "loss", lambda x0, c, t, eps: (seen.append(x0.detach().clone()),
                                                                         orig(x0, c, t, eps))[1])
    for seed in (1, 2):
        torch.manual_seed(seed)
        with torch.no_grad():
            net.terms(out)
    z = net.decoder.qt.transform(out["raw"]).float()
    neutral = (out["tid"] == 2) | (out["tid"] == 3)
    ip = list(cfm.IP_COLS)
    other = [c for c in range(len(cfm.TARGETS)) if c not in ip]
    assert int(neutral.sum()) > 200 and int((~neutral).sum()) > 200
    for x0 in seen:
        assert torch.equal(x0[~neutral], z[~neutral])
        assert torch.equal(x0[neutral][:, other], z[neutral][:, other])
        draws = x0[neutral][:, ip]
        assert abs(float(draws.mean())) < 0.1 and abs(float(draws.std()) - 1) < 0.1
        assert torch.isclose(draws, z[neutral][:, ip]).float().mean() < 0.01
    assert torch.isclose(seen[0][neutral][:, ip], seen[1][neutral][:, ip]).float().mean() < 0.01


def test_e_the_quantile_fit_leaves_neutral_particles_out_of_the_impact_parameter_columns(monkeypatch):
    """[M17: NaN line removed in cfm_quantiles.py] The fit's rows (cfm_quantiles._rows) through a stand-in reader:
    the four impact-parameter columns are NaN exactly on neutral particles, every other column on no particle; the
    table equals the fit on charged particles alone and differs from one that counts the neutral zeros."""
    import sys
    pts, f, v, m = _synth(400, 5)
    batches = [({"pf_features": f[i:i + 100], "pf_vectors": v[i:i + 100], "pf_mask": m[i:i + 100]}, {},
                {"_rowid": torch.arange(i, i + 100)}) for i in range(0, 400, 100)]
    monkeypatch.setitem(sys.modules, "pretrain_v2", types.SimpleNamespace(sidecar=lambda c: c))
    monkeypatch.setitem(sys.modules, "stream_v2", types.SimpleNamespace(
        load_config=lambda side: types.SimpleNamespace(input_dicts={"pf_features": NAMES}),
        StreamDataset=lambda files, side, mode, batch_size: batches))
    cq = _load("_cfm_quantiles_test", MTX / "cfm_quantiles.py")
    a = types.SimpleNamespace(data_config="cfg.yaml", files=["f.parquet"], batch_size=100, jets_per_file=400)
    rows, per_file = cq._rows(a, cfm)
    real = m[:, 0] > 0
    tid = cfm.mpm.id_target(f, *cfm.mpm.feature_groups(NAMES)[1:3])[real].numpy()
    neutral = np.isin(tid, cfm.NEUTRAL_IDS)
    assert per_file == {"f.parquet": 400} and rows.shape == (int(real.sum()), 7) and 0.1 < neutral.mean() < 0.9
    ip = list(cfm.IP_COLS)
    assert np.array_equal(np.isnan(rows[:, ip]), np.repeat(neutral[:, None], len(ip), 1))
    assert not np.isnan(np.delete(rows, ip, axis=1)).any()
    q, _ = cfm.fit_quantiles(rows)
    for c in ip:
        q_charged, _ = cfm.fit_quantiles(np.repeat(rows[~neutral][:, c:c + 1], 7, 1))
        np.testing.assert_allclose(q[c], q_charged[0], rtol=0, atol=1e-12)
    filled = np.where(np.isnan(rows), 0.0, rows)
    assert not np.array_equal(cfm.fit_quantiles(filled)[0][ip], q[ip])


@needs_0417
def test_f_the_id_loss_is_label_smoothed_cross_entropy_at_weight_0_3(real_net):
    """[M22: label smoothing dropped; M10: ID weight] loss_ce by hand on one batch: (1 - 0.1) NLL + 0.1 x the mean
    over the 8 classes of -log p; loss = loss_cfm + 0.3 loss_ce."""
    net = real_net.eval()
    ins = _synth(16, 6)
    out = _run(net, ins, 3)
    torch.manual_seed(4)
    with torch.no_grad():
        L, _ = net.terms(out)
    lp = torch.log_softmax(out["id_logits"].double(), -1)
    assert lp.shape[1] == 8
    want = -(0.9 * lp.gather(1, out["tid"][:, None]).squeeze(1) + 0.1 * lp.mean(1)).mean()
    plain = -lp.gather(1, out["tid"][:, None]).mean()
    assert float(L["loss_ce"]) == pytest.approx(float(want), rel=1e-5)
    assert abs(float(want) - float(plain)) > 1e-3
    assert float(L["loss"]) == pytest.approx(float(L["loss_cfm"]) + 0.3 * float(L["loss_ce"]), rel=1e-6)


@needs_0417
def test_g_the_jet_axis_sums_every_real_particle_before_the_trimmer_cuts_any(real_net):
    """[M16: jet axis from the trimmed particles] Training mode, the trimmer past its warm-up truncating the longest
    jets: the targets are signed against the axis of ALL real particles; the trimmed axis would sign some differently."""
    import random
    net = real_net.train()
    ins = _synth(128, 8)
    for s in range(40):                               # a seed whose trimmer cut (q < 1 happens 5 times in 6)
        random.seed(s)
        torch.manual_seed(s)
        with torch.no_grad():
            x, v, mk, _ = net.trunk.mod.trimmer(ins[1], ins[2], ins[3], None)
        if mk.sum() < ins[3].sum():
            break
    else:
        raise AssertionError("the trimmer never truncated")
    random.seed(s)
    torch.manual_seed(s)
    with torch.no_grad():
        out = net(*ins)
    random.seed(s)
    torch.manual_seed(s)
    with torch.no_grad():
        x, v, mk, _ = net.trunk.mod.trimmer(ins[1], ins[2], ins[3], None)
        drop = cfm.mpm.draw_mask(mk, net.mask_rate)
    want = cfm.raw_targets(x, v, cfm.jet_momentum(ins[2], ins[3]), net.target_idx)[drop]
    trimmed = cfm.raw_targets(x, v, cfm.jet_momentum(v, mk), net.target_idx)[drop]
    assert torch.equal(out["raw"], want)
    assert not torch.equal(trimmed, want)


@needs_0417
def test_train_loss_moves_the_ema_copy_once_per_training_step_and_never_otherwise(real_net):
    """[M8b: train_loss without ema_update] The EMA copy moves by decay / 1 - decay toward the head's weights in a
    training step, and stays put in evaluation mode or without gradients."""
    head = real_net.decoder.cfm
    with torch.no_grad():
        for p in head.mlp.parameters():
            p.add_(0.5)                               # the weights now differ from their EMA copy
    before = {n: b.clone() for n, b in head.ema.named_buffers()}
    ins = _synth(8, 9)
    real_net.eval()
    real_net.train_loss(*ins)
    real_net.train()
    with torch.no_grad():
        real_net.train_loss(*ins)
    for n, b in head.ema.named_buffers():
        assert torch.equal(b, before[n])
    real_net.train_loss(*ins)
    p = dict(head.mlp.named_parameters())
    for n, b in head.ema.named_buffers():
        torch.testing.assert_close(b, before[n] * cfm.EMA_DECAY + p[n].detach() * (1 - cfm.EMA_DECAY))
        assert not torch.equal(b, before[n])
