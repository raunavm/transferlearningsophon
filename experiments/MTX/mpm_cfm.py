#!/usr/bin/env python3
"""Masked particle modelling with MPMv2's conditional flow-matching head (option H, 19 Dec 2026).

WHY (docs/ops/ssl_redecision_1219.txt). Both L1 smokes failed gate 1 on d0/dz: the targets were the raw signed
tanh(d0), tanh(dz), whose sign is a coin flip (49.9/50.1), so the L1 optimum is 0 and the model learned the median.
mpm.py was not faithful to MPMv2 there. This file is the faithful version; only the RECONSTRUCTION TARGETS and the
HEAD change. The trunk, its 17 inputs, the stream, the masking (mpm.draw_mask), the decoder (mpm.Decoder), the
optimiser and the schedule are the L1 arm's, unchanged.

WHERE EACH PIECE COMES FROM. MPMv2 = arXiv:2409.12589 (Sec. 3, 4, 4.1 eq. 4); jetssl = the authors' code
(github.com/mattcleigh/jetssl, HEAD read 19 Dec 2026).
  targets      7 continuous features in jetssl's order (scripts/make_jetclass.py: csts = pt, deta, dphi, d0val,
               d0err, dzval, dzerr): ours are part_pt_scale_log, part_deta, part_dphi, part_d0 (= tanh d0val),
               part_d0err, part_dz, part_dzerr as the arm config delivers them to the trunk. deta and dphi clipped to
               +-0.8 (make_jetclass.py, "Clip eta and phi to the actual jet radius").
  signing      d0 and dz lifetime-signed with jetssl's src/setup/root_utils.py lifetime_signing (DIPS formula),
               ported in lifetime_signs below and evaluated on ABSOLUTE track and jet directions taken from the
               lorentz vectors (pf_vectors: px, py, pz per particle; the jet axis is the sum over all real
               particles, before the trimmer). JetClass-II's part_deta is (eta - jet_eta) * sign(jet_eta)
               (scripts/stage_downstream.py, measured): feeding it to jetssl's is_centered=True path would mirror
               the tracks of every jet with jet_eta < 0 (red team item 2). Nothing here reads part_deta for signing.
  quantiles    500-quantile transform to N(0,1) per target (notebooks/get_preprocessor.py: sklearn
               QuantileTransformer(output_distribution="normal", n_quantiles=500, no subsampling)), fitted with the
               impact-parameter columns of NEUTRAL particles set to NaN, i.e. on charged particles only (same file).
               Fitted by experiments/MTX/cfm_quantiles.py on training files, pinned by path + sha256 (load_table).
               One departure (user 20 Dec): d0 and dz are tanh values (Sophon's inputs) and 3.4% / 2.3% of charged
               tracks saturate at +-1, the table's ends; sklearn's bound rule sends them all to the +-5.2 clip (56% of
               d0's second moment). In those two columns a value AT the table's edge takes the interpolated value (the
               centre of its tied quantile range, d0 +2.26/-2.75, dz +2.58/-2.65); values outside the table still clip.
               MPMv2 reconstructs raw d0, dz, so it has no such point mass.
  neutral IP   the four impact-parameter targets of neutral particles replaced by N(0,1) noise after the transform
               (src/datamodules/preprocessing.py, "They are zero padded anyway so contain no information!!!").
               jetssl adds 0.05 noise to the discrete error features only in its normalising-flow task (FlowTask);
               the CFM task (DiffTask) adds none, so neither do we.
  CFM head     src/models/utils.py VectorDiffuser + mpm_tasks.py DiffTask: a linear map of the decoder output to a
               128-d context (diff.yaml embed_dim), t = sigmoid(randn) (logit-normal), x_t = (1-t) x + t eps,
               velocity target eps - x (the code's; eq. 4 writes the opposite sign, same loss), MSE over all 7
               dimensions; an MLP of 3 blocks fed (x_t, cos-embedded t, context). Width 256 is the PAPER's (Sec. 4.1;
               diff.yaml has 128): pinned to the paper (red team item 3). EMA copy (0.999 per step) used to sample, as
               VectorDiffuser. Sampling: 50 time points 1 -> 0, midpoint rule (DiffTask._visualise + torchdiffeq).
  ID task      linear head, cross-entropy with label smoothing 0.1 (mpm_tasks.py IDTask._get_loss), weight 0.3
               (configs/model/tasks/id.yaml "Don't dominate the loss"); CFM weight 1.0 (diff.yaml). Our 8 type x charge
               classes are mpm.ID_CLASSES (jetssl's common_particle_class has the same 8, ordered differently).
NOT verifiable: jetssl imports MLP and CosineEncoding from its mltools submodule, which the download does not hold
(empty directory). The block layout (Linear -> LayerNorm -> SiLU, x3, then Linear) and the cosine encoding
(cos(pi f t), 16 frequencies log-spaced 1..100) are ours.

OURS, NOT MPMv2 (for the gates, docs/ops/ssl_redecision_1219.txt):
  * a DETACHED diagnostic head: a 2-layer MLP on the decoder output .detach() predicting each target's bin
    (fixed bins from the pinned quantile table), trained by cross-entropy that cannot reach the decoder or the
    encoder. Its validation cross-entropy against the marginal entropy of the same rows' bins is gate 1, in nats;
    d0 and dz use bins symmetric about 0, so |d0| and |dz| come from summing mirror bins. Validation also records
    H(bin | pT decile of the masked particle) on the same rows: the decoder's mask tokens carry the dropped
    particles' pT rank and IP resolution scales with pT, so |d0| and |dz| are gated against that (audit S4).
  * deterministic validation: t on a fixed grid of logit-normal quantiles; every noise draw comes from torch's
    generator, which pretrain_v2 reseeds from one fixed value before every validation pass.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import math
import pathlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
EXIT_HALT = 42                     # pretrain_v2.EXIT_HALT: the job fails at once, no retry


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mpm = _load("_mpm_for_cfm", HERE / "mpm.py")

OBJECTIVE = "mpm_cfm"
TARGETS = ("pt", "deta", "dphi", "d0", "d0err", "dz", "dzerr")
TARGET_VARS = ("part_pt_scale_log", "part_deta", "part_dphi", "part_d0", "part_d0err", "part_dz", "part_dzerr")
IP_COLS = (3, 4, 5, 6)             # preprocessing.py: csts[..., -4:]
D0, DZ = 3, 5
SIGNED = (D0, DZ)
ETA_PHI_CLIP = 0.8
N_QUANTILES = 500
BOUNDS_THRESHOLD = 1e-7            # sklearn.preprocessing._data.BOUNDS_THRESHOLD
EDGE_INTERPOLATED = (D0, DZ)       # user 20 Dec: saturated tanh at the table's edge interpolates, not clips
TANH_CLAMP = 1.0 - 1e-6            # atanh of the input tanh(d0), tanh(dz): saturated values cap at 7.25
NEUTRAL_IDS = (2, 3)               # mpm.ID_CLASSES: nhad, photon
ID_WEIGHT = 0.3
ID_LABEL_SMOOTHING = 0.1
CFM_WEIGHT = 1.0
CTXT_DIM = 128
TIME_DIM = 16
HIDDEN = 256
N_BLOCKS = 3
EMA_DECAY = 0.999
GEN_STEPS = 50
VAL_T_GRID = 16
DIAG_BINS = 32                     # unsigned targets: equal-probability bins on the fitted quantiles
DIAG_FOLD = 15                     # d0, dz: 15 positive edges -> 32 bins symmetric about 0
DIAG_HIDDEN = 256
DIAG_WEIGHT = 1.0
FLAVOURS = ("bb", "b", "c", "light")
PT_DECILES = 10                    # gate 1's baseline H(bin | pT decile): decile edges from the pinned table's pt column
GATE_SAMPLE_STRIDE = 16            # every 16th masked charged track of a QCD jet is sampled at validation ...
GATE_SAMPLE_CAP = 300_000          # ... up to this many per pass
LABEL_MAP = REPO / "configs" / "labelmaps" / "rung_label_maps.v1.csv"


# ---------------------------------------------------------------- targets
def lifetime_signs(d0, z0, trk, jet):
    """Signs of jetssl root_utils.lifetime_signing's signed_d0 and signed_z0, on absolute coordinates.

    d0, z0: raw impact parameters (any shape S); trk, jet: (S, 3) cartesian momenta of the track and of the jet axis.
    jetssl builds trk = (pt cos phi, pt sin phi, pt sinh eta) from (pt, eta, phi) with the `vector` package; the
    cartesian momentum IS that vector, so it is used directly. Then, as jetssl:
        dm = (d0 cos(phi - pi/2), d0 sin(phi - pi/2), z0)
        sign_d0 = sign((jet x trk) . (trk x -dm)),  sign_z0 = sign(z0 (jet_eta - trk_eta))."""
    tx, ty, tz = trk.unbind(-1)
    trk_phi = torch.atan2(ty, tx)
    trk_eta = torch.asinh(tz / torch.hypot(tx, ty).clamp_min(1e-30))
    jx, jy, jz = jet.unbind(-1)
    jet_eta = torch.asinh(jz / torch.hypot(jx, jy).clamp_min(1e-30))
    dm = torch.stack([d0 * torch.cos(trk_phi - math.pi / 2), d0 * torch.sin(trk_phi - math.pi / 2), z0], dim=-1)
    s_d0 = torch.sign((torch.linalg.cross(jet, trk, dim=-1) * torch.linalg.cross(trk, -dm, dim=-1)).sum(-1))
    s_z0 = torch.sign(z0 * (jet_eta - trk_eta))
    return s_d0, s_z0


def target_index(var_names) -> list:
    missing = [v for v in TARGET_VARS if v not in var_names]
    if missing:
        raise RuntimeError(f"mpm_cfm: pf_features lacks {missing}; got {tuple(var_names)}")
    return [list(var_names).index(v) for v in TARGET_VARS]


def jet_momentum(lorentz_vectors, mask):
    """(N, 3) float64: the sum of px, py, pz over the REAL particles (mask (N, 1, P)), before any trimming."""
    return (lorentz_vectors[:, :3, :].double() * mask.double()).sum(-1)


def raw_targets(x, v, jet_p, tidx):
    """The 7 targets before the quantile transform, (N, P, 7) float64.

    x (N, F, P) pf_features as the trunk sees them; v (N, 4, P) pf_vectors (px, py, pz, E; the arm config scales them
    by 500 / jet_pt, which changes no direction); jet_p (N, 3) from jet_momentum; tidx = target_index(names)."""
    f = [x[:, i, :].double() for i in tidx]
    d0t, dzt = f[D0], f[DZ]
    d0 = torch.atanh(d0t.clamp(-TANH_CLAMP, TANH_CLAMP))
    dz = torch.atanh(dzt.clamp(-TANH_CLAMP, TANH_CLAMP))
    trk = v[:, :3, :].double().permute(0, 2, 1)                              # (N, P, 3)
    s_d0, s_z0 = lifetime_signs(d0, dz, trk, jet_p[:, None, :].expand_as(trk))
    c = ETA_PHI_CLIP
    return torch.stack([f[0], f[1].clamp(-c, c), f[2].clamp(-c, c), d0t.abs() * s_d0, f[4],
                        dzt.abs() * s_z0, f[6]], dim=-1)


# ---------------------------------------------------------------- quantile transform
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_quantiles(raw: np.ndarray):
    """sklearn QuantileTransformer._dense_fit without subsampling: nanpercentile at 500 evenly spaced references,
    made non-decreasing. raw (M, 7) float64, NaN where a row does not count. -> (quantiles (7, 500), references)."""
    refs = np.linspace(0, 1, N_QUANTILES, endpoint=True)
    q = np.nanpercentile(raw, refs * 100, axis=0)                           # (500, 7)
    q = np.maximum.accumulate(q, axis=0)
    return np.ascontiguousarray(q.T), refs


def write_table(path, quantiles, references, **meta) -> str:
    np.savez(path, quantiles=quantiles, references=references, targets=np.array(TARGETS),
             **{k: np.asarray(v) for k, v in meta.items()})
    return sha256_file(path)


def load_table(path, sha256):
    """The pinned quantile table: FATAL (exit 42) unless the file's sha256 is the one pinned."""
    if not path or not sha256:
        print("FATAL: mpm_cfm needs -o cfm_quantiles PATH and -o cfm_quantiles_sha256 SHA "
              "(experiments/MTX/cfm_quantiles.py fit, then pin both)", flush=True)
        raise SystemExit(EXIT_HALT)
    got = sha256_file(path)
    if got != sha256:
        print(f"FATAL: {path} has sha256 {got}, pinned {sha256}", flush=True)
        raise SystemExit(EXIT_HALT)
    with np.load(path, allow_pickle=False) as f:
        q, refs, names = f["quantiles"], f["references"], tuple(f["targets"].tolist())
    if names != TARGETS or q.shape != (len(TARGETS), N_QUANTILES) or not np.allclose(
            refs, np.linspace(0, 1, N_QUANTILES)) or (np.diff(q, axis=1) < 0).any() or not np.isfinite(q).all():
        print(f"FATAL: {path} is not a {len(TARGETS)} x {N_QUANTILES} non-decreasing table of {TARGETS}", flush=True)
        raise SystemExit(EXIT_HALT)
    return q.astype(np.float64), refs.astype(np.float64)


def _interp(x, xp, fp):
    """numpy.interp for non-decreasing 1-D xp: fp[0] below xp[0], fp[-1] at and above xp[-1]; between, the segment
    j with xp[j] <= x < xp[j+1] (np.interp's binary search), so repeated xp never divide by zero."""
    j = (torch.searchsorted(xp, x.contiguous(), right=True) - 1).clamp(0, xp.numel() - 2)
    x0, x1, y0, y1 = xp[j], xp[j + 1], fp[j], fp[j + 1]
    den = x1 - x0
    y = y0 + torch.where(den > 0, (x - x0) / torch.where(den > 0, den, torch.ones_like(den)),
                         torch.zeros_like(x)) * (y1 - y0)
    y = torch.where(x < xp[0], fp[0], y)
    return torch.where(x >= xp[-1], fp[-1], y)


class QuantileTransform(nn.Module):
    """sklearn QuantileTransformer(output_distribution="normal").transform / inverse_transform (_transform_col), in
    float64 torch, from the pinned table. The table is a persistent buffer: a checkpoint carries its targets' map.
    Except: in EDGE_INTERPOLATED columns only values strictly outside the table go to 0 / 1 (the clip); a value at the
    edge keeps sklearn's interpolation, the centre of its tied quantile range. inverse is sklearn's everywhere."""

    def __init__(self, quantiles, references):
        super().__init__()
        self.register_buffer("quantiles", torch.as_tensor(quantiles, dtype=torch.float64))
        self.register_buffer("references", torch.as_tensor(references, dtype=torch.float64))
        eps = BOUNDS_THRESHOLD - float(np.spacing(1))
        self.clip = (float(torch.special.ndtri(torch.tensor(eps, dtype=torch.float64))),
                     float(torch.special.ndtri(torch.tensor(1 - eps, dtype=torch.float64))))

    def transform(self, raw):
        raw, r = raw.double(), self.references
        cols = []
        for c in range(raw.shape[-1]):
            q, x = self.quantiles[c], raw[:, c]
            y = 0.5 * (_interp(x, q, r) - _interp(-x, -q.flip(0), -r.flip(0)))
            if c in EDGE_INTERPOLATED:
                hi, lo = x > q[-1], x < q[0]
            else:
                hi, lo = x + BOUNDS_THRESHOLD > q[-1], x - BOUNDS_THRESHOLD < q[0]
            y = torch.where(hi, torch.ones_like(y), y)
            y = torch.where(lo, torch.zeros_like(y), y)
            cols.append(torch.special.ndtri(y).clamp(*self.clip))
        return torch.stack(cols, -1)

    def inverse(self, z):
        z, r = z.double(), self.references
        cols = []
        for c in range(z.shape[-1]):
            q, u = self.quantiles[c], torch.special.ndtr(z[:, c])
            y = _interp(u, r, q)
            y = torch.where(u + BOUNDS_THRESHOLD > 1, q[-1], y)
            cols.append(torch.where(u - BOUNDS_THRESHOLD < 0, q[0], y))
        return torch.stack(cols, -1)


# ---------------------------------------------------------------- heads
def mlp(inpt: int, hidden: int, blocks: int, outp: int) -> nn.Sequential:
    layers, d = [], inpt
    for _ in range(blocks):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        d = hidden
    return nn.Sequential(*layers, nn.Linear(d, outp))


def _as_buffers(module: nn.Module) -> nn.Module:
    """Every parameter of `module` turned into a buffer of the same name: the EMA copy is saved and resumed with the
    model but is not a parameter (no optimizer state, no gradient, not in the gradient diagnostic)."""
    for m in module.modules():
        for name, p in list(m._parameters.items()):
            if p is not None:
                del m._parameters[name]
                m.register_buffer(name, p.detach().clone())
    return module


def val_times(n: int, device, grid: int = VAL_T_GRID):
    """(n, 1) validation times: the logit-normal quantiles at (k + 0.5) / grid, cycling over the rows."""
    u = (torch.arange(n, device=device, dtype=torch.float64) % grid + 0.5) / grid
    return torch.sigmoid(torch.special.ndtri(u)).float().unsqueeze(1)


class CFMHead(nn.Module):
    """VectorDiffuser + DiffTask's context map (see the module docstring)."""

    def __init__(self, dec_dim: int, n_feat: int = len(TARGETS), ctxt_dim: int = CTXT_DIM,
                 time_dim: int = TIME_DIM, hidden: int = HIDDEN, blocks: int = N_BLOCKS):
        super().__init__()
        self.n_feat = n_feat
        self.ctxt = nn.Linear(dec_dim, ctxt_dim)
        self.register_buffer("freqs", torch.logspace(0, 2, time_dim) * math.pi, persistent=False)
        self.mlp = mlp(n_feat + time_dim + ctxt_dim, hidden, blocks, n_feat)
        self.ema = _as_buffers(copy.deepcopy(self.mlp))

    def velocity(self, xt, t, c, ema: bool = False):
        return (self.ema if ema else self.mlp)(torch.cat([xt, torch.cos(t * self.freqs), c], -1))

    def loss(self, x0, c, t, eps):
        xt = (1 - t) * x0 + t * eps
        return (self.velocity(xt, t, c) - (eps - x0)).square().mean()

    @torch.no_grad()
    def ema_update(self, decay: float = EMA_DECAY):
        ema = dict(self.ema.named_buffers())
        for n, p in self.mlp.named_parameters():
            ema[n].mul_(decay).add_(p.detach(), alpha=1 - decay)

    @torch.no_grad()
    def generate(self, x1, c, steps: int = GEN_STEPS, ema: bool = True):
        """odeint(..., linspace(1, 0, steps), method="midpoint")[-1]: one midpoint step per interval."""
        times = torch.linspace(1, 0, steps, device=x1.device)
        x = x1
        for t0, t1 in zip(times[:-1], times[1:]):
            dt = t1 - t0
            k1 = self.velocity(x, t0.expand(x.shape[0], 1), c, ema)
            x = x + dt * self.velocity(x + 0.5 * dt * k1, (t0 + 0.5 * dt).expand(x.shape[0], 1), c, ema)
        return x


def bin_edges(q: np.ndarray, signed: bool) -> np.ndarray:
    """Fixed bin edges in a target's raw units from its fitted quantiles q (500,). Unsigned: DIAG_BINS
    equal-probability bins. Signed (d0, dz): DIAG_FOLD positive edges at equal-probability points of |value| (the
    |quantiles| are equal-probability points of |value|), mirrored about 0 by `bins`."""
    n = len(q) - 1
    if not signed:
        k = np.round(np.linspace(0, n, DIAG_BINS + 1)).astype(int)[1:-1]
        return np.unique(q[k])
    a = np.sort(np.abs(q))
    e = np.unique(a[np.round(np.linspace(0, n, DIAG_FOLD + 2)).astype(int)[1:-1]])
    return e[e > 0]


class DiagHead(nn.Module):
    """The detached diagnostic: per-target bin logits from the decoder output (the caller detaches it)."""

    def __init__(self, dec_dim: int, quantiles, hidden: int = DIAG_HIDDEN):
        super().__init__()
        self.signed = [c in SIGNED for c in range(len(TARGETS))]
        self.sizes = []
        for c, s in enumerate(self.signed):
            e = bin_edges(np.asarray(quantiles[c]), s)
            self.register_buffer(f"edges{c}", torch.as_tensor(e, dtype=torch.float64))
            self.sizes.append(2 * len(e) + 2 if s else len(e) + 1)
        self.net = nn.Sequential(nn.Linear(dec_dim, hidden), nn.SiLU(), nn.Linear(hidden, sum(self.sizes)))

    def edges(self, c):
        return getattr(self, f"edges{c}")

    def bins(self, raw):
        """(M, 7) raw targets -> (M, 7) long bin indices. Signed: fold j = bucket of |v| (0 .. K), bin K - j for
        v <= 0 and K + 1 + j for v > 0, so bins K - j and K + 1 + j together are |v|'s bucket j."""
        out = []
        for c in range(raw.shape[-1]):
            e, v = self.edges(c), raw[:, c].double()
            if self.signed[c]:
                k, j = e.numel(), torch.bucketize(v.abs(), e)
                out.append(torch.where(v > 0, k + 1 + j, k - j))
            else:
                out.append(torch.bucketize(v, e))
        return torch.stack(out, -1)

    def forward(self, d):
        return self.net(d).split(self.sizes, -1)


def fold_logprob(lp, k: int):
    """(R, 2k+2) log-probabilities over signed bins -> (R, k+1) over |v| buckets (mirror bins summed)."""
    j = torch.arange(k + 1, device=lp.device)
    return torch.logsumexp(torch.stack([lp[:, k - j], lp[:, k + 1 + j]], -1), -1)


def fold_bins(b, k: int):
    return torch.where(b > k, b - k - 1, k - b)


# ---------------------------------------------------------------- the model
def flavour_lut() -> torch.Tensor:
    """(188,) native label -> 0 bb, 1 b, 2 c, 3 light, -1 not QCD; experiments/EVAL/qcd_hf_rejection.py
    qcd_subclasses' rule on the class names of configs/labelmaps/rung_label_maps.v1.csv."""
    lut = torch.full((188,), -1, dtype=torch.long)
    with open(LABEL_MAP, newline="") as fh:
        for row in csv.DictReader(fh):
            n = row["class_name"]
            if n.startswith("label_QCD_"):
                f = n[len("label_QCD_"):]
                nb, nc = f.count("b"), f.count("c")
                lut[int(row["jet_label"])] = 0 if nb >= 2 else 1 if nb == 1 else 2 if nc else 3
    return lut


class CFMDecoder(mpm.Decoder):
    """mpm.Decoder (MPMv2's transformer decoder and its ID head), with the L1 head replaced by the identity: forward
    returns (decoder output per dropped particle, ID logits). Every head lives here, under decoder.*: the gradient
    diagnostic leaves it out and extract_v2.load_headless drops it."""

    def __init__(self, embed_dim, dec_dim, num_layers, num_heads, max_drop, activation, quantiles, references):
        super().__init__(embed_dim, dec_dim, num_layers, num_heads, max_drop, n_cont=1, activation=activation)
        self.head_cont = nn.Identity()
        self.qt = QuantileTransform(quantiles, references)
        self.cfm = CFMHead(dec_dim)
        self.diag = DiagHead(dec_dim, quantiles)


class MPMCFMNet(mpm.MPMNet):
    """The supervised arms' trunk, pretrained by masked reconstruction with MPMv2's CFM head (module docstring).
    encode() and no_weight_decay() are mpm.MPMNet's."""

    objective_name = OBJECTIVE

    def __init__(self, trunk, var_names, mask_rate, dec_layers, dec_heads, quantiles, references,
                 activation="gelu", dec_dim=mpm.DEFAULT_DEC_DIM):
        nn.Module.__init__(self)
        self.trunk = trunk
        _, self.type_idx, self.charge_idx, self.pt_idx = mpm.feature_groups(list(var_names))
        self.target_idx = target_index(var_names)
        self.mask_rate = float(mask_rate)
        self.id_weight = ID_WEIGHT
        embed_dim = trunk.mod.norm.normalized_shape[0]
        self.decoder = CFMDecoder(embed_dim, int(dec_dim), dec_layers, dec_heads, 128, activation,
                                  quantiles, references)
        self.flavour = flavour_lut()

    def forward(self, points, features, lorentz_vectors, mask):
        mod = self.trunk.mod
        with torch.no_grad():
            jet_p = jet_momentum(lorentz_vectors, mask)                     # every real particle, before trimming
            x, v, mask, _ = mod.trimmer(features, lorentz_vectors, mask, None)
            drop = mpm.draw_mask(mask, self.mask_rate)                      # (N, P) bool
            raw = raw_targets(x, v, jet_p, self.target_idx)[drop]          # (M, 7), row-major over (jet, slot)
            tid = mpm.id_target(x, self.type_idx, self.charge_idx)[drop]
            jet = drop.nonzero()[:, 0]
            pt = x[:, self.pt_idx, :]
            enc_mask = mask & ~drop.unsqueeze(1)
        z, _ = self.encode(x, v, enc_mask)
        sel, id_logits = self.decoder(z, drop, ~mask.squeeze(1), pt)
        return {"sel": sel, "id_logits": id_logits, "raw": raw, "tid": tid, "jet": jet}

    def terms(self, out):
        """{loss (the objective: CFM + 0.3 ID), loss_cfm, loss_ce, loss_diag}, and what validation reads."""
        raw, tid, sel = out["raw"], out["tid"], out["sel"]
        neutral = (tid == NEUTRAL_IDS[0]) | (tid == NEUTRAL_IDS[1])
        dec = self.decoder
        with torch.autocast(device_type=sel.device.type, enabled=False):
            z = dec.qt.transform(raw).float()
            ip = z[:, IP_COLS[0]:IP_COLS[-1] + 1]
            ip[neutral] = torch.randn(int(neutral.sum()), len(IP_COLS), device=z.device)
            n = z.shape[0]
            t = (torch.sigmoid(torch.randn(n, 1, device=z.device)) if self.training else val_times(n, z.device))
            eps = torch.randn_like(z)
            ctxt = dec.cfm.ctxt(sel.float())
            l_cfm = dec.cfm.loss(z, ctxt, t, eps)
            l_ce = F.cross_entropy(out["id_logits"].float(), tid, label_smoothing=ID_LABEL_SMOOTHING)
            logits = dec.diag(sel.detach().float())
            bins = dec.diag.bins(raw)
            l_diag = z.new_zeros(())
            for c in range(len(TARGETS)):
                rows = ~neutral if c in IP_COLS else torch.ones_like(neutral)
                if rows.any():
                    l_diag = l_diag + F.cross_entropy(logits[c][rows], bins[rows, c])
        loss = CFM_WEIGHT * l_cfm + ID_WEIGHT * l_ce
        return ({"loss": loss, "loss_cfm": l_cfm, "loss_ce": l_ce, "loss_diag": l_diag},
                {"neutral": neutral, "ctxt": ctxt, "logits": logits, "bins": bins})

    # ---- the hooks pretrain_v2.Objective calls for this model (objective_name == "mpm_cfm")
    def train_loss(self, *inputs):
        L, _ = self.terms(self(*inputs))
        if self.training and torch.is_grad_enabled():
            self.decoder.cfm.ema_update()          # as VectorDiffuser.get_loss: before the optimizer step
        return L["loss"] + DIAG_WEIGHT * L["loss_diag"], {k: v.detach() for k, v in L.items()}, None

    def grad_terms(self, *inputs):
        L, _ = self.terms(self(*inputs))
        return {"loss_cfm": CFM_WEIGHT * L["loss_cfm"], "id_weight_loss_ce": ID_WEIGHT * L["loss_ce"]}

    def val_batch(self, inputs, Z, dev, acc: dict):
        out = self(*inputs)
        L, ex = self.terms(out)
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + v.double()
        acc["batches"] = acc.get("batches", 0) + 1
        acc["n"] = acc.get("n", 0) + inputs[0].shape[0]
        pi, ti = out["id_logits"], out["tid"]
        nid = pi.shape[1]
        acc["id_correct"] = acc.get("id_correct", 0) + (pi.argmax(1) == ti).sum()
        acc["n_drop"] = acc.get("n_drop", 0) + ti.shape[0]
        acc["id_counts"] = acc.get("id_counts", 0) + torch.bincount(ti, minlength=nid).double()
        acc["id_hits"] = acc.get("id_hits", 0) + torch.bincount(ti[pi.argmax(1) == ti], minlength=nid).double()
        # gate 1: conditional binned cross-entropy and the bins' counts, per target (charged rows for IP targets), and
        # the counts by the masked particle's pT decile (its pt target) for the baseline H(bin | pT decile)
        charged = ~ex["neutral"]
        dec = torch.bucketize(out["raw"][:, 0].double(), self._pt_decile_edges())
        for c, name in enumerate(TARGETS):
            rows = charged if c in IP_COLS else torch.ones_like(charged)
            lp = torch.log_softmax(ex["logits"][c][rows].float(), -1)
            b = ex["bins"][rows, c]
            self._diag_acc(acc, name, lp, b, dec[rows])
            if c in SIGNED:
                k = (lp.shape[1] - 2) // 2
                self._diag_acc(acc, "abs_" + name, fold_logprob(lp, k), fold_bins(b, k), dec[rows])
        # gate 2: CFM samples of masked charged tracks in QCD jets, by flavour
        have = sum(len(t) for t in acc.get("gate_flav", []))
        if have < GATE_SAMPLE_CAP:
            fl = self.flavour.to(dev)[Z["_jet_label"].to(dev).long()][out["jet"]]
            idx = (charged & (fl >= 0)).nonzero().flatten()[::GATE_SAMPLE_STRIDE][:GATE_SAMPLE_CAP - have]
            if len(idx):
                with torch.autocast(device_type=dev.type, enabled=False):
                    zs = self.decoder.cfm.generate(torch.randn(len(idx), len(TARGETS), device=dev), ex["ctxt"][idx])
                rs = self.decoder.qt.inverse(zs)
                raw = out["raw"][idx]
                acc.setdefault("gate_flav", []).append(fl[idx].cpu())
                for c, name in ((D0, "d0"), (DZ, "dz")):
                    acc.setdefault(f"gate_sample_abs_{name}", []).append(rs[:, c].abs().float().cpu())
                    acc.setdefault(f"gate_true_abs_{name}", []).append(raw[:, c].abs().float().cpu())

    def _pt_decile_edges(self):
        """The 9 inner decile edges of the pt target, from the pinned table (references k / 10)."""
        q = self.decoder.qt.quantiles[0]
        idx = torch.round(torch.linspace(0, q.numel() - 1, PT_DECILES + 1, dtype=torch.float64))[1:-1].long()
        return q[idx.to(q.device)]

    @staticmethod
    def _diag_acc(acc, name, lp, b, dec):
        nb = lp.shape[1]
        acc[f"diag_nll_{name}"] = acc.get(f"diag_nll_{name}", 0.0) - lp.gather(1, b[:, None]).double().sum()
        acc[f"diag_counts_{name}"] = acc.get(f"diag_counts_{name}", 0) + torch.bincount(b, minlength=nb).double()
        acc[f"diag_joint_{name}"] = acc.get(f"diag_joint_{name}", 0) + torch.bincount(
            dec * nb + b, minlength=PT_DECILES * nb).double()

    @staticmethod
    def val_summary(acc: dict) -> dict:
        b = acc["batches"]
        counts = acc["id_counts"]
        out = {k: float(acc[k]) / b for k in ("loss", "loss_cfm", "loss_ce", "loss_diag")}
        out.update({"objective": OBJECTIVE, "id_acc": float(acc["id_correct"]) / max(int(acc["n_drop"]), 1),
                    "n_jets": int(acc["n"]), "n_drop": int(acc["n_drop"]),
                    "id_majority_share": float(counts.max() / counts.sum()), "id_counts": counts.tolist(),
                    "id_recall_per_class": (acc["id_hits"] / counts.clamp(min=1)).tolist()})
        diag = {}
        for name in TARGETS + ("abs_d0", "abs_dz"):
            cnt = acc[f"diag_counts_{name}"].double()
            n = float(cnt.sum())
            p = cnt[cnt > 0] / n
            joint = acc[f"diag_joint_{name}"].double().view(PT_DECILES, len(cnt))
            pj = joint / joint.sum(1, keepdim=True).clamp(min=1)
            h_pt = float(-(joint[joint > 0] * pj[joint > 0].log()).sum()) / max(n, 1.0)
            diag[name] = {"ce_nats": float(acc[f"diag_nll_{name}"]) / max(n, 1.0),
                          "marginal_entropy_nats": float(-(p * p.log()).sum()), "cond_entropy_pt_decile_nats": h_pt,
                          "rows": int(n), "bins": len(cnt)}
        out["diag"] = diag
        samples = {}
        if acc.get("gate_flav"):
            fl = torch.cat(acc["gate_flav"])
            cols = {k: torch.cat(acc[k]) for k in acc if k.startswith(("gate_sample_abs_", "gate_true_abs_"))}
            for i, f in enumerate(FLAVOURS):
                sel = fl == i
                rec = {"n": int(sel.sum())}
                for k, v in cols.items():
                    rec[k[len("gate_"):] + "_mean"] = float(v[sel].double().mean()) if rec["n"] else None
                    rec[k[len("gate_"):] + "_median"] = float(v[sel].median()) if rec["n"] else None
                samples[f] = rec
        out["gate_samples"] = samples
        return out
