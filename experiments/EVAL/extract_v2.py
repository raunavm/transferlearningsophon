#!/usr/bin/env python3
"""Extraction v2: one pass over the test split, any set of checkpoints, and only
the rows each analysis needs.

WHY (audit 2026-09-29, B3, B4 and must-fix 3, 8). Three defects of the v1
caches (extract_features.py, 2,000,000 jets from epoch 79):

  1. Too few test jets. The b vs c two-prong rejection at 90 % signal
     efficiency rested on 6-12 passing background jets per model out of 11,876.
     v2 scores every jet of every probe task's classes in the whole test split
     (--feature-classes probe), so the count is set by the split, and reports
     how many background jets are expected to pass (class_counts.py).
  2. One checkpoint, the last. Four of 30 epoch-79 output layers are defective
     while their features probe normally. v2 takes the checkpoint as a
     parameter -- the best-validation one (from the run's per-epoch record) and
     any of epochs 70-79 -- and runs them all in ONE pass over the data, so
     every checkpoint sees the same jets in the same order.
  3. Storage. v1 kept float32 features for every jet. v2 keeps float16 features
     only for the rows an analysis reads, and for the output layer keeps only
     the per-jet scores the analyses use (head_scores), never K-wide logits:

       features     float16, rows whose native label is in --feature-classes
                    (all of the split), plus every row of the first
                    --prefix-features jets (the label-recovery and
                    representation-anomaly set, identical to the v1 caches' rows)
       head scores  for the anomaly rows (QCD and the six signals) in the first
                    --head-prefix jets and a stride sample (--diag-stride) of
                    them: argmax, P(QCD), the resonant-vs-QCD log-odds, P(own
                    class), and the two class-sum anomaly scores per signal,
                    computed from float32 logits with anomaly.py's own function

Output, per checkpoint:  <out>/<tag>/{features.npy, pooled.npy, rows.npy,
label188.npy, observers.npz, head_scores.npz, manifest.json}, tag = "best70",
"bestval", "wavg", "best70_bn", "bestval_bn", "init", "init_bn" or "e079" (resolve_checkpoints). Two tags that resolve
to the same file are extracted once: the first tag's directory holds the files,
the other is a symlink to it, and the manifest lists both under "tags".
rows.npy indexes the test stream, so any two checkpoints, runs or vocabularies are
row-aligned by construction and checked by the stream's label sha256.
pooled.npy (amendment A14) is the pooled-embedding readout, for the same rows as
features.npy: the mean over real particles of the trunk output after the eight
particle-attention blocks, before the class-attention blocks (PooledTap). It is
the readout of the self-supervised models, whose class token is never trained.
A checkpoint without an output layer -- the untrained trunk (init_trunk.pt), its
BatchNorm twin (init_bn_state.pt) or a self-supervised model -- keeps features and
pooled rows and no head_scores.npz.
observers.npz holds, for the same rows, the kinematics a windowed probe task cuts
on (jet_pt, jet_eta, jet_sdmass) and the mass-regression truth (genjet_sdmass):
without them bc_vs_rest's window cannot be applied and mass_resolution.py has no
target (verification 2026-10-01). genjet_sdmass is an observer of
configs/data/JetClassII_massreg.yaml only, which is JetClassII_base.yaml plus that
one observer, so the default data config is that file.
--keep-head-outputs (plan 2026-10-29, A6: no v2 model's mass-head output was kept)
adds head_outputs.npz for every checkpoint with an output layer: for every stream
row (the first --max-jets if set) the K class logits (float16), the regression
output column K (float32, "mass", with --num-reg 1), the native label, the row, and
HEAD_OBSERVERS, which need configs/data/JetClassII_massreg_obs.yaml (genjet_pt). It
is what mass_resolution.py --head and mass_sculpting.py read.

The model is the same code extract_features.py uses (build_model,
load_trunk_or_die); only the row selection and the storage differ.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def probe_classes() -> list[int]:
    """Every native class any probe task reads (probe.TASKS), windowed ones included."""
    probe = _load("probe", "experiments/EVAL/probe.py")
    out = set()
    for spec in probe.TASKS.values():
        out |= set(spec["signal"]) | set(spec["background"])
    return sorted(out)


# X->bc, X->cs and X->bq over the WHOLE split, whatever probe.TASKS says today:
# probe.py is gaining two single-pair b-vs-c tasks, X->bc vs X->bq and X->bc vs
# X->cs, with no kinematic window (2026-10-01), and a cache made before they land
# must already hold their rows. bc_vs_rest alone would keep them only inside the
# |V_cb| window.
FULL_RANGE_CLASS_NAMES = ("label_X_bc", "label_X_cs", "label_X_bq")


def full_range_classes() -> list[int]:
    an = _load("anomaly", "experiments/EVAL/anomaly.py")
    by_name = {r["class_name"]: int(r["jet_label"]) for r in an.read_map()}
    return sorted(by_name[n] for n in FULL_RANGE_CLASS_NAMES)


def probe_feature_rules() -> tuple[list[int], list[tuple[list[int], dict]]]:
    """(classes kept everywhere, [(classes, window)] kept only inside a window).

    A class that only a WINDOWED task reads (bc_vs_rest's background: X->bqq and
    all 27 QCD classes) is needed only inside that task's window; keeping it over
    the whole split stored 3.6 M QCD rows per model for ~0.1 M in-window ones
    (class_counts.py, 2026-09-30). A class any unwindowed task reads, and every
    FULL_RANGE_CLASS_NAMES class, is kept everywhere."""
    probe = _load("probe", "experiments/EVAL/probe.py")
    anywhere, windowed = set(full_range_classes()), []
    for spec in probe.TASKS.values():
        cls = set(spec["signal"]) | set(spec["background"])
        if spec.get("window"):
            windowed.append((sorted(cls), dict(spec["window"])))
        else:
            anywhere |= cls
    windowed = [(sorted(set(c) - anywhere), w) for c, w in windowed]
    return sorted(anywhere), [(c, w) for c, w in windowed if c]


def anomaly_classes() -> tuple[list[int], dict[str, int]]:
    """(QCD native labels, {signal name: native label}) of anomaly.py's suite."""
    an = _load("anomaly", "experiments/EVAL/anomaly.py")
    probe = _load("probe", "experiments/EVAL/probe.py")
    by_name = {r["class_name"]: int(r["jet_label"]) for r in an.read_map()}
    return probe.qcd_indices(), {s: by_name[s] for s in an.SIGNAL_SUITE}


def best_epoch(run_dir: pathlib.Path) -> int:
    """The global best epoch, amendment A14's sensitivity check (tag bestval; the primary
    is best_window_epoch): the epoch with the highest validation selection
    metric on the fixed sample (experiments/MTX/pretrain_v2.py writes it per epoch
    to metrics/epoch-EEE.json; strict improvement, so ties go to the earlier
    epoch). Recomputed from the per-epoch files and checked against the run's
    own best_epoch.json, which a restart could otherwise leave stale."""
    recs = sorted((run_dir / "metrics").glob("epoch-*.json"))
    if not recs:
        raise SystemExit(f"FATAL: {run_dir}/metrics holds no per-epoch record")
    vals = {}
    for f in recs:
        r = json.loads(f.read_text())
        vals[int(r["epoch"])] = float(r["selection"]["value"])
    best = min(vals, key=lambda e: (-vals[e], e))
    rec = json.loads((run_dir / "best_epoch.json").read_text())
    if int(rec["epoch"]) != best:
        raise SystemExit(f"FATAL: {run_dir}/best_epoch.json says epoch {rec['epoch']}, the "
                         f"per-epoch records say {best}")
    return best


def best_window_epoch(run_dir: pathlib.Path) -> int:
    """The v2 primary checkpoint (amendment A14): the first maximum of the selection
    metric within epochs 70-79, recomputed from metrics/epoch-070..079.json and checked
    against best_window_epoch.json by the fine-tuning resolver's own function."""
    return _load("ft_v2", "experiments/FT/ft_v2.py").window_best(run_dir)["epoch"]


WAVG_FILE = "net_wavg70-79_state.pt"
INIT_FILE = "init_trunk.pt"
INIT_BN_FILE, INIT_BN_JSON = "init_bn_state.pt", "init_bn.json"
# the checkpoints without an output layer whatever the run: the untrained trunk and its twin
HEADLESS_TAGS = ("init", "init_bn")


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bn_twin(run_dir: pathlib.Path, epoch: int) -> pathlib.Path:
    """net_epoch-<e>_bn_state.pt, the epoch's state file with BatchNorm statistics
    recomputed on the weight average's sample (experiments/MTX/bn_twins_v2.py; PRESPEC
    A14's BatchNorm rule fired), checked against its record: the epoch, the input's
    sha256 against the epoch's state file, and its own sha256."""
    state, meta = run_dir / f"net_epoch-{epoch}_bn_state.pt", run_dir / f"net_epoch-{epoch}_bn.json"
    if not meta.exists() or not state.exists():
        raise SystemExit(f"FATAL: {run_dir} has no BatchNorm twin of epoch {epoch}: "
                         "run experiments/MTX/bn_twins_v2.py on it")
    m = json.loads(meta.read_text())
    src = run_dir / f"net_epoch-{epoch}_state.pt"
    if int(m["epoch"]) != epoch or m["inputs"] != {str(epoch): _sha256(src)} or m["sha256"] != _sha256(state):
        raise SystemExit(f"FATAL: {meta} does not record {state.name} as the twin of {src.name}")
    return state


def init_bn_twin(run_dir: pathlib.Path) -> pathlib.Path:
    """init_bn_state.pt, the untrained trunk with BatchNorm statistics recomputed on the
    best70 twin's sample (experiments/MTX/bn_twins_v2.py --init), checked against its
    record: the input's sha256 against init_trunk.pt, and its own sha256."""
    state, meta = run_dir / INIT_BN_FILE, run_dir / INIT_BN_JSON
    if not meta.exists() or not state.exists():
        raise SystemExit(f"FATAL: {run_dir} has no BatchNorm twin of {INIT_FILE}: "
                         "run experiments/MTX/bn_twins_v2.py --init on it")
    m = json.loads(meta.read_text())
    if m["inputs"] != {"init": _sha256(run_dir / INIT_FILE)} or m["sha256"] != _sha256(state):
        raise SystemExit(f"FATAL: {meta} does not record {state.name} as the twin of {INIT_FILE}")
    return state


# kept beside the feature rows: the |V_cb| window's cuts and the mass truth
V2_OBSERVERS = ("jet_pt", "jet_eta", "jet_sdmass", "genjet_sdmass")
# kept beside the output layer's outputs (--keep-head-outputs): the mass response bins
# in jet_pt and genjet_sdmass, and the sculpting histograms in jet_sdmass
HEAD_OBSERVERS = V2_OBSERVERS + ("genjet_pt",)


def resolve_checkpoints(run_dir: pathlib.Path, spec: list[str]) -> list[tuple[str, pathlib.Path]]:
    """[(tag, path)] under the checkpoint rule (amendment A14):
      'best70'   primary: the first maximum on the fixed validation sample within
                 epochs 70-79, best_window_epoch()
      'bestval'  sensitivity check: the global best epoch, best_epoch()
      'wavg'     robustness: the weight average of epochs 70-79 that v2 pretraining
                 writes, net_wavg70-79_state.pt
      'init'     the untrained trunk the run started from, init_trunk.pt
      'init_bn'  init with BatchNorm statistics recomputed on best70_bn's sample, init_bn_twin()
      'best70_bn', 'bestval_bn'
                 best70 and bestval with BatchNorm statistics recomputed on the weight
                 average's sample (PRESPEC A14's BatchNorm rule), bn_twin()
      N, 'A-B'   single epochs, for diagnostics (v1 has no fixed validation sample
                 and no weight average of its own)
      <path>.pt  a checkpoint file outside the run's rule (the released Sophon model),
                 tag = the file's stem."""
    out = []
    for s in spec:
        if s.endswith(".pt"):
            out.append((pathlib.Path(s).stem, pathlib.Path(s)))
        elif s == "best70":
            out.append(("best70", run_dir / f"net_epoch-{best_window_epoch(run_dir)}_state.pt"))
        elif s in ("bestval", "best"):
            out.append(("bestval", run_dir / f"net_epoch-{best_epoch(run_dir)}_state.pt"))
        elif s == "wavg":
            out.append(("wavg", run_dir / WAVG_FILE))
        elif s == "init":
            out.append(("init", run_dir / INIT_FILE))
        elif s == "init_bn":
            out.append(("init_bn", init_bn_twin(run_dir)))
        elif s == "best70_bn":
            out.append(("best70_bn", bn_twin(run_dir, best_window_epoch(run_dir))))
        elif s == "bestval_bn":
            out.append(("bestval_bn", bn_twin(run_dir, best_epoch(run_dir))))
        elif "-" in s:
            a, b = (int(x) for x in s.split("-"))
            out += [(f"e{e:03d}", run_dir / f"net_epoch-{e}_state.pt") for e in range(a, b + 1)]
        else:
            out.append((f"e{int(s):03d}", run_dir / f"net_epoch-{int(s)}_state.pt"))
    missing = [str(p) for _, p in out if not p.exists()]
    if missing:
        raise SystemExit(f"FATAL: checkpoints missing: {missing[:3]}")
    return out


def aliases(ckpts: list[tuple[str, pathlib.Path]]) -> dict[str, str]:
    """{tag: the first tag resolving to the same file}: where best70 and bestval select
    the same epoch, the file is extracted once and both tags point at it."""
    first = {}
    return {t: first.setdefault(p.resolve(), t) for t, p in ckpts}


def pooled_mean(x, padding_mask, x_cls):
    """The mean over real particles of x, the input of the first class-attention block.

    weaver 0.4.17 (the image) passes x sequence-first, (P, N, C), with the class token
    (1, N, C); later weavers batch-first, (N, P, C), with (N, 1, C). padding_mask is
    (N, P) in both, True on padded particles: ParticleTransformer.forward sets
    padding_mask = ~mask.squeeze(1) after the trimmer, with mask 1 on real particles.
    The particle-attention blocks also write the padded positions (the mask hides them
    as keys, not as queries), so they are excluded here, not assumed zero."""
    import torch
    n, p = padding_mask.shape
    seq_first = tuple(x_cls.shape[:2]) == (1, n) and tuple(x.shape[:2]) == (p, n)
    if not seq_first and not (tuple(x_cls.shape[:2]) == (n, 1) and tuple(x.shape[:2]) == (n, p)):
        raise SystemExit(f"FATAL: class-attention input {tuple(x.shape)} with class token "
                         f"{tuple(x_cls.shape)} fits neither layout of padding mask {(n, p)}")
    if seq_first:
        x = x.transpose(0, 1)
    real = ~padding_mask.bool()
    s = x.float().masked_fill(~real.unsqueeze(-1), 0.0).sum(1)
    return s / real.sum(1, keepdim=True).clamp(min=1).to(s.dtype)


class PooledTap:
    """The pooled-embedding readout (amendment A14), captured where the first
    class-attention block reads the trunk output, by a forward pre-hook."""

    def __init__(self, model):
        mod = getattr(model, "mod", model)
        self.buf = None
        self.handle = mod.cls_blocks[0].register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, _module, args, kwargs):
        self.buf = pooled_mean(args[0], kwargs["padding_mask"], kwargs["x_cls"]).detach()

    def close(self):
        self.handle.remove()


def load_headless(model, path: pathlib.Path) -> dict:
    """Load a checkpoint that has no output layer into the classifier: the untrained
    trunk (init_trunk.pt, {"trunk": state} in ParticleTransformer's own names, from
    pretrain_v2.trunk_state) or a self-supervised model (MPMNet: trunk.mod.*, and a
    decoder.* that is dropped). All of it except the classifier's head must load, and
    nothing may be left over: strict=False would otherwise leave a random trunk."""
    import torch
    raw = torch.load(str(path), map_location="cpu", weights_only=True)
    if set(raw) == {"trunk"}:
        state, kind = {f"mod.{k}": v for k, v in raw["trunk"].items()}, "init_trunk"
    elif any(k.startswith("decoder.") for k in raw):
        stray = [k for k in raw if not k.startswith(("trunk.", "decoder."))]
        if stray:
            raise SystemExit(f"FATAL: {path}: keys outside trunk.* and decoder.*: {stray[:5]}")
        state, kind = {k[len("trunk."):]: v for k, v in raw.items() if k.startswith("trunk.")}, "mpm"
    else:
        raise SystemExit(f"FATAL: {path} is neither an initial trunk nor a self-supervised "
                         "checkpoint; a classifier checkpoint needs its --num-classes")
    if any(k.startswith("mod.fc.") for k in state):
        raise SystemExit(f"FATAL: {path} carries an output layer")
    # an epoch's file must hold a trained network, not the trunk the run started from
    init, epoch = path.parent / INIT_FILE, path.name.startswith("net_epoch-")
    if epoch and kind == "init_trunk":
        raise SystemExit(f"FATAL: {path} holds an initial trunk, not a trained epoch")
    if epoch and kind == "mpm" and init.exists():
        start = {f"mod.{k}": v for k, v in torch.load(str(init), map_location="cpu", weights_only=True)["trunk"].items()
                 if k.startswith("blocks.")}
        if start and all(k in state and torch.equal(state[k], v) for k, v in start.items()):
            raise SystemExit(f"FATAL: {path}: its particle-attention blocks equal {init}'s; the run never trained them")
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = sorted(k for k in missing if not k.startswith("mod.fc.")) + sorted(unexpected)
    if bad:
        raise SystemExit(f"FATAL: {path} did not load cleanly into the trunk: {bad[:10]} "
                         f"({len(bad)} keys)")
    return {"checkpoint": str(path), "format": kind, "trunk_tensors_loaded": len(state),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def head_loaded(prov: dict, path: pathlib.Path, keep_head: bool) -> dict:
    """The output layer's load counts (extract_features.load_trunk_or_die) for the manifest. With --keep-head-outputs
    a missing or unexpected head tensor is FATAL: load_trunk_or_die tolerates them (strict=False), and the kept
    outputs would then come from an output layer left at its random initialisation."""
    counts = {k: prov[k] for k in ("head_missing", "head_unexpected")}
    if keep_head and any(counts.values()):
        raise SystemExit(f"FATAL: {path}: {counts['head_missing']} output-layer tensors missing and "
                         f"{counts['head_unexpected']} unexpected; its head outputs would not be the checkpoint's")
    return counts


def head_score_columns(logits: np.ndarray, rung: str, signals: dict[str, int]) -> dict:
    """The per-jet output-layer scores the analyses read, from float32 logits.

    Class sums are anomaly.class_sum_without itself, so the anomaly analysis on
    these columns is the committed one on the committed definition."""
    an = _load("anomaly", "experiments/EVAL/anomaly.py")
    z = np.asarray(logits, dtype=np.float32)
    if rung == "none":
        # a vocabulary outside the contraction tree (random or flavour
        # partitions): no QCD node is defined, so no class sum either
        m = z.astype(np.float64).max(axis=1, keepdims=True)
        lse = np.log(np.exp(z.astype(np.float64) - m).sum(axis=1)) + m[:, 0]
        return {"argmax": z.argmax(axis=1).astype(np.int16), "logsumexp": lse.astype(np.float32)}
    node_of, res, qcd = an.node_roles(rung)
    zz = z.astype(np.float64)
    m = zz.max(axis=1, keepdims=True)
    lse = np.log(np.exp(zz - m).sum(axis=1)) + m[:, 0]
    lres = np.log(np.exp(zz[:, sorted(res)] - m).sum(axis=1)) + m[:, 0]
    lqcd = np.log(np.exp(zz[:, sorted(qcd)] - m).sum(axis=1)) + m[:, 0]
    out = {"argmax": z.argmax(axis=1).astype(np.int16),
           "p_qcd": np.exp(lqcd - lse).astype(np.float32),
           "logodds_res_qcd": (lres - lqcd).astype(np.float32),
           "logsumexp": lse.astype(np.float32)}
    for sig, lab in signals.items():
        out[f"class_sum|{sig}"] = an.class_sum_without(z, rung, {node_of[lab]}).astype(np.float32)
        out[f"class_sum_matched|{sig}"] = an.class_sum_without(
            z, rung, an.matched_nodes(rung, lab)).astype(np.float32)
    return out


class Selector:
    """Which stream rows are kept, as features and as head scores."""

    def __init__(self, feature_classes, prefix_features: int, head_classes, head_prefix: int,
                 diag_stride: int, windowed=()):
        self.fc = np.asarray(sorted(feature_classes), dtype=np.int64)
        self.windowed = [(np.asarray(c, dtype=np.int64), dict(w)) for c, w in windowed]
        self.prefix_features = int(prefix_features)
        self.hc = np.asarray(sorted(head_classes), dtype=np.int64)
        self.head_prefix = int(head_prefix)
        self.diag_stride = int(diag_stride)

    def feature_mask(self, rows: np.ndarray, labels: np.ndarray, obs: dict | None = None) -> np.ndarray:
        m = np.isin(labels, self.fc) | (rows < self.prefix_features)
        for cls, win in self.windowed:
            if obs is None or any(k not in obs for k in win):
                raise SystemExit(f"FATAL: a windowed feature rule needs observers {sorted(win)}")
            inside = np.isin(labels, cls)
            for k, (lo, hi) in win.items():
                v = np.asarray(obs[k])
                inside &= (v > lo) & (v < hi)
            m |= inside
        return m

    def head_mask(self, rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
        inside = rows < self.head_prefix
        diag = (rows % self.diag_stride == 0) if self.diag_stride else np.zeros_like(inside)
        return inside & (np.isin(labels, self.hc) | diag)


def run(batches, models: dict, selector: Selector, rung: str, k: int, signals: dict,
        tap_factory, to_inputs, features_at=None, observers=(), pooled_factory=None,
        heads_at=None, keep_head=False, head_max=0, num_reg=0) -> dict:
    """Stream `batches` (X, y) through every model; keep the selected rows.

    `features_at` names the checkpoints whose features are kept (default: all);
    the others keep head scores only. `heads_at` names the checkpoints that have
    an output layer (default: all); the others keep no head scores. `pooled_factory`
    taps the pooled embedding (PooledTap), kept for the feature rows. `observers`
    are kept for the feature rows (they are the stream's, so one copy serves every
    checkpoint). `keep_head` keeps, for every row (the first `head_max` if set) and
    every checkpoint in `heads_at`, the K class logits (float16) and regression column
    K (float32, when `num_reg`), with the HEAD_OBSERVERS of those rows. Separated from
    the loader so the selection and the storage are testable without weaver's data files."""
    features_at = set(models) if features_at is None else set(features_at)
    heads_at = set(models) if heads_at is None else set(heads_at)
    import torch
    keep = {t: {"feat": [], "pooled": [], "frow": [], "flab": [], "hrow": [], "hlab": [],
                "logits": [], "zrow": [], "zlab": [], "zlog": [], "zreg": []} for t in models}
    labels_all, n0 = [], 0
    kept_obs = {o: [] for o in observers}
    head_obs = {o: [] for o in HEAD_OBSERVERS} if keep_head else {}
    taps = {t: tap_factory(m) for t, m in models.items()}
    ptaps = {t: pooled_factory(m) for t, m in models.items()} if pooled_factory else {}
    with torch.no_grad():
        for item in batches:
            X, y = item[0], item[1]
            obs = item[2] if len(item) > 2 else None
            lab = np.asarray(y, dtype=np.int64)
            rows = np.arange(n0, n0 + lab.size)
            n0 += lab.size
            labels_all.append(lab.astype(np.int16))
            fm0 = selector.feature_mask(rows, lab, obs)
            hm0 = selector.head_mask(rows, lab) if heads_at else np.zeros_like(fm0)
            km0 = (rows < head_max if head_max else np.ones_like(fm0)) if keep_head and heads_at \
                else np.zeros_like(fm0)
            if km0.any():
                missing = [o for o in head_obs if obs is None or o not in obs]
                if missing:
                    raise SystemExit(f"FATAL: observers {missing} are not in the stream; "
                                     "--keep-head-outputs needs JetClassII_massreg_obs.yaml")
                for o in head_obs:
                    head_obs[o].append(np.asarray(obs[o])[km0].astype(np.float32))
            if features_at and kept_obs:
                missing = [o for o in kept_obs if obs is None or o not in obs]
                if missing:
                    raise SystemExit(f"FATAL: observers {missing} are not in the stream; "
                                     "the data config must list them")
                for o in kept_obs:
                    kept_obs[o].append(np.asarray(obs[o])[fm0].astype(np.float32))
            need = (fm0 if features_at else np.zeros_like(fm0)) | hm0 | km0
            if not need.any():
                continue
            inputs = to_inputs(X, need)
            for t, model in models.items():
                fm = fm0 if t in features_at else np.zeros_like(fm0)
                hm = hm0 if t in heads_at else np.zeros_like(fm0)
                km = km0 if t in heads_at else np.zeros_like(fm0)
                if not (fm | hm | km).any():
                    continue
                out = model(*inputs)
                f = taps[t].buf.float().cpu().numpy()
                zall = out.float().cpu().numpy()
                z = zall[:, :k]
                sub_f, sub_h = fm[need], hm[need]
                if km.any():
                    if zall.shape[1] != k + num_reg:
                        raise SystemExit(f"FATAL: {t}: {zall.shape[1]} outputs, not {k} classes "
                                         f"+ {num_reg} regression")
                    sub_k = km[need]
                    keep[t]["zrow"].append(rows[km])
                    keep[t]["zlab"].append(lab[km].astype(np.int16))
                    keep[t]["zlog"].append(z[sub_k].astype(np.float16))
                    keep[t]["zreg"].append(zall[sub_k, k:].astype(np.float32))
                keep[t]["feat"].append(f[sub_f].astype(np.float16))
                if t in ptaps:
                    if ptaps[t].buf is None:
                        raise SystemExit(f"FATAL: {t}: the pooled-embedding tap did not fire")
                    keep[t]["pooled"].append(ptaps[t].buf.float().cpu().numpy()[sub_f].astype(np.float16))
                    ptaps[t].buf = None
                keep[t]["frow"].append(rows[fm])
                keep[t]["flab"].append(lab[fm].astype(np.int16))
                keep[t]["hrow"].append(rows[hm])
                keep[t]["hlab"].append(lab[hm].astype(np.int16))
                keep[t]["logits"].append(z[sub_h].astype(np.float32))
    for tp in [*taps.values(), *ptaps.values()]:
        tp.close()
    L = np.concatenate(labels_all) if labels_all else np.zeros(0, np.int16)
    res = {"n_stream": int(L.size), "label188_sha256": hashlib.sha256(L.tobytes()).hexdigest(),
           "labels": L, "checkpoints": {},
           "observers": {o: (np.concatenate(v) if v else np.zeros(0, np.float32))
                         for o, v in kept_obs.items()},
           "head_observers": {o: (np.concatenate(v) if v else np.zeros(0, np.float32))
                              for o, v in head_obs.items()}}
    for t, kv in keep.items():
        cat = lambda xs, dt, w=None: (np.concatenate(xs) if xs else
                                      np.zeros((0,) if w is None else (0, w), dt))
        logits = cat(kv["logits"], np.float32, k)
        ho = None
        if keep_head and t in heads_at:
            ho = {"rows": cat(kv["zrow"], np.int64), "label188": cat(kv["zlab"], np.int16),
                  "logits": cat(kv["zlog"], np.float16, k)}
            if num_reg:
                ho["mass"] = cat(kv["zreg"], np.float32, num_reg)[:, 0]
        res["checkpoints"][t] = {
            "features": cat(kv["feat"], np.float16, 128),
            "pooled": cat(kv["pooled"], np.float16, 128) if t in ptaps else None,
            "rows": cat(kv["frow"], np.int64), "label188": cat(kv["flab"], np.int16),
            "has_head": t in heads_at,
            "head_rows": cat(kv["hrow"], np.int64), "head_label188": cat(kv["hlab"], np.int16),
            "head": head_score_columns(logits, rung, signals) if logits.shape[0] else {},
            "head_outputs": ho}
    return res


def merge_draws(res: dict) -> None:
    """Replace the draws <tag>~0..n-1 of a multiple-imputation variant by <tag>, the mean of their
    features (and pooled embeddings). The draws are the same jets in the same order; no head."""
    groups = {}
    for t in list(res["checkpoints"]):
        if "~" in t:
            groups.setdefault(t.split("~")[0], []).append(t)
    for tag, parts in groups.items():
        parts.sort(key=lambda t: int(t.split("~")[1]))
        cs = [res["checkpoints"].pop(t) for t in parts]
        for c in cs[1:]:
            if not (np.array_equal(c["rows"], cs[0]["rows"]) and np.array_equal(c["label188"], cs[0]["label188"])):
                raise SystemExit(f"FATAL: the draws of {tag} hold different jets")
        mean = lambda key: (None if cs[0].get(key) is None else
                            np.mean([c[key].astype(np.float32) for c in cs], axis=0).astype(np.float16))
        empty = np.zeros(0, np.int64)
        res["checkpoints"][tag] = {**cs[0], "features": mean("features"), "pooled": mean("pooled"),
                                   "has_head": False, "head": {}, "head_rows": empty,
                                   "head_label188": empty.astype(np.int16), "head_outputs": None}


def write(out: pathlib.Path, res: dict, meta: dict, alias: dict | None = None) -> dict:
    """One directory per checkpoint file; the manifest is written last, so a directory
    with a manifest is complete. `alias` ({tag: tag holding its files}, aliases())
    adds a symlink for each tag that resolved to a file another tag holds."""
    alias = alias or {}
    sizes = {}
    for tag, c in res["checkpoints"].items():
        d = out / tag
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "features.npy", c["features"])
        if c.get("pooled") is not None:
            np.save(d / "pooled.npy", c["pooled"])
        np.save(d / "rows.npy", c["rows"])
        np.save(d / "label188.npy", c["label188"])
        if c.get("has_head", True):
            np.savez_compressed(d / "head_scores.npz", rows=c["head_rows"],
                                label188=c["head_label188"], **c["head"])
        obs = {}
        if c["rows"].size and res.get("observers"):
            obs = res["observers"]
            bad = [o for o, v in obs.items() if v.shape[0] != c["rows"].size]
            if bad:
                raise SystemExit(f"FATAL: observers {bad} are not aligned with {tag}'s rows")
            np.savez(d / "observers.npz", **obs)
        ho = c.get("head_outputs")
        if ho is not None:
            hobs = res.get("head_observers") or {}
            bad = [o for o, v in hobs.items() if v.shape[0] != ho["rows"].size]
            if bad or set(hobs) != set(HEAD_OBSERVERS):
                raise SystemExit(f"FATAL: head observers {sorted(hobs)} missing or not aligned "
                                 f"with {tag}'s head outputs")
            np.savez(d / "head_outputs.npz", **ho, **hobs)
        man = {**meta, **meta["checkpoints"][tag], "tag": tag,
               "tags": [tag] + sorted(a for a, t in alias.items() if t == tag and a != tag),
               "n_stream": res["n_stream"], "stream_label188_sha256": res["label188_sha256"],
               "n_feature_rows": int(c["rows"].size), "n_head_rows": int(c["head_rows"].size),
               "has_head": bool(c.get("has_head", True)),
               "pooled": None if c.get("pooled") is None else (
                   "mean over real particles of the trunk output after the particle-attention "
                   "blocks, before the class-attention blocks (amendment A14)"),
               "features_dtype": "float16",
               "rows_sha256": hashlib.sha256(c["rows"].tobytes()).hexdigest(),
               "head_rows_sha256": hashlib.sha256(c["head_rows"].tobytes()).hexdigest(),
               "observers": sorted(obs),
               "observers_sha256": (hashlib.sha256((d / "observers.npz").read_bytes()).hexdigest()
                                    if obs else None),
               "head_outputs": None if ho is None else {
                   "n": int(ho["rows"].size), "logits": "float16, the K class outputs",
                   "mass": "mass" in ho, "observers": sorted(HEAD_OBSERVERS),
                   "label188_sha256": hashlib.sha256(ho["label188"].tobytes()).hexdigest(),
                   "sha256": hashlib.sha256((d / "head_outputs.npz").read_bytes()).hexdigest()}}
        man.pop("checkpoints", None)
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
        sizes[tag] = sum(p.stat().st_size for p in d.iterdir())
    for a, t in sorted(alias.items()):
        if a == t:
            continue
        link = out / a
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            raise SystemExit(f"FATAL: {link} holds an extraction of its own; {a} now resolves "
                             f"to the file {t} holds")
        link.symlink_to(t, target_is_directory=True)
    return sizes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True, type=pathlib.Path)
    ap.add_argument("--rung", required=True,
                    help="the vocabulary the model was trained on, a column of the "
                         "contraction-tree map, or 'none' for a vocabulary outside it")
    ap.add_argument("--num-classes", type=int, required=True,
                    help="the output layer's classes; 0 for a run without one (self-supervised)")
    ap.add_argument("--num-reg", type=int, default=0)
    ap.add_argument("--checkpoints", nargs="+", required=True,
                    help="'best70', 'bestval', 'wavg', 'init', 'init_bn', 'best70_bn', 'bestval_bn', an "
                         "epoch, or a range 'A-B' (e.g. best70 bestval wavg best70_bn bestval_bn)")
    ap.add_argument("--data-test", nargs="+", required=True)
    ap.add_argument("--data-config", default=str(REPO / "configs/data/JetClassII_massreg.yaml"),
                    help="JetClassII_massreg.yaml = JetClassII_base.yaml + genjet_sdmass")
    ap.add_argument("--observers", nargs="*", default=list(V2_OBSERVERS),
                    help="observers kept beside the feature rows (observers.npz)")
    ap.add_argument("--max-jets", type=int, default=0, help="0 = the whole split")
    ap.add_argument("--feature-classes", nargs="*", default=["probe"],
                    help="native labels whose features are kept everywhere; 'probe' = "
                         "every probe task's classes; nothing = none")
    ap.add_argument("--features-at", nargs="*", default=None,
                    help="checkpoint tags whose features are kept (e.g. bestval wavg); "
                         "default every checkpoint; the rest keep head scores only")
    ap.add_argument("--prefix-features", type=int, default=0,
                    help="also keep features of every row among the first N jets")
    ap.add_argument("--head-prefix", type=int, default=2_000_000)
    ap.add_argument("--no-anomaly-rows", action="store_true",
                    help="head scores only for the stride sample, not the anomaly rows")
    ap.add_argument("--diag-stride", type=int, default=40)
    ap.add_argument("--align-with", type=pathlib.Path, default=None,
                    help="a v1 cache whose label188.npy must equal this stream's first rows")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--no-pooled", action="store_true",
                    help="keep the class-token features only, not the pooled embedding (the "
                         "downstream linear probes read the class token)")
    ap.add_argument("--keep-head-outputs", action="store_true",
                    help="also keep every row's K class logits, regression column K and "
                         "HEAD_OBSERVERS (head_outputs.npz; needs JetClassII_massreg_obs.yaml)")
    ap.add_argument("--variants", nargs="*", default=[],
                    help="input variants of the missing-feature control (experiments/EVAL/input_variants.py: "
                         "mtop mqg itop iqg ntop nqg itop4 iqg4), each extracted beside its checkpoint as "
                         "<tag>.<variant>")
    ap.add_argument("--impute-ref", type=pathlib.Path, default=None,
                    help="the imputation reference (input_variants.py ref) the i* variants draw from")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)

    import torch
    from weaver.utils.dataset import SimpleIterDataset
    from weaver.utils.data.config import DataConfig
    ex = _load("extract_features", "experiments/EVAL/extract_features.py")
    tf32 = ex.strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    windowed = []
    if a.feature_classes == ["probe"]:
        fcls, windowed = probe_feature_rules()
    else:
        fcls = [int(x) for x in a.feature_classes]
    qcd, signals = anomaly_classes()
    hcls = [] if a.no_anomaly_rows else qcd + list(signals.values())
    sel = Selector(fcls, a.prefix_features, hcls, a.head_prefix, a.diag_stride, windowed)
    ckpts = resolve_checkpoints(a.run_dir, a.checkpoints)
    expected = [t for t, _ in ckpts] + [f"{t}.{v}" for t, _ in ckpts for v in a.variants]
    done = [t for t in expected if (a.out / t / "manifest.json").exists()]
    if len(done) == len(expected):
        print("every checkpoint already extracted")
        return 0
    alias = aliases(ckpts)
    # no output layer: the untrained trunk and its twin, and every checkpoint of a self-supervised run
    headless = {t for t, _ in ckpts if t in HEADLESS_TAGS or a.num_classes == 0}

    dc = DataConfig.load(a.data_config, load_observers=True)
    absent = [o for o in [*a.observers, *(HEAD_OBSERVERS if a.keep_head_outputs else ())]
              if o not in dc.observer_names]
    if absent:
        raise SystemExit(f"FATAL: {a.data_config} does not list the observers {absent}")
    models, meta = {}, {"run_dir": str(a.run_dir), "rung": a.rung, "num_classes": a.num_classes,
                        "num_reg": a.num_reg, "data_config": a.data_config,
                        "data_config_sha256": hashlib.sha256(
                            pathlib.Path(a.data_config).read_bytes()).hexdigest(),
                        "n_test_files": len(a.data_test), "max_jets": a.max_jets,
                        "feature_classes": fcls, "feature_windowed": windowed,
                        "prefix_features": a.prefix_features,
                        "head_classes": hcls, "head_prefix": a.head_prefix,
                        "diag_stride": a.diag_stride, "signals": signals,
                        "device": str(device), "device_name": ex.device_name(device),
                        "tf32": tf32, "checkpoints": {}, "keep_head_outputs": a.keep_head_outputs,
                        "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
    for tag, path in ckpts:
        if alias[tag] != tag:
            continue                    # the same file as an earlier tag: extracted once
        # a checkpoint without an output layer gets a one-wide one, never read, so the
        # class-token tap on its input fires
        m = ex.build_model(dc, a.num_classes + a.num_reg if a.num_classes else 1)
        prov = (load_headless(m, path) if tag in headless
                else ex.load_trunk_or_die(m, path, a.num_classes, a.num_reg))
        models[tag] = m.to(device).eval()
        meta["checkpoints"][tag] = {"checkpoint": str(path), "checkpoint_sha256": prov["sha256"],
                                    **({"checkpoint_format": prov["format"]} if tag in headless
                                       else head_loaded(prov, path, a.keep_head_outputs))}
    if a.variants:
        iv = _load("input_variants", "experiments/EVAL/input_variants.py")
        s = iv.slots(iv.pf_names(dc))
        ref = iv.load_ref(a.impute_ref) if any(v.startswith("i") for v in a.variants) else None
        fidx = list(dc.input_names).index("pf_features")
        meta["variants"] = {"names": list(a.variants), "slots": s, "impute_ref": str(a.impute_ref) if ref else None,
                            "impute_ref_sha256": hashlib.sha256(a.impute_ref.read_bytes()).hexdigest() if ref else None}
        draws = set()
        for tag in list(models):
            fill = iv.input_bn_mean(models[tag]) if any(v.startswith("n") for v in a.variants) else None
            for v in a.variants:
                mc = {**meta["checkpoints"][tag], "variant": v}
                if v.endswith("4"):         # multiple imputation: one pass per draw, averaged in merge_draws
                    for j in range(iv.DRAWS):
                        models[f"{tag}.{v}~{j}"] = iv.wrap(models[tag], iv.Variant(v, s, ref, draw=j), fidx)
                        draws.add(f"{tag}.{v}~{j}")
                    mc["draws"] = iv.DRAWS
                else:
                    models[f"{tag}.{v}"] = iv.wrap(models[tag], iv.Variant(v, s, ref, fill=fill), fidx)
                if v.startswith("n"):
                    mc["fill"] = [float(fill[i]) for i in range(len(fill))]
                meta["checkpoints"][f"{tag}.{v}"] = mc
        headless |= {f"{t}.{v}" for t in headless for v in a.variants} | draws
    print(f"{len(models)} checkpoints on {device}: {list(models)}"
          f"{''.join(f', {t} = {s}' for t, s in alias.items() if t != s)}", flush=True)

    ds = SimpleIterDataset({"_": list(a.data_test)}, a.data_config, for_training=False,
                           fetch_by_files=True, fetch_step=1, name="extract_v2")
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, drop_last=False,
                                         num_workers=1, pin_memory=True, persistent_workers=False)
    label_name = dc.label_names[0]
    t0, seen = time.time(), [0]

    def batches():
        for X, y, Z in loader:
            yield X, y[label_name].cpu().numpy(), {k: np.asarray(v) for k, v in Z.items()}
            seen[0] += len(y[label_name])
            if seen[0] % (a.batch_size * 400) < a.batch_size:
                print(f"  {seen[0]:,} jets  {seen[0] / (time.time() - t0):.0f} jets/s", flush=True)
            if a.max_jets and seen[0] >= a.max_jets:
                return

    def to_inputs(X, need):
        idx = torch.from_numpy(np.flatnonzero(need))
        return [X[k][idx].to(device, non_blocking=True) for k in dc.input_names]

    features_at = None if a.features_at is None else {alias.get(t, t) for t in a.features_at}
    res = run(batches(), models, sel, a.rung, a.num_classes, signals, ex.ClsTap, to_inputs,
              features_at=features_at, observers=a.observers,
              pooled_factory=None if a.no_pooled else PooledTap,
              heads_at=set(models) - headless, keep_head=a.keep_head_outputs,
              head_max=a.max_jets, num_reg=a.num_reg)
    if a.keep_head_outputs and a.max_jets and res["n_stream"] < a.max_jets:
        raise SystemExit(f"FATAL: the stream ended at {res['n_stream']:,} jets, short of "
                         f"--max-jets {a.max_jets:,}")
    meta["features_at"] = sorted(features_at) if features_at is not None else sorted(models)
    if a.head_prefix and res["n_stream"] < a.head_prefix and not a.max_jets:
        raise SystemExit(f"FATAL: the stream ended at {res['n_stream']:,} jets, inside the "
                         f"head prefix of {a.head_prefix:,}")
    if a.align_with is not None:
        # a v1 cache (stride 1) is the first N rows of this same stream: the
        # anomaly draws and the probes index those rows, so they must agree
        v1 = np.load(a.align_with / "label188.npy")
        if not np.array_equal(res["labels"][:v1.size], v1):
            raise SystemExit(f"FATAL: this stream's first {v1.size:,} labels differ from "
                             f"{a.align_with}; not the same jets in the same order")
        meta["aligned_with"] = {"cache": str(a.align_with), "n": int(v1.size),
                                "label188_sha256": hashlib.sha256(v1.tobytes()).hexdigest()}
    merge_draws(res)
    sizes = write(a.out, res, meta, alias)
    print(json.dumps({t: f"{s / 1e9:.3f} GB" for t, s in sizes.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
