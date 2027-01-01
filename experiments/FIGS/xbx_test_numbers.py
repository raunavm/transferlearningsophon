"""TEST NUMBERS of the present resonance study, to see the paper with the switch of xbx_data.py on before the study ends.

write() makes every file xbx_data.products() names from the first study's files with altered values, each marked. Called
by ssl_test_numbers.py --resonance in the render pod's clone only (scripts/build_render_job.py --xbx-test-numbers), where
every page of the paper says TEST NUMBERS, and by the tests in a temporary folder."""
from __future__ import annotations

import copy
import json
import pathlib

import xbx_data as XD

MARK = "TEST NUMBERS"
SCALE = 0.9                 # the made-up signal efficiency over the first study's
N_SIGNAL = {"xbb": 47758, "xbs": 49743}         # signal jets in the mass window of the whole test samples
N_TRAIN = 1_250_000


def _record(r: dict, n_s: int, scale: float) -> dict:
    """A read-out's record on n_s signal jets with its signal efficiency at every background efficiency times scale."""
    r = copy.deepcopy(r)
    r["n_s"], r["eps_s_at_star"] = n_s, r["eps_s_at_star"] * scale
    for k in ("eps_s", "eps_s_over_sqrt_eps_b"):
        r["curve"][k] = [x * scale for x in r["curve"][k]]
    return r


def _fit(doc: dict, sig: str, model: str, scale: float) -> dict:
    """A fit file of the present study's form from one of the first study's."""
    v = copy.deepcopy(doc["signals"][sig])
    v.update(n_train_per_class=N_TRAIN, head_samples=2 * N_TRAIN, repetition=1.0, n_sig_in_window=N_SIGNAL[sig])
    v.pop("head_samples_max", None)
    for k, r in v.items():
        if isinstance(r, dict) and "curve" in r:
            v[k] = _record(r, N_SIGNAL[sig], scale)
        elif k == "head" and r:
            v[k] = [_record(x, N_SIGNAL[sig], scale) for x in r]
    return {MARK: "not a result", **{k: x for k, x in doc.items() if k != "signals"}, "model": model, "grid": "v5",
            "checkpoint_sha256": f"test-{model}", "linear_only": "head" not in v, "signals": {sig: v}}


def write(data: pathlib.Path, scale: float = SCALE) -> list[pathlib.Path]:
    """Every product of the present study; the self-supervised runs' when their first study's are there and
    ssl_test_numbers.py has not written them."""
    if any((data / p).exists() for p in XD.products()):
        raise SystemExit("FATAL: products of the present resonance study are there already")
    read = lambda rel: json.loads((data / rel).read_text())      # noqa: E731
    src = lambda m: m.replace("-s3", "-s1") if "flavf" in m else m      # noqa: E731    the first study has two runs of these
    new = {}
    for s in XD.SIGNALS:
        for m in XD.class_models():
            doc = read(f"xbx/{s}/{src(m)}.json")
            doc["signals"][s]["linear"] = read(f"xbx_v5/{s}/{src(m)}.json")["signals"][s]["linear"]
            new[f"{XD.ROOT}/class/{s}/{m}.json"] = _fit(doc, s, m, scale)
        for m in XD.pooled_models():
            old = f"meantoken/xbx/{s}/{m}.json"
            doc = read(old if (data / old).exists() else f"xbx_v5/{s}/{m}.json")
            new[f"{XD.ROOT}/pooled/{s}/{m}.json"] = {**_fit(doc, s, m, scale), "readout": "pooled (test)", **({"checkpoint": "init_bn"} if m in XD.INIT else {})}
        for m in [pathlib.Path(p).stem for p in XD.ssl_products() if f"/{s}/" in p]:
            old, rel = f"xbx_ssl_v5/{s}/{m}.json", f"{XD.ROOT}/ssl/{s}/{m}.json"
            if (data / old).exists() and not (data / rel).exists():
                doc = read(old)      # v2_ssl compares the checkpoint with this model's other results
                new[rel] = {**_fit(doc, s, m, scale), "checkpoint_sha256": doc["checkpoint_sha256"]}
        for k in XD.SCRATCH_SEEDS:
            doc = _record(read(f"xbx_scratch/{s}/s{k}.json"), N_SIGNAL[s], scale)
            doc["training"] = {**doc["training"], "n_train_per_class": N_TRAIN}
            new[f"{XD.ROOT}/scratch/{s}/s{k}.json"] = {MARK: "not a result", **doc}
    new[XD.TRAINING] = {MARK: "not a result", "root": "test", "runs": {
        k: {**r, "gpu_hours": 20.0} for k, r in read("xbx_scratch_training/curves.json")["runs"].items()}}
    new[XD.STAGING] = {MARK: "not a result", **{s: {
        "n_train_per_class": N_TRAIN, "n_val_per_class": 25_600, "n_selected": 16_380_000, "n_qcd_heldout": 3_340_789,
        "signal_files": 196, "head_samples": 2 * N_TRAIN, "n_test": 102_000, "test_files": 30} for s in XD.SIGNALS}}
    for rel, doc in new.items():
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc))
    return [data / rel for rel in new]
