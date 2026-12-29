#!/usr/bin/env python3
"""The two branches of a finished run with generator matching (ParT_sophon_arch_gen.GenMatchNet) as runs of their own, in
the label-only runs' format, so that every extraction, probe and fine-tuning reads them unchanged.

  <run>gcont-s<k>   the matching branch: the jet encoder with the second class attention in place of the first. Its output
                    layers are the matching projection's first layer (128 -> 512; Sophon++ uses it the same way) and a layer
                    of zeros, so every jet gets the same class outputs and nothing can be read from them.
  <run>gcls-s<k>    the classification branch with the class outputs as trained.

Each folder gets the state of the reported checkpoint alone (best of epochs 70-79, ft_v2.window_best), the run's epoch
records, and export.json (source, its sha256, the branch), DONE last. Nothing existing is overwritten.

    python3 experiments/MTX/export_branch.py /data/results/mtx_v2/mtx-l188gen-s1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "FT"))
import ft_v2  # noqa: E402

CLASS_ATTENTION = ("cls_token", "cls_blocks.", "norm.")
RECORDS = ("best_window_epoch.json", "best_epoch.json", "recipe.json")


def branch_state(state: dict, branch: str) -> dict:
    jet = {k: v for k, v in state.items() if k.startswith("mod.")}
    if branch == "gcls":
        return jet
    cont = {"mod." + k[len("cont."):]: v for k, v in state.items() if k.startswith("cont.")}
    swapped = {k for k in jet if k[len("mod."):].startswith(CLASS_ATTENTION)}
    if set(cont) != swapped:
        raise SystemExit(f"FATAL: the branches differ in their tensors: {sorted(set(cont) ^ swapped)[:5]}")
    out = jet | cont
    for v in ("weight", "bias"):
        first, last = f"mod.fc.0.0.{v}", f"mod.fc.1.{v}"
        if state[f"cont_proj.0.{v}"].shape != jet[first].shape:
            raise SystemExit("FATAL: the matching projection's first layer has another shape than the classifier's")
        out[first], out[last] = state[f"cont_proj.0.{v}"], torch.zeros_like(jet[last])
    return out


def export(run: pathlib.Path) -> list[pathlib.Path]:
    m = re.fullmatch(r"(mtx-\w+)gen-s(\d+)", run.name)
    if not m or not (run / "DONE").exists():
        raise SystemExit(f"FATAL: {run} is not a finished run with generator matching")
    epoch = ft_v2.window_best(run)["epoch"]
    src = run / f"net_epoch-{epoch}_state.pt"
    state = torch.load(src, map_location="cpu", weights_only=True)
    done = []
    for branch in ("gcont", "gcls"):
        out = run.with_name(f"{m[1]}{branch}-s{m[2]}")
        done.append(out)
        if (out / "DONE").exists():
            print(f"[export] {out} exists", flush=True)
            continue
        out.mkdir(exist_ok=True)
        shutil.copytree(run / "metrics", out / "metrics", dirs_exist_ok=True)
        for f in RECORDS:
            shutil.copy2(run / f, out / f)
        torch.save(branch_state(state, branch), out / src.name)
        (out / "export.json").write_text(json.dumps({"source": str(src), "source_sha256": ft_v2.sha256_file(src),
            "sha256": ft_v2.sha256_file(out / src.name), "branch": branch, "class_outputs": branch == "gcls"}, indent=1))
        shutil.copy2(run / "DONE", out / "DONE")
        print(f"[export] {out}: epoch {epoch}", flush=True)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=pathlib.Path, nargs="+")
    for r in ap.parse_args().run:
        export(r)
