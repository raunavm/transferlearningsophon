#!/usr/bin/env python3
"""Emit experiments/FT/k8s/job-ft-*-raunav.yaml -- the fine-tuning legs of the
journal paper (DECISIONS_PENDING item 14), their subset builders, and the CPU
smoke that validates every code path on the image before a GPU is spent.

    job-ft-subsets-jc2-raunav   CPU   nested N-jet JetClass-II subsets, 3 seeds
    job-ft-subsets-jc1-raunav   CPU   nested N-jet JetClass-I subsets, 3 seeds
    job-ft-smoke-raunav         CPU   hybrid mass loop, both fine-tune paths,
                                      subset writers, checkpoint loads -- tiny
    job-ft-legs-raunav          GPU   leg 1 (in-domain recovery) then leg 2
                                      (JetClass-I, the pileup shift), every
                                      (init, N, seed), resumable per fine-tune

THE DESIGN THE LEGS IMPLEMENT (item 14, addendum 2)
---------------------------------------------------
inits    r16q1-s2 / s3 / s4 (coarse, three pretraining seeds), l162-s1b (fine),
         sophon-public (the released 188-class model, an UNCONTROLLED reference
         row: different recipe, hardware and seed), scratch
N        1e4, 1e5, 1e6 jets, nested, from experiments/FT/make_subsets.py
seeds    3 fine-tuning seeds per (init, N) -- the field's 2026 standard
         (2606.14870 §III.B: 3; 2606.19781: 5; 2607.23377: 5)
epochs   50 / 30 / 10 at N = 1e4 / 1e5 / 1e6. weaver floors steps at
         samples_per_epoch // batch_size and drops the last partial batch, so
         the budget is 486,400 / 2,995,200 / 9,999,360 optimizer examples, not
         5e5 / 3e6 / 1e7; batch_size and steps_per_epoch go in each manifest.
         Validation stays at 200k every epoch even at N=1e4, where that is ~20x
         the training compute (~1 GPU-day over the wave): best-epoch selection
         is noisiest exactly at the smallest N, which is the headline cell.
         weaver
         keeps the best-validation epoch; every epoch checkpoint is kept
rate     1e-4 for a pretrained trunk; from scratch 5e-4 (the pretraining rate) in
         v1, and ParT's own 1e-3 in every v2 from-scratch reference (BASELINE
         RECIPES below)
head     re-initialised: --exclude-model-weights 'mod\\.fc\\..*'
leg 1    R16_Q1 -> the 162-way vocabulary on JetClass-II; readout = frozen
         features on the paper's own 2,000,000-jet test subset, the SAME file
         list (hence the same jets, in the same order) as features_v2, taken
         verbatim from job-extract-mtx-r16q1-s2-raunav.yaml, plus the 162 logits
leg 2    the 10-class JetClass-I task at its Sophon preprocessing (E1 arm S's
         config, weights: block removed); readout = weaver --predict on the
         first two test_20M files of every class; the E1 arm S checkpoints are
         scored on the SAME subset once, as the N_max scratch reference
no reweighting on subsets: configs/finetune/ (see build_finetune_configs.py)

ONE GPU JOB, SEQUENTIAL. CLAUDE.md caps running pods at five and this wave
already holds a training pod; a single pod holding one GPU for the whole sweep
is what the cap allows, and every fine-tune is resumable (DONE marker; a
partial directory is moved aside, never overwritten) so an eviction costs one
fine-tune, not the sweep.

Run:  python3 scripts/build_ft_jobs.py [--pin TAG]
      python3 scripts/build_ft_jobs.py --wave3 --bench-v2 --later scratch-v2 mpm-s1-v2 \\
          --pin-not-yet-tagged          # the baselines' own recipes (BASELINE RECIPES)
      python3 scripts/build_ft_jobs.py --v2-readouts --pin-not-yet-tagged   # the v2 read-outs
      python3 scripts/build_ft_jobs.py --v2-leg188 --pin-not-yet-tagged     # 188 classes, top check
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import re
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ssl_guards  # noqa: E402

OUT_DIR = ROOT / "experiments" / "FT" / "k8s"
EXTRACT_SPEC = ROOT / "experiments" / "EVAL" / "k8s" / "job-extract-mtx-r16q1-s2-raunav.yaml"
PIN = "mtx-s1.21"
IMAGE = "gitlab-registry.nrp-nautilus.io/escheuller/transfer-learning:cu121"
LAMBDA = "5.0"
# E0b's pinned sha256 of the released Sophon checkpoint (job-massreg-e0b-extract).
SOPHON_SHA256 = "cc7c33b522e796b5bbf0aa9bb5b01361c964f4ef3acebdd9682d7519c095b824"

JC1_CLASSES = "HToBB HToCC HToGG HToWW2Q1L HToWW4Q TTBar TTBarLep WToQQ ZToQQ ZJetsToNuNu"

# name : checkpoint : K of that checkpoint's head (0 = no head to check: from
# scratch, or the self-supervised init) : the fine-tuning seeds THIS init runs.
#
# THE SEEDS TRAVEL WITH THE INIT since 2026-09-18. The approved design makes the
# PRETRAINING seed the unit of replication -- one fine-tuning seed from every
# pretrained checkpoint -- and keeps three fine-tuning seeds only where the
# fine-tuning spread is itself the measurement. These six are that sub-study
# (waves 1 and 2): their seeds ARE FT_SEEDS, asserted below, and waves 1 and 2
# still emit the single global `for S in 1 2 3`, so their specs do not move by
# a byte. The per-init seeds are read by wave 3 and the v2 benchmarks only.
INITS = [
    ("r16q1-s2", "/data/results/mtx/mtx-r16q1-s2/net_epoch-79_state.pt", 17, [1, 2, 3]),
    ("r16q1-s3", "/data/results/mtx/mtx-r16q1-s3/net_epoch-79_state.pt", 17, [1, 2, 3]),
    ("r16q1-s4", "/data/results/mtx/mtx-r16q1-s4/net_epoch-79_state.pt", 17, [1, 2, 3]),
    ("l162-s1b", "/data/results/mtx/mtx-l162-s1b/net_epoch-79_state.pt", 162, [1, 2, 3]),
    ("sophon-public", "/workspace/sophon_public.pt", 188, [1, 2, 3]),
    ("scratch", "", 0, [1, 2, 3]),
]
# N = 1e3 ADDED 2026-09-12 (DECISIONS_PENDING item 25, option B). docs/PRD_PLAN
# 4.1 asks for it because every N-sweep paper reaches it and the vocabulary
# effect is predicted to be LARGEST there; top and q/g already run it.
SIZES = [1_000, 10_000, 100_000, 1_000_000]
EPOCHS = {1_000: 50, 10_000: 50, 100_000: 30, 1_000_000: 10}

# OPTIMIZER STEPS, HELD FIXED -- the whole of option B.
#
# `--samples-per-epoch` is what weaver turns into steps_per_epoch (train.py:1006,
# samples // batch_size). At N=1e3 the naive choice `--samples-per-epoch 1000`
# with 50 epochs gives 50 * (1000/512) ~ 100 optimizer steps, an ORDER OF
# MAGNITUDE fewer than the ~1,000 the N=1e4 cell gets. That cell would measure
# under-training, not the vocabulary effect, in the one place 4.1 predicts the
# effect is largest -- and it would read as "the coarse arm collapses at 1e3".
#
# So the TRAINING SET stays 1,000 jets -- that is the controlled variable -- and
# an "epoch" becomes ten passes over it. Same compute as the N=1e4 cell, same 50
# validation passes, and the best-validation-epoch checkpoint rule applied at
# identical granularity, which is what makes the two comparable at all.
#
# WEAVER SUPPORTS THIS AND IT WAS VERIFIED, NOT ASSUMED (2026-09-12). Setting
# --samples-per-epoch puts the loader in infinity_mode (train.py:286), and
# _SimpleIter._try_get_next calls restart() on exhaustion rather than stopping
# (dataset.py:309-312). restart() RE-SHUFFLES the file list (dataset.py:183-184)
# and _preprocess re-shuffles rows on every load, so the ten cycles are ten
# independently shuffled passes, NOT a replay of one ordering. That mattered:
# a replay would make the 1e3 cell's optimizer trajectory incomparable to every
# other cell's. Checked against the installed weaver 0.4.17 source, the same
# version the image carries.
SAMPLES_PER_EPOCH = {1_000: 10_000}   # else: N itself
FT_SEEDS = [1, 2, 3]
assert all(seeds == FT_SEEDS for *_, seeds in INITS), (
    "waves 1 and 2 loop over the global FT_SEEDS; an init whose own seeds differ "
    "would be recorded as running seeds it does not run")
LR_PRETRAINED, LR_SCRATCH = "1e-4", "5e-4"

# The published top / q-g recipe (docs/PRD_PLAN.md 4.1 `[V G]`). BENCH_HEAD_MULT
# is what makes the trunk/head pair 1e-4 / 5e-3: weaver sets the matched
# parameters to `start_lr * mult`, so writing 50 here fixes BOTH numbers from
# LR_PRETRAINED and they cannot drift apart. NMAX_REPS is the benchmark's
# convention of a median over 9 head re-initialisations, top only, at N_max
# only, pretrained only.
BENCH_EPOCHS = 20
BENCH_HEAD_MULT = 50
BENCH_SETS = ["top", "qg"]
NMAX_REPS = list(range(1, 10))
assert float(LR_PRETRAINED) * BENCH_HEAD_MULT == 5e-3, (
    "the published head rate is 5e-3; trunk x mult must equal it")
assert len(NMAX_REPS) == 9


def test2m_list() -> str:
    """The 335-file --data-test list of the paper's feature extraction, verbatim."""
    text = EXTRACT_SPEC.read_text()
    m = re.search(r"--data-test ((?:/jc2/jet_data/\S+\.parquet ?)+)", text)
    if not m:
        sys.exit(f"FATAL: no --data-test list in {EXTRACT_SPEC}")
    files = m.group(1).split()
    if len(files) != 335:
        sys.exit(f"FATAL: expected 335 test files in {EXTRACT_SPEC.name}, found {len(files)}")
    return " ".join(files)


PREAMBLE = """          set -euo pipefail
          # Clone the pinned TAG (not a branch): every job in this wave runs the
          # same code, and a job that queues for days cannot pick up a later
          # commit when it finally starts.
          git clone --depth 1 --branch "${REPO_REF}" \\
            https://github.com/raunavm/transferlearningsophon.git \\
            /workspace/transferlearningsophon
          cd /workspace/transferlearningsophon
          git rev-parse HEAD
          pip install --no-cache-dir -q pyarrow || exit 1
          export PYTHONUNBUFFERED=1
"""

SPLIT_GUARD = """          # Split guard, as in every training job: count files that EXIST.
          TRAIN_FILES=(/jc2/jet_data/Res2P_{0000..0199}.parquet /jc2/jet_data/Res34P_{0000..0859}.parquet /jc2/jet_data/QCD_{0000..0279}.parquet)
          VAL_FILES=(/jc2/jet_data/Res2P_{0200..0249}.parquet /jc2/jet_data/Res34P_{0860..1074}.parquet /jc2/jet_data/QCD_{0280..0349}.parquet)
          n_present () { local n=0; for f in "$@"; do [ -f "$f" ] && n=$((n+1)); done; echo $n; }
          [ "$(n_present "${TRAIN_FILES[@]}")" -eq 1340 ] || { echo "FATAL: train split incomplete on the PVC"; exit 1; }
          [ "$(n_present "${VAL_FILES[@]}")" -eq 335 ] || { echo "FATAL: val split incomplete on the PVC"; exit 1; }
"""

SPACE_GUARD = """          # CLAUDE.md: check free space before a write of this size.
          FREE_G=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
          echo "free on /data: ${FREE_G}G"
          [ "${FREE_G}" -ge 100 ] || { echo "FATAL: ${FREE_G}G free on /data, need 100G"; exit 1; }
"""

FETCH_SOPHON = """          # The released checkpoint is gitignored, so it is never in the clone, and
          # it is not on the PVC. Fetch it as E0b did and pin it to E0b's sha256.
          SOPHON=/workspace/sophon_public.pt
          curl -fsSL -o "${SOPHON}" https://huggingface.co/jet-universe/sophon/resolve/main/models/JetClassII_Sophon/model.pt
          GOT=$(sha256sum "${SOPHON}" | cut -d' ' -f1)
          [ "${GOT}" = "__SOPHON_SHA256__" ] || { echo "FATAL: public checkpoint sha256 ${GOT} != E0b pin __SOPHON_SHA256__"; exit 1; }
"""

SUBSETS_JC2 = PREAMBLE + """
          OUT=/data/finetune/jc2
          # NO BARE DONE SHORT-CIRCUIT. make_subsets.py compares the stored
          # manifest against the request being made -- sizes, seeds, n_files,
          # take_fraction -- and either refuses loudly or grows the grid. A
          # `[ -f DONE ] && exit 0` in front of that MASKS all of it: when item
          # 25 added N=1e3 to SIZES this job re-ran, printed "already built" and
          # exited 0 while the N=1e3 subsets were never written, which the legs
          # only discover days later as a missing parquet.
          [ -f ${OUT}/manifest.json ] && head -40 ${OUT}/manifest.json
""" + SPLIT_GUARD + SPACE_GUARD + """
          # 61 train files per seed (9 Res2P / 39 Res34P / 13 QCD): choose_files
          # rounds each family separately, so --n-files 60 reads 61 (and 12 val
          # files reads 13). manifest.json records the realised n_files_used.
          # 30% of each file's SELECTED rows -> a ~1.5M-row pool per seed, of which
          # the nested 1e4 / 1e5 / 1e6 subsets are prefixes of one shuffle.
          python3 experiments/FT/make_subsets.py jc2 \\
            --train-files "${TRAIN_FILES[@]}" --val-files "${VAL_FILES[@]}" \\
            --out ${OUT} --sizes __SIZES__ --seeds 1 2 3 \\
            --n-files 60 --take-fraction 0.30 --val-size 200000 --n-val-files 12
          ls -la ${OUT}; du -sh ${OUT}
"""

SUBSETS_BENCH = PREAMBLE + """
          # The two published benchmarks (legs 3 and 4), staged by
          # scripts/stage_downstream.py.
          #
          # q/g reads qg_v2, NOT qg. The first staging gave every electron and
          # muon constituent the opposite electric charge -- sign(pdgid) is
          # right for 211/321/2212 but PDG 11 and 13 are the NEGATIVE leptons
          # -- and part_charge is an input feature of
          # configs/finetune/EnergyFlowQG.yaml, so that was a defect in the
          # training data. The wrong copy is left in place rather than
          # overwritten; see DECISIONS_PENDING.
          src_for () { case $1 in
            top) echo "/data/finetune/top";;
            qg)  echo "/data/finetune/qg_v2";;
            *) echo "FATAL: no source for $1" >&2; exit 1;; esac; }
          for D in top qg; do
            S=$(src_for ${D})
            [ -d "${S}" ] || { echo "FATAL: ${S} not staged"; exit 1; }
          done
""" + SPACE_GUARD + """
          # top ships train/val/test. qg ships 20 chunks of 100,000 with no split;
          # make_subsets splits them 16/2/2, which is the 1.6M/200k/200k that
          # ParticleNet (1902.08570) calls the recommended splitting.
          #
          # The shuffle inside make_subsets is load-bearing here, not hygiene:
          # top_train stores its rows in blocks of 10 sharing a label, so a
          # contiguous window's class fraction is sqrt(10) times noisier than an
          # iid draw (MEASURED 3.01x at N=1e3, 3.12x at N=1e4), and the first
          # 1,000 rows of the file are 46.0% top. Cutting the small-N points off
          # the front would bias the headline cell of the scaling curve, with
          # nothing erroring. tests/test_bench_subsets.py binds this.
          sizes_for () { case $1 in
            top) echo "1000 10000 100000 1200000";;
            qg)  echo "1000 10000 100000 1600000";;
            *) echo "FATAL: no grid for $1" >&2; exit 1;; esac; }
          for D in top qg; do
            # docs/PRD_PLAN.md 4.1: top {1e3, 1e4, 1e5, 1.2e6} (2606.14870's grid),
            # q/g {1e3, 1e4, 1e5, 1.6e6}. N_max is each benchmark's OWN training
            # split -- 1,211,000 for top and 16 x 100,000 for q/g -- so the two
            # rows drop into the community tables rather than a size we invented.
            # N=1e3 is in the grid because every N-sweep paper reaches it and the
            # vocabulary effect is predicted largest there; it is also the cell the
            # block structure would have damaged most (SD 0.048 unshuffled).
            S=$(src_for ${D}); O=${S}_sub
            python3 experiments/FT/make_subsets.py bench --dataset ${D} \\
              --src ${S} --out ${O} \\
              --sizes $(sizes_for ${D}) --seeds 1 2 3 --val-size 200000
            ls -la ${O}; du -sh ${O}
          done
"""


# ---------------------------------------------------------------- legs 3 and 4
# THE TWO PUBLISHED BENCHMARKS. These are the rows that drop into the community
# tables, so the recipe is the benchmark's, not ours (docs/PRD_PLAN.md 4.1,
# `[V G]`): 20 epochs, trunk 1e-4 with the head at 50x via weaver's lr_mult,
# CONSTANT lr (--lr-scheduler none, not weaver's flat+decay default), weight
# decay 0.01, and median + spread over head re-initialisations.
#
# The 50x is not a free parameter: 1e-4 x 50 = 5e-3 is exactly the published
# 1e-4 trunk / 5e-3 head. weaver applies `args.start_lr * mult_factor` to every
# parameter matching the pattern, so the ratio is set once and cannot drift
# between the two numbers. Scratch takes a single 5e-4 and NO lr_mult -- there
# is no pretrained trunk to hold back, and 5e-4 is the scratch rate, not 5e-3.
#
# q/g reads qg_v2_sub. The first staging inverted the electric charge of every
# electron and muon constituent (PDG 11 and 13 are the NEGATIVE leptons) and
# part_charge is an input feature here.
LEGS_BENCH = PREAMBLE + """
          ROOT_OUT=/data/results/ft
          mkdir -p ${ROOT_OUT}
          src_for () { case $1 in
            top) echo "/data/finetune/top";;
            qg)  echo "/data/finetune/qg_v2";;
            *) echo "FATAL: no source for $1" >&2; exit 1;; esac; }
          cfg_for () { case $1 in
            top) echo "configs/finetune/TopReference.yaml";;
            qg)  echo "configs/finetune/EnergyFlowQG.yaml";;
            *) echo "FATAL: no config for $1" >&2; exit 1;; esac; }
          sizes_for () { case $1 in
            top) echo "1000 10000 100000 1200000";;
            qg)  echo "1000 10000 100000 1600000";;
            *) echo "FATAL: no grid for $1" >&2; exit 1;; esac; }
          nmax_for () { case $1 in
            top) echo 1200000;; qg) echo 1600000;;
            *) echo "FATAL: no N_max for $1" >&2; exit 1;; esac; }
          test_for () { case $1 in
            top) echo "$(src_for top)/top_test.parquet";;
            qg)  echo "$(src_for qg)/qg_chunk18.parquet $(src_for qg)/qg_chunk19.parquet";;
            *) echo "FATAL: no test files for $1" >&2; exit 1;; esac; }

          for D in __BENCH_SETS__; do
            S=$(src_for ${D}); O=${S}_sub
            [ -f ${O}/DONE ] || { echo "FATAL: ${O}/DONE absent -- run ft-subsets-bench first"; exit 1; }
            for f in $(test_for ${D}); do
              [ -f "${f}" ] || { echo "FATAL: ${D}: no test file ${f}"; exit 1; }
            done
            [ -f "$(cfg_for ${D})" ] || { echo "FATAL: ${D}: no $(cfg_for ${D})"; exit 1; }
          done
""" + SPACE_GUARD + """
          space_ok () { local p=$(df --output=pcent /data | tail -1 | tr -dc 0-9); local g=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); echo "/data ${p}% used, ${g}G free"; [ "$p" -lt 85 ] && [ "$g" -ge 50 ] || { echo "FATAL: /data at ${p}% used, ${g}G free: stop and ask the PI"; exit 1; }; }
          FAIL_MARK=${ROOT_OUT}/FAILED_BENCH
          [ -f ${FAIL_MARK} ] && { echo "FATAL: an earlier attempt failed twice: $(cat ${FAIL_MARK}). Fix it, then remove ${FAIL_MARK}"; exit 1; }
          attempt_ok () { local o=$1; local n=$(ls -d ${o}.partial.* 2>/dev/null | wc -l); [ "$n" -ge 2 ] && { echo "${o} failed ${n} times" | tee ${FAIL_MARK}; exit 1; }; return 0; }

""" + FETCH_SOPHON + """
          INITS="__INITS__"
          for spec in ${INITS}; do
            name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}; k=${rest#*:}
            [ "${name}" = "scratch" ] && continue
            [ -f "${ckpt}" ] || { echo "FATAL: ${name}: no ${ckpt}"; exit 1; }
          done

          # The benchmark recipe, set in ONE place. --lr-scheduler none is the
          # constant LR the published recipe specifies; weaver's default is
          # flat+decay, which would silently anneal and make the row not
          # comparable to the community table.
          BENCH="--use-amp --batch-size 512 --num-workers 2 --fetch-by-files --fetch-step 1 \
            --optimizer ranger --lr-scheduler none --num-epochs __BENCH_EPOCHS__ \
            --optimizer-option weight_decay 0.01"
          # An ARRAY, not a string. The value carries parentheses and single
          # quotes; as a plain string it is re-split on expansion and the
          # parens reach the shell as syntax.
          HEAD_MULT=(--optimizer-option lr_mult "(r'mod\\.fc\\..*', __HEAD_MULT__)")

          # CELL ORDER: smoke cell, then every full-training-set cell, then the
          # rest. The two confirmatory benchmark predictions (C2 on quark/gluon
          # and C3 on top tagging, docs/PRESPEC_2026-09.md 3) are BOTH defined
          # on the full training set only. Walking sizes ascending inside a
          # dataset loop -- which is what the grid literally is -- puts them
          # last, and puts C2 behind the whole top-tagging block, so an
          # interrupted wave yields a pile of small-N cells and NEITHER
          # confirmatory result. The order below is the only thing that
          # changes: same cells, same recipe, same seeds, same sizes_for
          # string. The smoke cell stays first so the cheapest cell still
          # proves the pipeline before a ~3 h cell can fail late on a config
          # error (plan section 5: "One smallest-size cell per dataset is
          # smoke-tested first"). Re-walked cells are skipped by the DONE
          # check below, so the passes cannot duplicate work.
          SMOKE_NAME=$(set -- ${INITS}; echo ${1%%:*})
          for PASS in smoke nmax rest; do
          for D in __BENCH_SETS__; do
            SUB=$(src_for ${D})_sub; CFG=$(cfg_for ${D}); TEST=$(test_for ${D})
            NMAX=$(nmax_for ${D})
            for spec in ${INITS}; do
              name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}
              for N in $(sizes_for ${D}); do
                case ${PASS} in
                  smoke) { [ "${N}" = "1000" ] && [ "${name}" = "${SMOKE_NAME}" ]; } || continue ;;
                  nmax)  [ "${N}" = "${NMAX}" ] || continue ;;
                  rest)  [ "${N}" = "${NMAX}" ] && continue ;;
                esac
                # 9 head re-inits at N_max, top only, pretrained arms only --
                # the benchmark's convention for the headline cell
                # (docs/PRD_PLAN.md 4.1). Everywhere else the three
                # fine-tuning seeds are the spread.
                REPS="__FT_SEEDS__"
                if [ "${D}" = "top" ] && [ "${N}" = "${NMAX}" ] && [ -n "${ckpt}" ]; then
                  REPS="__NMAX_REPS__"
                fi
                for S in ${REPS}; do
                  # S is the TRAINING seed (head init, data order, dropout).
                  # DSEED indexes the data subset and is a different thing.
                  # Tying them together made "9 head re-initialisations" demand
                  # 9 training subsets, but make_subsets writes 3 -- so reps
                  # 4..9 read train_N..._s{4..9}.parquet, which do not exist,
                  # and weaver dies in a worker with a message naming no file.
                  # Holding the data fixed is also what the published
                  # convention MEANS (docs/PRD_PLAN.md 4.1): the spread is over
                  # re-initialisations, not over resampled training sets.
                  DSEED=${S}
                  [ "${REPS}" = "__NMAX_REPS__" ] && DSEED=1
                  OUT=${ROOT_OUT}/leg_${D}/${name}/N${N}/s${S}
                  [ -f ${OUT}/DONE ] && { echo "skip ${OUT} (DONE)"; continue; }
                  space_ok
                  attempt_ok ${OUT}
                  [ -d ${OUT} ] && mv ${OUT} ${OUT}.partial.$(date -u +%s)
                  mkdir -p ${OUT}
                  if [ -n "${ckpt}" ]; then
                    LOAD=(--load-model-weights ${ckpt} --exclude-model-weights "mod\\.fc\\..*")
                    LR=__LR_PRE__; MULT=("${HEAD_MULT[@]}")
                  else
                    LOAD=(); LR=__LR_SCRATCH__; MULT=()
                  fi
                  python3 experiments/FT/smoke_checks.py manifest --out ${OUT}/ft_manifest.json \
                    leg=${D} init=${name} checkpoint=${ckpt} n_train=${N} ft_seed=${S} \
                    lr=${LR} head_lr_mult=__HEAD_MULT__ epochs=__BENCH_EPOCHS__ lr_schedule=constant \
                    weight_decay=0.01 subset=${SUB}/train_N${N}_s${DSEED}.parquet \
                    data_config=${CFG} num_classes=2 batch_size=512 steps_per_epoch=$((N/512))
                  python3 experiments/E1/seed_weaver.py --seed ${S} --lean-val-metrics \
                    --data-train ${SUB}/train_N${N}_s${DSEED}.parquet --data-val ${SUB}/val.parquet \
                    --data-config ${CFG} \
                    --network-config experiments/MTX/ParT_sophon_arch_mtx.py -o num_classes 2 -o fc_params '[(512,0.1)]' \
                    ${BENCH} ${MULT[@]+"${MULT[@]}"} --start-lr ${LR} --samples-per-epoch ${N} --samples-per-epoch-val 200000 \
                    ${LOAD[@]+"${LOAD[@]}"} --model-prefix ${OUT}/net --log ${OUT}/train.log 2>&1 | tee ${OUT}/stdout.log
                  [ -z "${ckpt}" ] || python3 experiments/FT/smoke_checks.py load-log --log ${OUT}/stdout.log
                  # The 50x must appear in weaver's own log, or the row is not
                  # the published recipe and nothing else would say so.
                  if [ -n "${ckpt}" ]; then
                    grep -q "Parameters with lr multiplied by __HEAD_MULT__" ${OUT}/stdout.log || {
                      echo "FATAL: weaver did not apply the head lr multiplier; the trunk/head"
                      echo "       ratio is not the published 1e-4/5e-3."; exit 1; }
                  fi
                  python3 experiments/EVAL/extract_features.py --checkpoint ${OUT}/net_best_epoch_state.pt \
                    --num-classes 2 --arm FT_${D}_${name}_N${N}_s${S} \
                    --data-config ${CFG} --data-test ${TEST} --observers jet_pt jet_energy \
                    --out ${OUT}/features --batch-size 512 --num-workers 1 --fetch-step 1 --save-logits
                  touch ${OUT}/DONE
                done
              done
            done
          done
          done
          echo "FT BENCH LEGS COMPLETE"
"""

SUBSETS_JC1 = PREAMBLE + """
          OUT=/data/finetune/jc1
          # NO BARE DONE SHORT-CIRCUIT. make_subsets.py compares the stored
          # manifest against the request being made -- sizes, seeds, n_files,
          # take_fraction -- and either refuses loudly or grows the grid. A
          # `[ -f DONE ] && exit 0` in front of that MASKS all of it: when item
          # 25 added N=1e3 to SIZES this job re-ran, printed "already built" and
          # exited 0 while the N=1e3 subsets were never written, which the legs
          # only discover days later as a missing parquet.
          [ -f ${OUT}/manifest.json ] && head -40 ${OUT}/manifest.json
          for C in __JC1_CLASSES__; do
            n=$(find /data/JetClass/Pythia/train_100M -maxdepth 1 -name "${C}_*.root" 2>/dev/null | wc -l || true)
            v=$(find /data/JetClass/Pythia/val_5M -maxdepth 1 -name "${C}_*.root" 2>/dev/null | wc -l || true)
            echo "${C}: ${n} train files, ${v} val files"
            [ "${n}" -ge 2 ] && [ "${v}" -ge 1 ] || { echo "FATAL: ${C}: JetClass-I files missing on the PVC"; exit 1; }
          done
""" + SPACE_GUARD + """
          # Balanced: 1e5 jets per class from 2 random 100k-jet files per class
          # per seed; val: 2e4 per class from one val_5M file per class.
          python3 experiments/FT/make_subsets.py jc1 \\
            --train-dir /data/JetClass/Pythia/train_100M --val-dir /data/JetClass/Pythia/val_5M \\
            --out ${OUT} --sizes __SIZES__ --seeds 1 2 3 \\
            --files-per-class 2 --val-per-class 20000
          ls -la ${OUT}; du -sh ${OUT}
"""

SMOKE = PREAMBLE + """
          S=/data/results/ft/smoke/$(date -u +%Y%m%dT%H%M%SZ)
          mkdir -p ${S}
          python3 -c "import weaver, torch, awkward, uproot; print('weaver', getattr(weaver, '__version__', '?'), 'torch', torch.__version__, 'awkward', awkward.__version__, 'uproot', uproot.__version__)"
          CKPT=/data/results/mtx/mtx-r16q1-s2/net_epoch-79_state.pt
          [ -f "${CKPT}" ] || { echo "FATAL: no ${CKPT}"; exit 1; }
          # --gpus "" on EVERY weaver call: it defaults to GPU 0 and model_setup does
          # model.to(device) before anything else (see job-mtx-makeweight-raunav).
          W="--batch-size 128 --num-workers 1 --fetch-by-files --fetch-step 1 --optimizer ranger"

          echo "===== [1/5] hybrid class+mass loop, R16_Q1_MASS, 2 tiny epochs on CPU ====="
          mkdir -p ${S}/hybrid
          python3 experiments/E1/seed_weaver.py --seed 1 --lean-val-metrics --mass-lambda __LAMBDA__ \\
            --data-train Res2P:/jc2/jet_data/Res2P_0000.parquet Res34P:/jc2/jet_data/Res34P_0000.parquet QCD:/jc2/jet_data/QCD_0000.parquet \\
            --data-val /jc2/jet_data/Res2P_0200.parquet /jc2/jet_data/Res34P_0860.parquet /jc2/jet_data/QCD_0280.parquet \\
            --data-config configs/arms/R16_Q1_MASS.yaml \\
            --network-config experiments/MTX/ParT_sophon_arch_mass.py -o num_classes 17 -o fc_params '[(512,0.1)]' \\
            --gpus "" ${W} --start-lr 5e-4 --samples-per-epoch 2048 --samples-per-epoch-val 1024 --num-epochs 2 \\
            --model-prefix ${S}/hybrid/net --log ${S}/hybrid/train.log 2>&1 | tee ${S}/hybrid/stdout.log
          grep -q "hybrid class+mass loop installed" ${S}/hybrid/stdout.log || { echo "FATAL: hybrid loop not installed"; exit 1; }
          grep -q "AvgLossReg" ${S}/hybrid/stdout.log || { echo "FATAL: no regression loss logged -- stock loop ran"; exit 1; }
          python3 experiments/FT/smoke_checks.py head-width --checkpoint ${S}/hybrid/net_best_epoch_state.pt --expect 18

          echo "===== [2/5] subset writers, tiny ====="
          python3 experiments/FT/make_subsets.py jc2 \\
            --train-files /jc2/jet_data/Res2P_0001.parquet /jc2/jet_data/Res34P_0001.parquet /jc2/jet_data/QCD_0001.parquet \\
            --val-files /jc2/jet_data/Res2P_0201.parquet /jc2/jet_data/Res34P_0861.parquet /jc2/jet_data/QCD_0281.parquet \\
            --out ${S}/sub2 --sizes 1000 4000 --seeds 1 --n-files 3 --take-fraction 0.05 --val-size 500 --n-val-files 3
          python3 experiments/FT/make_subsets.py jc1 \\
            --train-dir /data/JetClass/Pythia/train_100M --val-dir /data/JetClass/Pythia/val_5M \\
            --out ${S}/sub1 --sizes 1000 4000 --seeds 1 --files-per-class 1 --val-per-class 50

          echo "===== [3/5] leg-1 path: R16_Q1 trunk -> 162-way head, 2 tiny epochs, features ====="
          python3 experiments/EVAL/extract_features.py --checkpoint ${CKPT} --num-classes 17 --arm R16_Q1 \\
            --data-test /jc2/jet_data/Res2P_0250.parquet --out ${S}/selfcheck --self-check-only
          mkdir -p ${S}/leg1
          python3 experiments/E1/seed_weaver.py --seed 1 --lean-val-metrics \\
            --data-train ${S}/sub2/train_N4000_s1.parquet --data-val ${S}/sub2/val.parquet \\
            --data-config configs/finetune/JetClassII_L162_noweight.yaml \\
            --network-config experiments/MTX/ParT_sophon_arch_mtx.py -o num_classes 162 -o fc_params '[(512,0.1)]' \\
            --gpus "" ${W} --start-lr 1e-4 --samples-per-epoch 4000 --samples-per-epoch-val 500 --num-epochs 2 \\
            --load-model-weights ${CKPT} --exclude-model-weights 'mod\\.fc\\..*' \\
            --model-prefix ${S}/leg1/net --log ${S}/leg1/train.log 2>&1 | tee ${S}/leg1/stdout.log
          python3 experiments/FT/smoke_checks.py load-log --log ${S}/leg1/stdout.log
          # weaver writes net_best_epoch_state.pt only when validation accuracy
          # beats its initial best of 0 (train.py:820,847); two tiny epochs at 162
          # classes can stay at exactly 0.0 (attempt 1 did). Fall back to the last
          # epoch here only: the production legs train 10-50 epochs and use the
          # best-epoch file unconditionally. Step [1/5] exercises the best-epoch path.
          BEST1=${S}/leg1/net_best_epoch_state.pt
          [ -f ${BEST1} ] || { echo "no best-epoch file (validation accuracy stayed at 0); using the last epoch"; BEST1=$(ls ${S}/leg1/net_epoch-*_state.pt | sort -V | tail -1); }
          python3 experiments/FT/smoke_checks.py head-width --checkpoint ${BEST1} --expect 162
          python3 experiments/EVAL/extract_features.py --checkpoint ${BEST1} --num-classes 162 --arm FT_SMOKE \\
            --data-config configs/data/JetClassII_base.yaml \\
            --data-test /jc2/jet_data/Res2P_0250.parquet /jc2/jet_data/Res34P_1075.parquet /jc2/jet_data/QCD_0350.parquet \\
            --out ${S}/leg1/features_v2 --batch-size 256 --num-workers 1 --fetch-step 1 --max-jets 3000 --save-logits
          python3 experiments/FT/smoke_checks.py features --dir ${S}/leg1/features_v2 --n 3000 --k 162

          echo "===== [4/5] leg-2 path: JetClass-I parquet subset, 2 tiny epochs, predict ====="
          mkdir -p ${S}/leg2
          python3 experiments/E1/seed_weaver.py --seed 1 --lean-val-metrics \\
            --data-train ${S}/sub1/train_N4000_s1.parquet --data-val ${S}/sub1/val.parquet \\
            --data-config configs/finetune/JetClassI_sophon_noweight.yaml \\
            --network-config experiments/E1/ParT_sophon_arch_10c.py -o num_classes 10 -o fc_params '[(512,0.1)]' \\
            --gpus "" ${W} --start-lr 1e-4 --samples-per-epoch 4000 --samples-per-epoch-val 500 --num-epochs 2 \\
            --load-model-weights ${CKPT} --exclude-model-weights 'mod\\.fc\\..*' \\
            --model-prefix ${S}/leg2/net --log ${S}/leg2/train.log 2>&1 | tee ${S}/leg2/stdout.log
          python3 experiments/FT/smoke_checks.py load-log --log ${S}/leg2/stdout.log
          BEST2=${S}/leg2/net_best_epoch_state.pt
          [ -f ${BEST2} ] || { echo "no best-epoch file (validation accuracy stayed at 0); using the last epoch"; BEST2=$(ls ${S}/leg2/net_epoch-*_state.pt | sort -V | tail -1); }
          T1=$(ls /data/JetClass/Pythia/test_20M/HToBB_*.root | sort | head -1)
          weaver --predict --gpus "" --data-test ${S}/sub1/val.parquet ${T1} \\
            --data-config configs/finetune/JetClassI_sophon_noweight.yaml \\
            --network-config experiments/E1/ParT_sophon_arch_10c.py -o num_classes 10 -o fc_params '[(512,0.1)]' \\
            --model-prefix ${BEST2} --predict-output ${S}/leg2/pred.root \\
            --batch-size 256 --num-workers 1 --fetch-by-files --fetch-step 1 2>&1 | tail -5
          python3 -c "import uproot,sys; f=uproot.open('${S}/leg2/pred.root'); t=f[[k for k in f.keys() if not k.startswith('_')][0]]; n=t.num_entries; s=[b for b in t.keys() if b.startswith('score_')]; print('pred entries', n, 'score branches', len(s)); sys.exit(0 if len(s)==10 and n>500 else 1)"

          echo "===== [5/5] the released Sophon checkpoint downloads, pins and loads as an init ====="
""" + FETCH_SOPHON + """          python3 experiments/EVAL/extract_features.py --checkpoint ${SOPHON} --num-classes 188 --arm SOPHON_PUBLIC \\
            --data-test /jc2/jet_data/Res2P_0250.parquet --out ${S}/selfcheck2 --self-check-only
          echo "SMOKE PASS ${S}"
"""

LEGS = PREAMBLE + """
          SUB2=/data/finetune/jc2
          SUB1=/data/finetune/jc1
          ROOT_OUT=/data/results/ft
          mkdir -p ${ROOT_OUT}

          # The subsets come from two CPU jobs applied BEFORE this one, which is
          # applied only once both DONE files exist; so this wait is a guard, not
          # a plan. Bounded at 2 h, and it leaves a marker: with backoffLimit 50
          # a bare exit 1 would re-queue and hold a GPU for 2 h per retry, the
          # marker makes every retry fail at once.
          WAIT_MARK=${ROOT_OUT}/WAIT_TIMEOUT
          [ -f ${WAIT_MARK} ] && { echo "FATAL: an earlier attempt timed out: $(cat ${WAIT_MARK}). Fix the producer, then remove ${WAIT_MARK}"; exit 1; }
          wait_for () { local f=$1; local t=0; until [ -f "$f" ]; do [ "$t" -ge 7200 ] && { echo "$f absent after 2 h" | tee ${WAIT_MARK}; exit 1; }; sleep 60; t=$((t+60)); done; }
          wait_for ${SUB2}/DONE
          wait_for ${SUB1}/DONE
""" + SPACE_GUARD + """
          # Every fine-tune writes up to ~4 GB (weaver keeps state + optimizer per
          # epoch; leg 1 adds 2M x (128 + 162) float32 features + logits): ~250 GB
          # over the wave. CLAUDE.md: no write > 1 GB past 85% without the PI.
          space_ok () { local p=$(df --output=pcent /data | tail -1 | tr -dc 0-9); local g=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); echo "/data ${p}% used, ${g}G free"; [ "$p" -lt 85 ] && [ "$g" -ge 50 ] || { echo "FATAL: /data at ${p}% used, ${g}G free: stop and ask the PI"; exit 1; }; }

          # A fine-tune that fails deterministically (OOM, a failed check) would
          # otherwise be re-run by all 50 retries, each one moving the previous
          # attempt aside: 50 x hours of a held GPU and ~200 GB of .partial dirs.
          # Two attempts, then the marker stops every later pod at the top.
          FAIL_MARK=${ROOT_OUT}/FAILED
          [ -f ${FAIL_MARK} ] && { echo "FATAL: an earlier attempt failed twice: $(cat ${FAIL_MARK}). Fix it, then remove ${FAIL_MARK}"; exit 1; }
          attempt_ok () { local o=$1; local n=$(ls -d ${o}.partial.* 2>/dev/null | wc -l); [ "$n" -ge 2 ] && { echo "${o} failed ${n} times" | tee ${FAIL_MARK}; exit 1; }; return 0; }

""" + FETCH_SOPHON + """

          # init:checkpoint:K -- K is the CHECKPOINT's head width, checked before
          # any fine-tune so a wrong path or layout fails here, not after a run.
          INITS="__INITS__"
          for spec in ${INITS}; do
            name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}; k=${rest#*:}
            [ "${name}" = "scratch" ] && continue
            [ -f "${ckpt}" ] || { echo "FATAL: ${name}: no ${ckpt}"; exit 1; }
            python3 experiments/EVAL/extract_features.py --checkpoint ${ckpt} --num-classes ${k} --arm ${name} \\
              --data-test /jc2/jet_data/Res2P_0250.parquet --out ${ROOT_OUT}/selfcheck --self-check-only
          done

          # Leg-2 preconditions, checked HERE rather than days later after leg 1.
          for S in 1 2 3; do
            [ -f /data/results/e1/arm_s_s${S}/net_best_epoch_state.pt ] || { echo "FATAL: no E1 arm S seed ${S} checkpoint"; exit 1; }
          done
          for C in __JC1_CLASSES__; do
            [ "$(find /data/JetClass/Pythia/test_20M -maxdepth 1 -name "${C}_*.root" | wc -l)" -ge 2 ] || { echo "FATAL: ${C}: fewer than 2 JetClass-I test files"; exit 1; }
          done

          epochs_for () { case $1 in 1000) echo __E0__;; 10000) echo __E1__;; 100000) echo __E2__;; 1000000) echo __E3__;; *) echo "FATAL: no epoch budget for N=$1" >&2; exit 1;; esac; }
          # samples-per-epoch DECOUPLED from the subset size; see SAMPLES_PER_EPOCH
          # in scripts/build_ft_jobs.py. Only N=1e3 differs, and it differs so the
          # optimizer-step count matches the N=1e4 cell.
          samples_for () { case $1 in 1000) echo __S0__;; *) echo $1;; esac; }
          COMMON="--use-amp --batch-size 512 --num-workers 2 --fetch-by-files --fetch-step 1 --optimizer ranger"

          # ---------------------------------------------------------------- leg 1
          # R16_Q1 (and every other init) -> the 162-way vocabulary. Readout:
          # frozen 128-d features + 162 logits on the paper's 2M-jet test subset.
          TEST2M="__TEST2M__"
          for spec in ${INITS}; do
            name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}
            for N in __SIZES__; do
              for S in __FT_SEEDS__; do
                OUT=${ROOT_OUT}/leg1/${name}/N${N}/s${S}
                [ -f ${OUT}/DONE ] && { echo "skip ${OUT} (DONE)"; continue; }
                space_ok
                attempt_ok ${OUT}
                [ -d ${OUT} ] && mv ${OUT} ${OUT}.partial.$(date -u +%s)
                mkdir -p ${OUT}
                if [ -n "${ckpt}" ]; then LOAD="--load-model-weights ${ckpt} --exclude-model-weights mod\\.fc\\..*"; LR=__LR_PRE__; else LOAD=""; LR=__LR_SCRATCH__; fi
                EP=$(epochs_for ${N})
                SPE=$(samples_for ${N})
                python3 experiments/FT/smoke_checks.py manifest --out ${OUT}/ft_manifest.json leg=1 init=${name} checkpoint=${ckpt} n_train=${N} ft_seed=${S} lr=${LR} epochs=${EP} subset=${SUB2}/train_N${N}_s${S}.parquet data_config=configs/finetune/JetClassII_L162_noweight.yaml num_classes=162 batch_size=512 steps_per_epoch=$((N/512))
                python3 experiments/E1/seed_weaver.py --seed ${S} --lean-val-metrics \\
                  --data-train ${SUB2}/train_N${N}_s${S}.parquet --data-val ${SUB2}/val.parquet \\
                  --data-config configs/finetune/JetClassII_L162_noweight.yaml \\
                  --network-config experiments/MTX/ParT_sophon_arch_mtx.py -o num_classes 162 -o fc_params '[(512,0.1)]' \\
                  ${COMMON} --start-lr ${LR} --samples-per-epoch ${SPE} --samples-per-epoch-val 200000 --num-epochs ${EP} \\
                  ${LOAD} --model-prefix ${OUT}/net --log ${OUT}/train.log 2>&1 | tee ${OUT}/stdout.log
                [ -z "${ckpt}" ] || python3 experiments/FT/smoke_checks.py load-log --log ${OUT}/stdout.log
                python3 experiments/EVAL/extract_features.py --checkpoint ${OUT}/net_best_epoch_state.pt --num-classes 162 --arm FT1_${name}_N${N}_s${S} \\
                  --data-config configs/data/JetClassII_base.yaml --data-test ${TEST2M} \\
                  --out ${OUT}/features_v2 --batch-size 512 --num-workers 1 --fetch-step 1 --max-jets 2000000 --save-logits
                python3 experiments/FT/smoke_checks.py features --dir ${OUT}/features_v2 --n 2000000 --k 162
                touch ${OUT}/DONE
              done
            done
          done

          # ---------------------------------------------------------------- leg 2
          # JetClass-I 10-class at the Sophon preprocessing: the pileup-shift leg.
          TEST1=""
          for C in __JC1_CLASSES__; do
            for f in $(ls /data/JetClass/Pythia/test_20M/${C}_*.root | sort | head -2); do TEST1="${TEST1} ${f}"; done
          done
          echo "leg-2 test subset: $(echo ${TEST1} | wc -w) files"
          [ "$(echo ${TEST1} | wc -w)" -eq 20 ] || { echo "FATAL: expected 20 JetClass-I test files"; exit 1; }
          PRED="--data-config configs/finetune/JetClassI_sophon_noweight.yaml --network-config experiments/E1/ParT_sophon_arch_10c.py -o num_classes 10 --predict-gpus 0 --batch-size 512 --num-workers 2 --fetch-by-files --fetch-step 1"

          # The N_max scratch reference (E1 arm S, three seeds) on the SAME subset.
          for S in 1 2 3; do
            OUT=${ROOT_OUT}/leg2/ref_e1arms-s${S}
            [ -f ${OUT}/DONE ] && continue
            CK=/data/results/e1/arm_s_s${S}/net_best_epoch_state.pt
            [ -f "${CK}" ] || { echo "FATAL: no ${CK}"; exit 1; }
            mkdir -p ${OUT}
            weaver --predict --data-test ${TEST1} ${PRED} -o fc_params '[(512,0.1)]' --model-prefix ${CK} --predict-output ${OUT}/pred.root 2>&1 | tee ${OUT}/predict.log | tail -3
            # weaver's save_root catches its own write errors and still exits 0.
            [ -f ${OUT}/pred.root ] || { echo "FATAL: no pred.root in ${OUT}"; exit 1; }
            touch ${OUT}/DONE
          done

          for spec in ${INITS}; do
            name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}
            for N in __SIZES__; do
              for S in __FT_SEEDS__; do
                OUT=${ROOT_OUT}/leg2/${name}/N${N}/s${S}
                [ -f ${OUT}/DONE ] && { echo "skip ${OUT} (DONE)"; continue; }
                space_ok
                attempt_ok ${OUT}
                [ -d ${OUT} ] && mv ${OUT} ${OUT}.partial.$(date -u +%s)
                mkdir -p ${OUT}
                if [ -n "${ckpt}" ]; then LOAD="--load-model-weights ${ckpt} --exclude-model-weights mod\\.fc\\..*"; LR=__LR_PRE__; else LOAD=""; LR=__LR_SCRATCH__; fi
                EP=$(epochs_for ${N})
                SPE=$(samples_for ${N})
                python3 experiments/FT/smoke_checks.py manifest --out ${OUT}/ft_manifest.json leg=2 init=${name} checkpoint=${ckpt} n_train=${N} ft_seed=${S} lr=${LR} epochs=${EP} subset=${SUB1}/train_N${N}_s${S}.parquet data_config=configs/finetune/JetClassI_sophon_noweight.yaml num_classes=10 batch_size=512 steps_per_epoch=$((N/512))
                python3 experiments/E1/seed_weaver.py --seed ${S} --lean-val-metrics \\
                  --data-train ${SUB1}/train_N${N}_s${S}.parquet --data-val ${SUB1}/val.parquet \\
                  --data-config configs/finetune/JetClassI_sophon_noweight.yaml \\
                  --network-config experiments/E1/ParT_sophon_arch_10c.py -o num_classes 10 -o fc_params '[(512,0.1)]' \\
                  ${COMMON} --start-lr ${LR} --samples-per-epoch ${SPE} --samples-per-epoch-val 200000 --num-epochs ${EP} \\
                  ${LOAD} --model-prefix ${OUT}/net --log ${OUT}/train.log 2>&1 | tee ${OUT}/stdout.log
                [ -z "${ckpt}" ] || python3 experiments/FT/smoke_checks.py load-log --log ${OUT}/stdout.log
                weaver --predict --data-test ${TEST1} ${PRED} -o fc_params '[(512,0.1)]' --model-prefix ${OUT}/net --predict-output ${OUT}/pred.root 2>&1 | tee ${OUT}/predict.log | tail -3
                [ -f ${OUT}/pred.root ] || { echo "FATAL: no pred.root in ${OUT}"; exit 1; }
                touch ${OUT}/DONE
              done
            done
          done
          echo "FT LEGS COMPLETE"
"""


# Nodes measured to accept a pod and then fail it. Kept here rather than in each
# spec so one list serves every GPU job this generator emits.
#   ry-gpu-03, k8s-chase-ci-07, nrp-fiona-001, hcc-chase-shor-*: device plugin
#     rejects at admission (scripts/exclude_node.py).
#   nautilus-ext-gpu01: CSI volume attachment is forbidden for that node
#     ("no relationship found between node ... and this object"), so every pod
#     fails to mount /data, is evicted, and reschedules straight back onto it.
#     Measured 2026-09-16: it took three wave-2 pods in ~90 min and put two
#     .partial dirs on one cell, one short of halting the whole wave.
BAD_NODES = ("ry-gpu-03.sdsc.optiputer.net", "nautilus-ext-gpu01.fullerton.edu",
             "hcc-chase-shor-c4705.unl.edu", "hcc-chase-shor-c4709.unl.edu",
             "k8s-chase-ci-07.calit2.optiputer.net", "nrp-fiona-001.sdmz.amnh.org")
# ry-gpu-01: the device plugin reports "GPU is lost" (its NVLink query fails),
# measured 2026-09-22. It took eight benchmark-v2 pods in ~20 min -- two died
# mid-training with "CUDA error: unknown error", six were refused at admission --
# while every pod on every other node ran. Kept OUT of BAD_NODES on purpose:
# that list is baked into waves 2 and 3, which are running, and re-emitting their
# specs would make the committed files describe jobs that are not the ones in the
# cluster. Applied to the benchmark wave, which is being re-created anyway. Fold
# it into BAD_NODES the next time waves 2 and 3 are emitted.
LOST_GPU_NODES = ("ry-gpu-01.sdsc.optiputer.net",)


# ============================================ retries that survive a flaky cluster
# THREE BASELINE JOBS FAILED IN ONE DAY WITH NOTHING WRONG IN THEM (2026-09-29).
# Nodes rebooted, and on re-admission the kubelet refused our pods because the GPU
# was not back yet ("UnexpectedAdmissionError: requested number of devices
# unavailable"), or tainted the node and evicted them. Each such pod counts as a
# Job failure, so backoffLimit 1 died on the second bad node; and each killed
# attempt left a .partial directory, so attempt_ok -- which counted every
# partial -- would halt a shard after two evictions of one cell although the
# cell never failed. The fix separates the three ways a pod ends:
#   * EVICTED (taint manager, preemption, a lost node): the pod carries the
#     DisruptionTarget condition and the policy below IGNORES it -- not counted;
#   * REFUSED at admission, OOM-killed, a crash: counted, up to ROBUST_BACKOFF;
#   * HALTED by the script (a cell that failed twice, or a FAILED marker from an
#     earlier pod): exit EXIT_HALT, which the policy turns into FailJob at once,
#     so a deterministic failure never burns the retries.
# At cell level a FAILED attempt now leaves ATTEMPT_FAILED in its directory (an
# EXIT trap; an evicted pod is SIGKILLed and runs no trap), and attempt_ok counts
# only those -- two failed attempts stop the job, as before, and six attempts of
# any kind stop it too, so a cell cannot be retried forever.
# Kubernetes 1.33 on Nautilus (podFailurePolicy is GA from 1.31).
#
# THE CAP OF SIX HALTED A CELL THAT NEVER FAILED (2026-09-30; fixed 2026-10-01).
# bench_v2/leg_qg/mpm-s1-v2/N1600000/s2 (20 epochs of ~9 min) was interrupted in
# mid-epoch six times -- five of them on ry-gpu-10, whose GPU was failing -- after
# 9, 5, 13, 4, 3 and 8 epochs. No attempt failed, but each one started again at
# epoch 0, so 42 epochs bought nothing and "six in all" stopped the job: the cap
# counted the evictions the policy was written not to count. Read off the cell's
# six attempt directories by job-ft-inspect-retries-raunav (RUNS.csv). The cause
# is that a cell could not resume. Specs emitted from now on (resumable() below):
#   * an interrupted cell RESUMES from its last completed epoch with weaver
#     --load-epoch on its own checkpoints (experiments/FT/cell_resume.py
#     prepare), so an interruption costs at most the epoch in progress;
#   * the best-validation epoch is recomputed over the whole run from the exact
#     metric experiments/FT/ft_weaver.py logs (weaver restarts its tracking on
#     every --load-epoch), and net_best_epoch_state.pt made that epoch's copy;
#   * a FAILED attempt is moved aside and the cell starts again; the job halts on
#     two failed attempts of one cell, or on STALL_LIMIT consecutive attempts of
#     one cell that complete no epoch. There is no cap on attempts otherwise.
# The other halted job, ft-legs-baseline-mpm-s1-v2, stopped correctly on two real
# failures of leg2/mpm-s1-v2/N1000000/s1, both on ry-gpu-10 ("CUDA error: unknown
# error" in weaver --predict, then "Cannot access accelerator device"); that node
# now refuses pods ("no healthy devices"). GPU_LOST_LATER excludes it from every
# resumable spec.
EXIT_HALT = 42
ROBUST_BACKOFF = 20
STALL_LIMIT = 3
# A step that fails while the GPU no longer answers (experiments/FT/gpu_probe.py), or
# whose log holds a CUDA device fault, is the NODE's fault: the cell is not marked
# failed but resumed, the node is recorded, and the pod exits EXIT_NODE_FAULT, which
# the policy counts against the retries. NODE_FAULT_LIMIT of them on one cell halt.
EXIT_NODE_FAULT = 43
NODE_FAULT_LIMIT = 4
CUDA_FAULT = ("CUDA error: unknown error|Cannot access accelerator device|GPU is lost|"
              "CUDA-capable device\\(s\\) is/are busy or unavailable|uncorrectable ECC error")
# ry-gpu-02: the only two of 1,051 fine-tuning attempts whose training loss went to
# NaN ran there (w2b/leg1/scratch-v2/N1000/s2, bench_v2/leg_qg/r42q1-s2/N10000/s1),
# and both cells converged on their retries elsewhere, in a training that is bit-
# reproducible at a fixed seed (bench v3 reproduced bench v2's 40 cells exactly).
# job-ft-inspect-retries-4-raunav, 2026-10-01.
GPU_LOST_LATER = ("ry-gpu-10.sdsc.optiputer.net", "ry-gpu-02.sdsc.optiputer.net")
POD_FAILURE_POLICY = (
    "  podFailurePolicy:\n"
    "    rules:\n"
    "    - action: FailJob\n"
    f"      onExitCodes: {{ containerName: main, operator: In, values: [{EXIT_HALT}] }}\n"
    "    - action: Ignore\n"
    "      onPodConditions:\n"
    "      - type: DisruptionTarget\n")
_FAILJOB = POD_FAILURE_POLICY.index("    - action: Ignore\n")
POD_FAILURE_POLICY_RESUME = (
    POD_FAILURE_POLICY[:_FAILJOB]
    + "    - action: Count\n"
    f"      onExitCodes: {{ containerName: main, operator: In, values: [{EXIT_NODE_FAULT}] }}\n"
    + POD_FAILURE_POLICY[_FAILJOB:])
# Specs that keep the one-retry logic because their job ran to completion, or is
# running, under it: the committed file is that job's record and must describe
# the job the cluster ran.
ONE_RETRY_RECORDS = {"ft-legs-bench-baseline-scratch-v2-raunav"}   # Complete 2026-09-29
# Launched specs outside the baselines that took the fix when their job was
# re-created: bench v3 shard e (Pending, one cell one eviction from a halt), and
# shard c, re-created when its running cell (leg_qg/l162-s5, 15 of 20 epochs on
# 2026-09-29) finished, so that its last cell runs under the fix. Shards a, b
# and d are Complete; their files stay their record.
ROBUST_LATE = {"ft-legs-bench-v3-last-c-raunav", "ft-legs-bench-v3-last-e-raunav"}
# Specs whose jobs ran under the 2026-09-29 logic (restart at epoch 0; halt on two
# failed attempts or six in all): their committed files are those jobs' records.
RETRY_0929_RECORDS = {"ft-legs-baseline-scratch-v2-raunav", "ft-legs-baseline-mpm-s1-v2-raunav",
                      "ft-legs-bench-baseline-mpm-s1-v2-raunav"} | ROBUST_LATE


def robust(name: str) -> bool:
    """Whether the spec called `name` carries the retry logic above."""
    if name in ONE_RETRY_RECORDS:
        return False
    return (name.startswith(("ft-legs-baseline-", "ft-legs-bench-baseline-", "ft-v2-",
                             "ft-subsets-jc2-v2-")) or name in ROBUST_LATE)


def resumable(name: str) -> bool:
    """Whether the spec called `name` takes the 2026-10-01 logic: cells resume.
    The subset staging job has no cells; it keeps the plain policy."""
    return robust(name) and name not in RETRY_0929_RECORDS and not name.startswith("ft-subsets-")


_ATTEMPT_OK_OLD = (
    "          [ -f ${FAIL_MARK} ] && { echo \"FATAL: an earlier attempt failed twice: "
    "$(cat ${FAIL_MARK}). Fix it, then remove ${FAIL_MARK}\"; exit 1; }\n"
    "          attempt_ok () { local o=$1; local n=$(ls -d ${o}.partial.* 2>/dev/null | wc -l); "
    "[ \"$n\" -ge 2 ] && { echo \"${o} failed ${n} times\" | tee ${FAIL_MARK}; exit 1; }; return 0; }\n")
_ATTEMPT_OK_NEW = (
    f"          HALT={EXIT_HALT}   # the pod failure policy fails the Job at once on this code\n"
    "          [ -f ${FAIL_MARK} ] && { echo \"FATAL: an earlier attempt failed twice: "
    "$(cat ${FAIL_MARK}). Fix it, then remove ${FAIL_MARK}\"; exit ${HALT}; }\n"
    "          # A FAILED attempt leaves ATTEMPT_FAILED in its cell (the EXIT trap below);\n"
    "          # an evicted pod is SIGKILLed, runs no trap and leaves none, so eviction is\n"
    "          # not counted. Attempts from before the trap existed count as failed when\n"
    "          # their stdout.log holds a Python traceback. Two failed attempts, or six in\n"
    "          # all, stop the job.\n"
    "          attempt_ok () {\n"
    "            local o=$1 f=0 a=0 p\n"
    "            for p in ${o}.partial.* ${o}; do\n"
    "              [ -d \"${p}\" ] || continue\n"
    "              a=$((a+1))\n"
    "              if [ -f \"${p}/ATTEMPT_FAILED\" ] || grep -q \"^Traceback\" \"${p}/stdout.log\" 2>/dev/null; then f=$((f+1)); fi\n"
    "            done\n"
    "            if [ \"${f}\" -ge 2 ] || [ \"${a}\" -ge 6 ]; then\n"
    "              echo \"${o}: ${f} failed attempts, ${a} in all\" | tee ${FAIL_MARK}; exit ${HALT}\n"
    "            fi\n"
    "            return 0\n"
    "          }\n"
    "          CELL=\"\"\n"
    "          trap 'rc=$?; if [ ${rc} -ne 0 ] && [ ${rc} -ne ${HALT} ] && [ -n \"${CELL}\" ] && [ -d \"${CELL}\" ] "
    "&& [ ! -f \"${CELL}/DONE\" ]; then echo \"rc=${rc} pod=${POD_NAME} node=${NODE_NAME} "
    "$(date -u +%FT%TZ)\" > \"${CELL}/ATTEMPT_FAILED\"; fi' EXIT\n")
_TRAP = _ATTEMPT_OK_NEW[_ATTEMPT_OK_NEW.index("          CELL=\"\"\n"):]
_ATTEMPT_OK_RESUME = (
    f"          HALT={EXIT_HALT}   # the pod failure policy fails the Job at once on this code\n"
    f"          NODE_FAULT={EXIT_NODE_FAULT}   # ...and counts this one against the retries\n"
    "          [ -f ${FAIL_MARK} ] && { echo \"FATAL: an earlier attempt halted the job: "
    "$(cat ${FAIL_MARK}). Fix the cause, then remove ${FAIL_MARK}; what it counted was renamed "
    "and is not counted again\"; exit ${HALT}; }\n"
    "          # Each cell is prepared by experiments/FT/cell_resume.py prepare: an\n"
    "          # interrupted attempt (an evicted or lost pod is SIGKILLed and runs no trap)\n"
    "          # is RESUMED from its last completed epoch; a FAILED one (ATTEMPT_FAILED,\n"
    "          # from the trap below) is moved aside and the cell starts again, unless its\n"
    "          # training had finished (TRAINED), when only the read-out is redone. The job\n"
    f"          # halts on two failed attempts of a cell, {NODE_FAULT_LIMIT} node faults of a cell, or {STALL_LIMIT}\n"
    "          # consecutive attempts of a cell that complete no epoch.\n"
    "          CELL=\"\"\n"
    "          NODE_FAULTS=${ROOT_OUT}/NODE_FAULTS.${SHARD}\n"
    "          on_exit () {\n"
    "            local rc=$?\n"
    "            [ ${rc} -ne 0 ] && [ ${rc} -ne ${HALT} ] && [ ${rc} -ne ${NODE_FAULT} ] && [ -n \"${CELL}\" ] "
    "&& [ -d \"${CELL}\" ] && [ ! -f \"${CELL}/DONE\" ] || return 0\n"
    "            local why=\"rc=${rc} pod=${POD_NAME} node=${NODE_NAME} $(date -u +%FT%TZ)\"\n"
    "            # the node's fault, not the cell's: the GPU no longer answers, or the log\n"
    "            # holds a CUDA device fault\n"
    "            if ! python3 experiments/FT/gpu_probe.py || grep -qsE \""
    + CUDA_FAULT + "\" \"${CELL}/stdout.log\" \"${CELL}/predict.log\"; then\n"
    "              echo \"${why}\" > \"$(mktemp \"${CELL}/NODE_FAULT.XXXXXX\")\"\n"
    "              echo \"${why} ${CELL}\" >> ${NODE_FAULTS}\n"
    "              exit ${NODE_FAULT}\n"
    "            fi\n"
    "            echo \"${why}\" > \"${CELL}/ATTEMPT_FAILED\"\n"
    "          }\n"
    "          trap on_exit EXIT\n"
    "          # A node whose GPU does not answer is refused before any cell is touched.\n"
    "          python3 experiments/FT/gpu_probe.py || {\n"
    "            echo \"preflight pod=${POD_NAME} node=${NODE_NAME} $(date -u +%FT%TZ)\" >> ${NODE_FAULTS}; exit ${NODE_FAULT}; }\n")


def _prepare(p: str) -> str:
    """Put the cell where this attempt starts: resumed, started again, or halted."""
    return (f"{p}E=$(python3 experiments/FT/cell_resume.py prepare --dir ${{OUT}} --max-failed 2 "
            f"--max-node-faults {NODE_FAULT_LIMIT} --max-stalled {STALL_LIMIT}) || {{\n"
            f"{p}  echo \"${{OUT}}: ${{E}}\" | tee ${{FAIL_MARK}}; exit ${{HALT}}; }}\n"
            f"{p}mkdir -p ${{OUT}}\n"
            f"{p}CELL=${{OUT}}\n"
            f"{p}RESUME=(); [ \"${{E}}\" -lt 0 ] || RESUME=(--load-epoch ${{E}})\n"
            f"{p}echo \"$(date -u +%FT%TZ) pod=${{POD_NAME}} node=${{NODE_NAME}} from_epoch=${{E}}\" >> ${{OUT}}/ATTEMPTS\n")


def _lock_atomic(p: str) -> str:
    return (f"{p}# ONE CELL, ONE POD. cell_resume.py lock claims the cell atomically (a\n"
            f"{p}# directory holding the owner, renamed onto the lock). A lock of this shard,\n"
            f"{p}# left by an evicted pod, is re-entered and its cell resumed below; a lock\n"
            f"{p}# held by any other job is left alone and counted, and the job halts at the end.\n"
            f"{p}HELD=$(python3 experiments/FT/cell_resume.py lock --path ${{OUT}}.lock --owner ${{SHARD}})\n"
            f"{p}case \"${{HELD}}\" in\n"
            f"{p}  acquired) ;;\n"
            f"{p}  reentered) echo \"re-entering ${{OUT}}.lock, left by an earlier pod of ${{SHARD}}\";;\n"
            f"{p}  *) echo \"LOCKED: ${{OUT}} is held by ${{HELD}}, this is ${{SHARD}}; leaving it\"\n"
            f"{p}     NLOCKED=$((NLOCKED+1)); continue;;\n"
            f"{p}esac\n")


def _best(p: str, epochs: str) -> str:
    return (f"{p}# weaver restarts its best-validation tracking on --load-epoch: the best epoch\n"
            f"{p}# of the whole run, from the exact metric ft_weaver.py logs, as weaver picks it.\n"
            f"{p}python3 experiments/FT/cell_resume.py best --dir ${{OUT}} --epochs {epochs}\n")


_TRAINED = "touch ${OUT}/TRAINED   # training passed its checks: a retry redoes only what follows\n"


def _nan_guard(p: str) -> str:
    return (f"{p}# A run whose loss went to NaN is not a result even if it finishes: weaver\n"
            f"{p}# still keeps a best epoch. Fail the attempt; attempt_ok allows one retry.\n"
            f"{p}if grep -q \"AvgLoss: nan\" ${{OUT}}/train.log 2>/dev/null; then\n"
            f"{p}  echo \"FATAL: ${{OUT}} diverged (NaN training loss)\"; exit 1; fi\n")


def robust_script(script: str, what: str) -> str:
    """The retry logic above, by asserted substitution, for a legs (two cell
    loops, indent 16) or benchmark (one loop, indent 18) script."""
    ind, loops = (16, 2) if "ROOT_OUT=/data/results/ft/w2b\n" in script else (18, 1)
    p = " " * ind
    if resumable(what):
        nan = _nan_guard(p)
        return _derive(script, [
            (_ATTEMPT_OK_OLD, _ATTEMPT_OK_RESUME, 1),
            (_lock(ind), _lock_atomic(p), loops),
            (f"{p}attempt_ok ${{OUT}}\n", "", loops),
            (f"{p}[ -d ${{OUT}} ] && mv ${{OUT}} ${{OUT}}.partial.$(date -u +%s)\n{p}mkdir -p ${{OUT}}\n",
             _prepare(p), loops),
            # a resumed cell keeps the manifest of the attempt that started it
            (f"{p}python3 experiments/FT/smoke_checks.py manifest",
             f"{p}[ \"${{E}}\" -ge 0 ] || python3 experiments/FT/smoke_checks.py manifest", loops),
            ("python3 experiments/E1/seed_weaver.py --seed ${S} ",
             "python3 experiments/FT/ft_weaver.py --seed ${S} ${RESUME[@]+\"${RESUME[@]}\"} ", loops),
            (f"{p}[ -z \"${{ckpt}}\" ] || python3 experiments/FT/smoke_checks.py load-log",
             nan.replace("attempt_ok allows one retry", "the cell starts again once")
             + _best(p, "${EP}" if loops == 2 else "__BENCH_EPOCHS__")
             + f"{p}[ -z \"${{ckpt}}\" ] || python3 experiments/FT/smoke_checks.py load-log", loops),
            *[(f"{p}{first}", f"{p}{_TRAINED}{p}{first}", 1) for first in (
                ("python3 experiments/EVAL/extract_features.py --checkpoint ${OUT}/net_best_epoch_state.pt "
                 "--num-classes 162", "weaver --predict --data-test ${TEST1} ${PRED}") if loops == 2 else
                ("python3 experiments/EVAL/extract_features.py --checkpoint ${OUT}/net_best_epoch_state.pt "
                 "--num-classes 2",))],
            (f"{p}touch ${{OUT}}/DONE\n{p}rm -rf ${{OUT}}.lock\n",
             f"{p}touch ${{OUT}}/DONE\n{p}rm -rf ${{OUT}}.lock\n{p}CELL=\"\"\n", loops),
            ("cells left to another job)\"\n",
             "cells left to another job)\"\n"
             "          [ \"${NLOCKED}\" -eq 0 ] || { echo \"FATAL: ${NLOCKED} cells are held by another "
             "job's lock\"; exit ${HALT}; }\n", 1),
        ], f"resumable retry logic {what}")
    return _derive(script, [
        (_ATTEMPT_OK_OLD, _ATTEMPT_OK_NEW, 1),
        (f"{p}[ -d ${{OUT}} ] && mv ${{OUT}} ${{OUT}}.partial.$(date -u +%s)\n{p}mkdir -p ${{OUT}}\n",
         f"{p}[ -d ${{OUT}} ] && mv ${{OUT}} ${{OUT}}.partial.$(date -u +%s)\n{p}mkdir -p ${{OUT}}\n"
         f"{p}CELL=${{OUT}}\n", loops),
        (f"{p}[ -z \"${{ckpt}}\" ] || python3 experiments/FT/smoke_checks.py load-log",
         _nan_guard(p) + f"{p}[ -z \"${{ckpt}}\" ] || python3 experiments/FT/smoke_checks.py load-log", loops),
        (f"{p}touch ${{OUT}}/DONE\n{p}rm -rf ${{OUT}}.lock\n",
         f"{p}touch ${{OUT}}/DONE\n{p}rm -rf ${{OUT}}.lock\n{p}CELL=\"\"\n", loops),
    ], f"retry logic {what}")


RETRY_NOTE = ("  # RETRIES (2026-09-29): pod failure policy -- evictions are not counted, exit\n"
              f"  # {EXIT_HALT} (a cell that failed twice) fails the Job at once; see \"retries that\n"
              "  # survive a flaky cluster\" in scripts/build_ft_jobs.py.\n")
RETRY_NOTE_RESUME = (
    f"  # RETRIES (2026-10-01): pod failure policy -- evictions are not counted, exit {EXIT_HALT}\n"
    "  # fails the Job at once. An interrupted cell resumes from its last completed epoch;\n"
    f"  # the job halts on two failed attempts of a cell or {STALL_LIMIT} attempts without progress.\n"
    "  # See \"retries that survive a flaky cluster\" in scripts/build_ft_jobs.py.\n")
RETRY_NOTE_POLICY = (
    f"  # RETRIES (2026-10-01): pod failure policy -- evictions are not counted, exit {EXIT_HALT}\n"
    "  # fails the Job at once; see \"retries that survive a flaky cluster\" in\n"
    "  # scripts/build_ft_jobs.py.\n")


def _retry_note(name: str) -> str:
    return RETRY_NOTE_RESUME if resumable(name) else RETRY_NOTE


def _retry_kw(name: str, kw: dict) -> dict:
    """job() keyword arguments for `name`: the policy and at least ROBUST_BACKOFF
    retries when it carries the retry logic, `kw` untouched otherwise. A
    resumable GPU spec also stays off GPU_LOST_LATER."""
    if not robust(name):
        return kw
    out = {**kw, "backoff": max(kw["backoff"], ROBUST_BACKOFF),
           "failure_policy": POD_FAILURE_POLICY_RESUME if resumable(name) else POD_FAILURE_POLICY}
    if resumable(name) and kw.get("gpu"):
        out["exclude_hosts"] = tuple(dict.fromkeys(tuple(kw.get("exclude_hosts", ())) + GPU_LOST_LATER))
    return out


def job(name: str, script: str, *, gpu: bool, cpu: str, memory: str, shm: str,
        backoff: int, pin: str, header: str, exclude_hosts: tuple = (),
        failure_policy: str = "", gpus: tuple = ("NVIDIA-GeForce-RTX-3090",)) -> str:
    gpu_req = ', nvidia.com/gpu: "1"' if gpu else ""
    gpu_env = (f'        - name: GPU_PRODUCT\n          value: "{",".join(gpus)}"\n'
               if gpu else "")
    gpu_sched = ""
    if gpu:
        gpu_sched = (
            "      tolerations:\n"
            '      - { key: "nvidia.com/gpu", operator: "Exists", effect: "PreferNoSchedule" }\n')
    product = ("              - key: nvidia.com/gpu.product\n"
               "                operator: In\n"
               '                values: [' + ", ".join(f'"{g}"' for g in gpus) + ']\n' if gpu else "")
    # NODES THAT ADVERTISE FREE GPUs AND THEN REJECT THE POD. Kubernetes tells
    # the scheduler nothing about a broken node until an admin taints it, so the
    # spec has to say so -- the reason scripts/exclude_node.py exists (38 pods
    # lost to ry-gpu-03 in one wave). Opt-in and empty by default, so adding it
    # here changes no other spec's bytes.
    if gpu and exclude_hosts:
        product += ("              - key: kubernetes.io/hostname\n"
                    "                operator: NotIn\n"
                    "                values: [" +
                    ", ".join(f'"{h}"' for h in exclude_hosts) + "]\n")
    body = "\n".join("          " + ln if ln and not ln.startswith("          ") else ln
                     for ln in script.splitlines())
    return f"""apiVersion: batch/v1
kind: Job
metadata:
{header}  name: {name}
  namespace: cms-ml
spec:
  backoffLimit: {backoff}
{failure_policy}  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: {IMAGE}
        command: ["/bin/bash", "-c"]
        env:
{gpu_env}        - name: NODE_NAME
          valueFrom: {{ fieldRef: {{ fieldPath: spec.nodeName }} }}
        - name: POD_NAME
          valueFrom: {{ fieldRef: {{ fieldPath: metadata.name }} }}
        - name: REPO_REF
          value: "{pin}"
        args:
        - |
{body}
        resources:
          requests: {{ memory: "{memory}", cpu: "{cpu}"{gpu_req}, ephemeral-storage: "20Gi" }}
          limits:   {{ memory: "{memory}", cpu: "{cpu}"{gpu_req}, ephemeral-storage: "20Gi" }}
        volumeMounts:
        - {{ name: jc2,  mountPath: /jc2, readOnly: true }}
        - {{ name: data, mountPath: /data }}
        - {{ name: dshm, mountPath: /dev/shm }}
{gpu_sched}      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]
{product}      volumes:
      - name: jc2
        persistentVolumeClaim:
          claimName: tn-pvc-base-jetclass2
          readOnly: true
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
      - name: dshm
        emptyDir: {{ medium: Memory, sizeLimit: "{shm}" }}
"""


# WAVE 2 REBUILDS THE SUBSETS UNDER NEW JOB NAMES, NOT BY REGENERATING WAVE 1'S.
#
# Item 33 leaves this open and names the precedent: WINDOW_PIN in
# scripts/build_extract_jobs.py, where a second pass over the same data was
# emitted as its own spec rather than by repinning the first. The reason is that
# job-ft-subsets-jc2-raunav ALREADY RAN, at mtx-s1.10, and its spec is part of
# the provenance record for the wave-1 subsets now on disk (docs/RECORD.md).
# Moving its pin detaches a completed run from the code that produced it, and
# `kubectl apply` on an existing completed Job does not re-run it anyway.
#
# THE BODY IS IDENTICAL TO WAVE 1'S AND THAT IS THE WHOLE DESIGN. SIZES now reads
# [1_000, 10_000, 100_000, 1_000_000], and make_subsets.py grows the grid
# DOWNWARD: it writes train_N1000_s*.parquet and leaves every existing subset
# byte-identical, because no builder consumes RNG as a function of `sizes`.
# So wave 2 needs a new NAME and a new PIN, not new logic -- and the subsets are
# DATA, shared by both waves, so they are grown in place at /data/finetune/jc2
# rather than copied to a w2 tree. Only the legs' RESULTS need their own root.
W2_SUBSETS = {
    "job-ft-subsets-jc2-w2-raunav.yaml": (
        "ft-subsets-jc2-w2-raunav", "SUBSETS_JC2", "48Gi",
        "JetClass-II (leg 1)"),
    "job-ft-subsets-jc1-w2-raunav.yaml": (
        "ft-subsets-jc1-w2-raunav", "SUBSETS_JC1", "32Gi",
        "JetClass-I (leg 2)"),
}


def legs_w2() -> str:
    """Wave 2 of the legs: LEGS at ParT's published recipe, in its own tree.

    DERIVED FROM LEGS BY ASSERTED SUBSTITUTION, not copied. A 200-line duplicate
    would drift -- wave 1 gains a guard, wave 2 does not, and nothing says so.
    Every replacement below states how many times it must match and raises if it
    does not, so a change to LEGS breaks this loudly instead of silently
    producing a wave-2 spec that is missing the recipe it exists to apply.

    WHAT CHANGES, AND WHY EACH ONE (item 32(b), item 33):

      output root   /data/results/ft -> /data/results/ft/w2b. Wave 1's 108
                    cells are complete and keyed by the SAME init names and
                    sizes, so sharing a root means every wave-2 cell hits
                    `[ -f DONE ]` and skips. The two waves are reported side by
                    side.

                    w2b, NOT w2, AND THE `b` IS LOad-BEARING (item 36). The
                    first wave-2 launch completed 4 cells under the old
                    protocol -- 200k validation, full 2e6 feature rows -- before
                    it was stopped for running the volume out of space. Those
                    four carry DONE markers, so relaunching into w2/ would SKIP
                    them and ship a table whose first 4 cells were selected on a
                    different validation set and cached a different row set from
                    the other 140. That is an I1 break, and it would not even
                    reach the table: leg1_metrics.py compares label188_sha256
                    across cells and a mismatch is fatal, so the analysis would
                    refuse the merge after the wave had been paid for. A new
                    root re-runs all 144 under one protocol and OVERWRITES
                    NOTHING -- the superseded cells stay under w2/ as the record
                    of what was stopped and why.
      weight decay  0.01 on every arm INCLUDING scratch. Item 33 option B was
                    declined precisely because a wave-2 table without scratch
                    has no internal reference row; scratch must therefore get
                    the same optimiser change as everything else.
      head rate     50x the trunk via weaver's lr_mult, pretrained arms ONLY.
                    1e-4 x 50 = 5e-3 is exactly ParT's published 1e-4 trunk /
                    5e-3 head. Scratch keeps its single 5e-4 and NO multiplier:
                    there is no pretrained trunk to hold back and 5e-4 is the
                    scratch rate, not 5e-3.

    WHAT DELIBERATELY DOES NOT CHANGE: the LR scheduler. LEGS_BENCH passes
    `--lr-scheduler none` because the published BENCHMARK recipe specifies a
    constant rate, but item 32(b) adopts only `lr_mult 50` and
    `weight_decay 0.01`, and the point of doing so is to put the legs on the
    SAME protocol as our own LR sweep -- which ran weaver's default flat+decay.
    Adding the constant schedule here would re-open the protocol gap in a new
    place while appearing to close it.
    """
    subs = [
        # (old, new, expected occurrences)
        ("          ROOT_OUT=/data/results/ft\n",
         "          ROOT_OUT=/data/results/ft/w2b\n", 1),
        ('          COMMON="--use-amp --batch-size 512 --num-workers 2 '
         '--fetch-by-files --fetch-step 1 --optimizer ranger"',
         '          COMMON="--use-amp --batch-size 512 --num-workers 2 '
         '--fetch-by-files --fetch-step 1 --optimizer ranger '
         '--optimizer-option weight_decay 0.01"\n'
         '          # An ARRAY, not a string: the value carries parentheses and\n'
         '          # single quotes, and as a plain string it is re-split on\n'
         '          # expansion so the parens reach the shell as syntax.\n'
         '          HEAD_MULT=(--optimizer-option lr_mult '
         '"(r\'mod\\.fc\\..*\', __HEAD_MULT__)")', 1),
        ('if [ -n "${ckpt}" ]; then LOAD="--load-model-weights ${ckpt} '
         '--exclude-model-weights mod\\.fc\\..*"; LR=__LR_PRE__; '
         'else LOAD=""; LR=__LR_SCRATCH__; fi',
         'if [ -n "${ckpt}" ]; then LOAD="--load-model-weights ${ckpt} '
         '--exclude-model-weights mod\\.fc\\..*"; LR=__LR_PRE__; '
         'MULT=("${HEAD_MULT[@]}"); '
         'else LOAD=""; LR=__LR_SCRATCH__; MULT=(); fi', 2),
        ("${COMMON} --start-lr ${LR} --samples-per-epoch ${SPE}",
         '${COMMON} ${MULT[@]+"${MULT[@]}"} --start-lr ${LR} '
         "--samples-per-epoch ${SPE}", 2),
        # THE MULTIPLIER MUST APPEAR IN WEAVER'S OWN LOG. If lr_mult silently
        # fails to match, every pretrained cell trains its fresh head at the
        # trunk rate -- which is wave 1's protocol, the exact thing wave 2
        # exists to replace -- and the output is indistinguishable from a
        # correct run. LEGS_BENCH already checks this; wave 2 must too.
        ('[ -z "${ckpt}" ] || python3 experiments/FT/smoke_checks.py load-log '
         '--log ${OUT}/stdout.log',
         '[ -z "${ckpt}" ] || python3 experiments/FT/smoke_checks.py load-log '
         '--log ${OUT}/stdout.log\n'
         '                if [ -n "${ckpt}" ]; then\n'
         '                  grep -q "Parameters with lr multiplied by '
         '__HEAD_MULT__" ${OUT}/stdout.log || {\n'
         '                    echo "FATAL: weaver did not apply the head lr '
         'multiplier; this cell"\n'
         '                    echo "       ran wave 1\'s protocol, not ParT\'s '
         'published recipe."; exit 1; }\n'
         '                fi', 2),
        ("lr=${LR} epochs=${EP} subset=",
         "lr=${LR} head_lr_mult=__HEAD_MULT__ weight_decay=0.01 wave=2 "
         "epochs=${EP} subset=", 2),
        # EVERY SUBSET THE GRID ASKS FOR MUST EXIST BEFORE ANY GPU IS SPENT.
        # The legs wait on ${SUB}/DONE, and DONE ALREADY EXISTS from wave 1 --
        # so the wait passes instantly and the first N=1e3 cell dies on a
        # missing parquet after the wave has been running for hours. That is
        # item 33's own recorded defect ("Wave 2 would have run for days and
        # then died on a missing train_N1000_s1.parquet"), and a comment saying
        # "run the rebuild first" does not prevent it. This does.
        ("          epochs_for () { case $1 in 1000) echo __E0__;;",
         "          # Checked HERE, not hours later, for the reason item 33 records.\n"
         "          for S in __FT_SEEDS__; do\n"
         "            for N in __SIZES__; do\n"
         "              for SUB in ${SUB2} ${SUB1}; do\n"
         "                f=${SUB}/train_N${N}_s${S}.parquet\n"
         "                [ -f ${f} ] || { echo \"FATAL: no ${f}.\"; \\\n"
         "                  echo \"Run job-ft-subsets-jc2-w2-raunav and \"\\\n"
         "                       \"job-ft-subsets-jc1-w2-raunav first: the DONE marker\"\\\n"
         "                       \"predates this grid, so waiting on it proves nothing.\"; \\\n"
         "                  exit 1; }\n"
         "              done\n"
         "            done\n"
         "          done\n\n"
         "          epochs_for () { case $1 in 1000) echo __E0__;;", 1),
        # ---- item 36: the wave could not fit on the volume ----------------
        # Measured, not projected: 3.5 GB/cell x 144 = 306 GB against 174 GB
        # free. The three changes below take it to ~41 GB. Each is a wave-2
        # substitution rather than an edit to LEGS because wave 1's 108 cells
        # are complete and must keep the spec they actually ran under.
        #
        # VALIDATION WAS 20x TO 200x THE TRAINING SET. --samples-per-epoch is
        # 1000 or 10000 here; validating on 200000 spent ~80 s of every ~84 s
        # epoch, which is both why the wave was projected at 9.4 days and why
        # NRP measured 38.3% GPU utilisation (policy floor is 40%). Best-epoch
        # selection is on aggregate accuracy, where 20000 jets give s.e.
        # sqrt(.28*.72/2e4) = 0.0032 against an observed epoch-to-epoch step of
        # ~0.010 -- 3x margin. 200000 resolved the same step to 0.001.
        ("--samples-per-epoch-val 200000", "--samples-per-epoch-val 20000", 2),
        # STRIDE, NOT A SMALLER --max-jets. leg1_metrics.py is the only reader
        # of these caches and its --auc-stride DEFAULTS TO 4 (line 142), so the
        # AUC is already computed on 2e6/4 rows; caching the other 3/4 writes
        # 119 GB nothing opens. It must be a stride and not a head slice for the
        # reason that file's own docstring gives (lines 32-36): the test list
        # interleaves Res2P / Res34P / QCD by file, so `[:n]` is biased toward
        # whichever files come first. Striding here caches exactly the rows the
        # default analysis already selects -- no metric changes, and the
        # full-sample accuracy only moves from s.e. 0.0003 to 0.0006.
        ("--max-jets 2000000 --save-logits",
         "--max-jets 2000000 --stride 4 --save-logits", 1),
        ("--dir ${OUT}/features_v2 --n 2000000 --k 162",
         "--dir ${OUT}/features_v2 --n 500000 --k 162", 1),
        # PER-EPOCH CHECKPOINTS: 132 GB across the wave, read by nothing.
        # weaver has NO option to stop writing them -- train.py:836-837 saves
        # state AND optimizer every epoch, and :851 produces
        # net_best_epoch_state.pt by shutil.copy2 of the per-epoch file -- so
        # the only place to drop them is after that copy exists. Both call
        # sites already finished with the cell here: leg 1 has extracted
        # features from net_best_epoch_state.pt and leg 2 has run --predict
        # (which resolves to _best_epoch_state.pt, train.py:878).
        #
        # THE GLOB CANNOT MATCH THE FILE WE KEEP: net_best_epoch_state.pt does
        # not match net_epoch-*. The guards either side are still there because
        # "cannot" is a claim about today's model_prefix, and the cost of being
        # wrong is the only artifact the analysis reads.
        ("                touch ${OUT}/DONE",
         "                [ -f ${OUT}/net_best_epoch_state.pt ] || {\n"
         "                  echo \"FATAL: no net_best_epoch_state.pt in ${OUT};\"\n"
         "                  echo \"       refusing to prune per-epoch checkpoints.\"; exit 1; }\n"
         "                rm -f ${OUT}/net_epoch-*_state.pt ${OUT}/net_epoch-*_optimizer.pt\n"
         "                [ -f ${OUT}/net_best_epoch_state.pt ] || {\n"
         "                  echo \"FATAL: the prune removed net_best_epoch_state.pt in ${OUT}.\"; exit 1; }\n"
         "                touch ${OUT}/DONE", 2),
        # ---- item 36 addendum: the val cut LOWERED utilisation -----------
        # Cutting validation 200k -> 20k halved the epoch but made the GPU
        # number WORSE, because validation WAS the GPU work. Measured on the
        # relaunch, one N=1e3 epoch is 46 s: 4.4 s training and 3.1 s validating
        # (both GPU) against ~38 s of fixed overhead that does not shrink --
        # ~15 s writing the per-epoch checkpoint to a contended CephFS PVC,
        # ~12 s in weaver's per-epoch metrics, ~11 s of teardown. nvidia-smi
        # sampled 3 of 12 seconds busy: ~21%, against 38.3% before and a 40%
        # policy floor.
        #
        # THE ORDER IS THE FIX, NOT THE RECIPE. Training time scales with
        # --samples-per-epoch, so utilisation is a property of N:
        #     N=1e3, 1e4   ~16%      N=1e5   ~55%      N=1e6   ~92%
        # With N as the OUTER loop, each init runs three consecutive N=1e3 cells
        # and then three consecutive N=1e4 cells -- a contiguous ~3.8 h block at
        # ~16%, and NRP measures over 3 h windows. Swapping the loops interleaves
        # every cheap cell with an expensive one: a seed block becomes
        # [1e3, 1e4, 1e5, 1e6] = 199 min averaging 55%, and the worst 3 h window
        # is ~51%.
        #
        # This reorders WHEN cells are computed and nothing else. Every cell is
        # keyed by its own (init, N, seed) output directory, subset file and
        # seed, the loop body reads only ${N} and ${S}, and the DONE skip makes
        # the wave resumable in any order -- so cells already finished under the
        # old order stay valid and are not redone.
        ("            for N in __SIZES__; do\n"
         "              for S in __FT_SEEDS__; do",
         "            for S in __FT_SEEDS__; do\n"
         "              for N in __SIZES__; do", 2),
        # ---- item 36 addendum 2: the 85% line now blocks a wave that fits ----
        # PI-approved 2026-09-16. The guard fires before EVERY cell, and wave 2
        # tripped it at 85% with 163 GB free while needing ~41 GB.
        #
        # THE THRESHOLD WAS CALIBRATED AGAINST A DIFFERENT WAVE. 85% was set when
        # wave 2 was going to write 306 GB into 174 GB of free space -- a wave
        # that genuinely could not fit, and the guard was right to be the thing
        # that caught it. Item 36 cut the wave to ~41 GB, so the same threshold
        # now refuses a wave that peaks near 89% with ~115 GB still free. The
        # premise changed; the number had not.
        #
        # THE SECOND CONDITION IS DELIBERATELY UNTOUCHED. `g >= 50` is the check
        # that actually protects the volume: it is an absolute floor in GB and it
        # does not care how large the disk is or what fraction other people's data
        # occupies. A percentage is a proxy for "will this fill up"; 50 GB free is
        # the thing itself. Raising the proxy while keeping the floor is why this
        # is safe, and if the floor is ever the binding one the wave still stops.
        #
        # WAVE 1 AND THE BENCH LEGS KEEP 85%. space_ok is defined separately in
        # LEGS and LEGS_BENCH, so this substitution reaches wave 2 alone.
        ('[ "$p" -lt 85 ] && [ "$g" -ge 50 ]',
         '[ "$p" -lt 92 ] && [ "$g" -ge 50 ]', 1),
        ('echo "FT LEGS COMPLETE"', 'echo "FT LEGS WAVE 2 COMPLETE"', 1),
    ]
    out = LEGS
    for old, new, n in subs:
        got = out.count(old)
        if got != n:
            raise SystemExit(
                f"FATAL: wave-2 derivation expected {n} occurrence(s) of "
                f"{old[:70]!r} in LEGS, found {got}. LEGS changed; re-check the "
                "substitution rather than loosening it -- a silent miss here "
                "ships a wave-2 spec without the recipe it exists to apply.")
        out = out.replace(old, new)
    return out



# ======================================================================= wave 3
# THE APPROVED DESIGN (project lead, 2026-09-18). Every downstream comparison is
# FOUR label granularities x FIVE pretraining seeds, the PRETRAINING seed is the
# unit of replication, and every pretrained checkpoint is fine-tuned with ONE
# fine-tuning seed (seed 1, training subset s1). The running three-seed wave 2
# stays as the fine-tuning-variance sub-study. Wave 3 is therefore wave 2's
# script -- same recipe, pruning, validation size, guard and loop order, derived
# by the same asserted substitution -- run over the checkpoints wave 2 does not
# cover, into wave 2's own tree, so leg1_metrics.py / leg2_metrics.py read ONE
# tree. Init names are disjoint from wave 2's (asserted), so no cell is shared.
#
# FIVE SHARDS, ONE LOCK PER CELL. One pod per init subset, balanced by expected
# GPU-hours, and every cell is claimed with an atomic `mkdir ${OUT}.lock` before
# anything is written, so two shards cannot collide even if an init list is
# ever wrong. The FAILED / WAIT_TIMEOUT halt markers are per shard: wave 2's
# marker must not stop a shard and a shard's must not stop wave 2's restarts.
#
# NOT EMITTED BY DEFAULT: the groups in INITS_LATER, whose checkpoints did not
# exist when this wave was built. `--later <group>` emits one when it can be
# launched, and LAUNCHED_LATER below records which ones have been.
PIN_W3 = "mtx-s1.52"          # every spec below runs code that first exists here
W3_ROOT = "/data/results/ft/w2b"
BENCH_V2_ROOT = "/data/results/ft/bench_v2"
N_SHARDS = 5


def _ckpt(run: str) -> str:
    return f"/data/results/mtx/mtx-{run}/net_epoch-79_state.pt"


INITS_W3 = (
    [(f"l188-s{s}", _ckpt(f"l188-s{s}"), 188, [1]) for s in range(1, 6)]
    # NEVER mtx-l162-s1: it trained at a different rate. s1b replaced it and
    # already runs in wave 2, as do r16q1-s2/s3/s4.
    + [(f"l162-s{s}", _ckpt(f"l162-s{s}"), 162, [1]) for s in range(2, 6)]
    + [(f"r42q1-s{s}", _ckpt(f"r42q1-s{s}"), 43, [1]) for s in range(1, 6)]
    + [(f"r16q1-s{s}", _ckpt(f"r16q1-s{s}"), 17, [1]) for s in (1, 5)]
    # K is the CHECKPOINT's head width, which is what the preflight self-check
    # verifies: the mass-output twins carry one regression output after their
    # classes (ParT_sophon_arch_mass.py), and --exclude-model-weights drops the
    # whole head anyway, so they fine-tune through the identical code path.
    + [(f"l162mass-s{s}", _ckpt(f"l162mass-s{s}"), 163, [1]) for s in range(1, 6)]
    + [(f"r16q1mass-s{s}", _ckpt(f"r16q1mass-s{s}"), 18, [1]) for s in range(1, 6)]
    + [("rand-d1-s1b", _ckpt("rand-d1-s1b"), 17, [1])]
)
# The self-supervised init is CONVERTED in the pod (experiments/FT/mpm_init.py:
# its keys are `trunk.mod.*` and weaver 0.4.17 has no prefix option) and the
# converted file is what the cell loads, so its checkpoint path is in
# /workspace, like the public checkpoint's. K = 0: it has no head to check.
# mpm-s1 keeps THREE fine-tuning seeds: its pre-registered validity check is
# "beats scratch by more than the fine-tuning-seed spread at 1e3 and 1e4", and
# scratch has three seeds in wave 2.
MPM_SOURCE = {f"mpm-s{s}": _ckpt(f"mpm-s{s}") for s in (1, 2, 3)}
MPM_SOURCE["mpm-s1-v2"] = MPM_SOURCE["mpm-s1"]    # the same pretraining run, fine-tuned again
INITS_LATER = {
    "rand-d2": [("rand-d2-s2", _ckpt("rand-d2-s2"), 17, [1])],
    "rand-d3": [("rand-d3-s3", _ckpt("rand-d3-s3"), 17, [1])],
    "mpm-s1": [("mpm-s1", "/workspace/mpm-s1_trunk.pt", 0, [1, 2, 3])],
    "mpm-s2": [("mpm-s2", "/workspace/mpm-s2_trunk.pt", 0, [1])],
    "mpm-s3": [("mpm-s3", "/workspace/mpm-s3_trunk.pt", 0, [1])],
    # The two baselines again, at their own recipes (BASELINE RECIPES below), under
    # NEW names so the cells `scratch` and `mpm-s1` wrote stay as they are. Three
    # fine-tuning seeds each, as the cells they supersede: scratch has no
    # pretraining seed, and mpm-s1 kept three for the validity bar.
    "scratch-v2": [("scratch-v2", "", 0, [1, 2, 3])],
    "mpm-s1-v2": [("mpm-s1-v2", "/workspace/mpm-s1_trunk.pt", 0, [1, 2, 3])],
}
# LATER GROUPS THAT HAVE BEEN LAUNCHED, so their specs may be committed like any
# launched spec while every other later group must still have none on disk
# (tests/test_wave3_specs.py). A group joins only when its pretraining JOB is
# Complete -- not when its last epoch file appears. On 2026-09-21 mpm-s1's
# net_epoch-79 files existed while the job was still in its closing validation
# pass, and that test stopped a premature emit. mpm-s1: job Complete 2026-09-22.
# rand-d2, rand-d3: pretraining Complete 2026-09-23 / 2026-09-24; launched 2026-09-27.
# scratch-v2, mpm-s1-v2: nothing to wait for (no checkpoint; mpm-s1 Complete);
# emitted 2026-09-28 for launch. mpm-s2 and mpm-s3 stay out until their jobs are.
LAUNCHED_LATER = {"mpm-s1", "rand-d2", "rand-d3", "scratch-v2", "mpm-s1-v2"}
assert LAUNCHED_LATER <= set(INITS_LATER), LAUNCHED_LATER - set(INITS_LATER)
# What smoke_checks.py load-log must see for a converted self-supervised init:
# these 39 tensors (class token, two class-attention blocks, final norm) and the
# head are the ONLY missing keys. Measured on the architecture, 2026-09-18.
MPM_FRESH = ("mod.cls_token", "mod.cls_blocks.", "mod.norm.")
MPM_N_FRESH = 39
# Init names that are self-supervised: v1's mpm-s<k>, v2's mpm-v2-s<k>, the
# self-supervised leave-one-family-out runs, mpmlofo4p-v2-s<k> (v2_runs), and the
# flow-matching runs of configs/arms/v2_ssl_runs.txt, mpmcfm-s<k> (v2_ssl_inits; 19 Dec).
MPM_PREFIXES = ("mpm-", "mpmlofo4p-", "mpmcfm-")


def _is_mpm(name: str) -> bool:
    return name.startswith(MPM_PREFIXES)


_all_new = INITS_W3 + [i for g in INITS_LATER.values() for i in g]
_names = [n for n, *_ in INITS + _all_new]
assert len(_names) == len(set(_names)), "an init name is used twice"
assert not ({n for n, *_ in INITS} & {n for n, *_ in _all_new}), (
    "a wave-3 init reuses a wave-2 name; the two waves share one output tree")
for _n, _c, _k, _s in _all_new:
    assert "/mtx-l162-s1/" not in _c and "/mtx-rand-d1-s1/" not in _c, _n
    assert _s and sorted(_s) == _s, (_n, _s)
    assert (_k == 0) == _n.startswith(("mpm-", "scratch")), (_n, _k)

# ---------------------------------------------------------------- benchmarks v2
# Top tagging and quark/gluon for every launchable init: the six of waves 1/2
# (fine-tuning seed 1 only, except scratch, which keeps its three as the
# reference row's spread) plus INITS_W3. The head re-initialisation repeats are
# restricted to two inits x 5 repeats on top tagging at N_max; they hold the
# data subset at s1 and are recorded as s2..s5 of that init, which is what the
# old template did with its 9 (bench_metrics.py tells the two apart by
# train_subsets). Those two inits have ft_seeds == [1], asserted, so a repeat's
# directory can never collide with a real fine-tuning seed's.
BENCH_V2_REPS = [1, 2, 3, 4, 5]
BENCH_V2_REP_INITS = ["l162-s1b", "r16q1-s2"]
BENCH_SIZES = {"top": [1_000, 10_000, 100_000, 1_200_000],
               "qg": [1_000, 10_000, 100_000, 1_600_000]}
# THE N=1e3 CELL GETS THE LEGS' RULE. PI decision, 2026-09-18.
#
# The published recipe is 20 epochs over the training set, and weaver floors
# steps at samples_per_epoch // batch_size (train.py:1006), so a literal N=1e3
# cell trains for ONE step per epoch -- 20 optimiser steps in total, against
# ~380 at N=1e4. That cell would measure the optimiser, not the representation,
# in the place a pretraining effect is predicted to be LARGEST. Item 25 option B
# settled exactly this for the legs (SAMPLES_PER_EPOCH above, with the
# re-shuffling verified against weaver's infinity_mode), and the benchmarks must
# not differ from the legs on a knob that is not the variable under study.
#
# So the TRAINING SET stays 1,000 jets -- that is the controlled variable -- and
# an "epoch" becomes ten passes over it: 19 steps x 20 epochs = 380, matching the
# N=1e4 cell, with the same 20 validation passes and the same best-epoch rule
# applied at the same granularity. The manifest records the samples and the steps
# actually used, so a cell says which rule produced it.
BENCH_SAMPLES_PER_EPOCH: dict[int, int] = {1_000: 10_000}
assert BENCH_SAMPLES_PER_EPOCH[1_000] == SAMPLES_PER_EPOCH[1_000], (
    "the benchmarks and the legs must decouple N=1e3 the same way, or the two "
    "tables' smallest cells are not trained to a comparable step count")
INITS_BENCH_V2 = ([(n, c, k, s if n == "scratch" else [1]) for n, c, k, s in INITS]
                  + INITS_W3)
for _n, _c, _k, _s in INITS_BENCH_V2:
    assert _n not in BENCH_V2_REP_INITS or _s == [1], (_n, _s)
HERWIG_TEST = ["/data/finetune/qg_herwig/qg_herwig_chunk0.parquet",
               "/data/finetune/qg_herwig/qg_herwig_chunk1.parquet"]
# The published test-split sizes. Asserted in the pod BEFORE any GPU work, from
# the parquet metadata, so a truncated staging fails at the top and not after
# 288 fine-tunes have been read out on a sample the community table is not.
N_TEST = {"top": 404_000, "qg": 200_000, "herwig": 200_000}


def cells_legs(inits) -> list[tuple]:
    """(leg, init, N, seed) for every cell wave 3 runs from these inits."""
    return [(leg, n, N, s) for leg in ("leg1", "leg2")
            for n, _, _, seeds in inits for s in seeds for N in SIZES]


def cells_bench(inits) -> list[tuple]:
    """(leg_<set>, init, N, seed) for every cell benchmarks v2 run."""
    out = []
    for d in BENCH_SETS:
        for n, _, _, seeds in inits:
            out += [(f"leg_{d}", n, N, s) for s in seeds for N in BENCH_SIZES[d]]
            if d == "top" and n in BENCH_V2_REP_INITS:
                out += [(f"leg_{d}", n, BENCH_SIZES[d][-1], r)
                        for r in BENCH_V2_REPS if r not in seeds]
    return out


# EXPECTED GPU-HOURS PER CELL -- used to balance the shards and by --plan only.
#   legs    145/144 h: wave 2's own header (144 fine-tunes, ~145 GPU-h) under
#           the protocol these cells run.
#   top/qg  docs/PRD_PLAN.md 5 [V]: "top/q-g ParT recipe ~ 2.3-3 h per
#           checkpoint at N_max" -> 2.3 h top (1.2M jets), 3.0 h q/g (1.6M).
#           Smaller N: the same 20 epochs with training scaled by N over the
#           ~38 s/epoch fixed overhead wave 2 measured, plus the validation
#           pass (20k at N <= 1e4, 200k above): ~0.2 h at 1e3 and 1e4, ~0.5 h
#           at 1e5. +0.05 h per cell for the test read-out.
#           1e3 AND 1e4 CARRY THE SAME FIGURE, and BENCH_SAMPLES_PER_EPOCH is
#           what makes that exact rather than approximate: both now run 10,000
#           samples per epoch, so they differ only in the training SET. The
#           table is unchanged by that decision -- it already assumed the
#           equality, and the fixed per-epoch overhead dominates both.
COST_LEG_CELL_H = 145 / 144
COST_BENCH_CELL_H = {"top": {1_000: 0.25, 10_000: 0.25, 100_000: 0.55, 1_200_000: 2.35},
                     "qg": {1_000: 0.25, 10_000: 0.25, 100_000: 0.55, 1_600_000: 3.05}}


def cost_h(cell) -> float:
    leg, _, N, _ = cell
    return COST_LEG_CELL_H if leg in ("leg1", "leg2") else COST_BENCH_CELL_H[leg[4:]][N]


def shard(inits, cells_of, n=N_SHARDS) -> list[list]:
    """Split inits into n disjoint subsets: heaviest init first, onto the
    lightest shard. Equal costs deal round-robin, so no shard holds one
    granularity alone. Each subset keeps the inits' original order."""
    cost = {i[0]: math.fsum(cost_h(c) for c in cells_of([i])) for i in inits}
    order = sorted(range(len(inits)), key=lambda k: (-cost[inits[k][0]], k))
    load, out = [0.0] * n, [[] for _ in range(n)]
    for k in order:
        j = min(range(n), key=lambda j: (load[j], j))
        out[j].append(k)
        load[j] += cost[inits[k][0]]
    return [[inits[k] for k in sorted(ix)] for ix in out]


def _derive(base: str, subs: list, what: str) -> str:
    """Asserted substitution, as legs_w2 does it: every replacement states how
    many times it must match and raises otherwise."""
    out = base
    for old, new, n in subs:
        got = out.count(old)
        if got != n:
            raise SystemExit(
                f"FATAL: {what} derivation expected {n} occurrence(s) of "
                f"{old[:70]!r}, found {got}. The base template changed; re-check "
                "the substitution rather than loosening it.")
        out = out.replace(old, new)
    return out


def _lock(indent: int) -> str:
    p = " " * indent
    return (
        f"{p}# ONE CELL, ONE POD. mkdir creates the directory or fails, atomically,\n"
        f"{p}# so two pods can never both believe they hold a cell, whatever the\n"
        f"{p}# init lists say. A lock left by an evicted pod of THIS job is\n"
        f"{p}# re-entered (its half-written cell is moved to .partial below, as\n"
        f"{p}# always); a lock held by any OTHER job is left alone and counted.\n"
        f"{p}mkdir -p ${{OUT%/*}}\n"
        f"{p}if ! mkdir ${{OUT}}.lock 2>/dev/null; then\n"
        f"{p}  owner=$(cat ${{OUT}}.lock/owner 2>/dev/null || echo unknown)\n"
        f"{p}  if [ \"${{owner}}\" != \"${{SHARD}}\" ]; then\n"
        f"{p}    echo \"LOCKED: ${{OUT}} is held by ${{owner}}, this is ${{SHARD}}; leaving it\"\n"
        f"{p}    NLOCKED=$((NLOCKED+1)); continue\n"
        f"{p}  fi\n"
        f"{p}  echo \"re-entering ${{OUT}}.lock, left by an earlier pod of ${{SHARD}}\"\n"
        f"{p}fi\n"
        f"{p}echo \"${{SHARD}}\" > ${{OUT}}.lock/owner\n")


def _prune(indent: int) -> str:
    """Wave 2's per-epoch checkpoint prune (item 36), at another indentation.
    tests/test_wave3_specs.py asserts it equals wave 2's line for line."""
    p = " " * indent
    return (
        f"{p}[ -f ${{OUT}}/net_best_epoch_state.pt ] || {{\n"
        f"{p}  echo \"FATAL: no net_best_epoch_state.pt in ${{OUT}};\"\n"
        f"{p}  echo \"       refusing to prune per-epoch checkpoints.\"; exit 1; }}\n"
        f"{p}rm -f ${{OUT}}/net_epoch-*_state.pt ${{OUT}}/net_epoch-*_optimizer.pt\n"
        f"{p}[ -f ${{OUT}}/net_best_epoch_state.pt ] || {{\n"
        f"{p}  echo \"FATAL: the prune removed net_best_epoch_state.pt in ${{OUT}}.\"; exit 1; }}\n")


def _mpm_convert(inits, src: dict | None = None) -> str:
    """The in-pod conversion of every self-supervised init in `inits`, from
    `src` (default MPM_SOURCE, the v1 runs)."""
    src = MPM_SOURCE if src is None else src
    out = ("          # THE SELF-SUPERVISED INIT IS CONVERTED, NOT LOADED RAW. Its keys are\n"
           "          # trunk.mod.* and weaver 0.4.17 has no prefix option, so offered raw it\n"
           "          # loads NOTHING and the trunk trains from random weights (measured;\n"
           "          # experiments/FT/mpm_init.py). The converter keeps the embedding, the\n"
           "          # pair embedding and the 8 particle-attention blocks (194 tensors) and\n"
           "          # refuses to write anything less; the class-attention blocks, class\n"
           "          # token and final norm were never trained by masked-particle modelling\n"
           "          # and start fresh, seeded by the fine-tuning seed like the head.\n")
    for n, c, k, _ in inits:
        if _is_mpm(n):
            out += (f"          [ -f {src[n]} ] || {{ echo \"FATAL: no {src[n]}\"; exit 1; }}\n"
                    f"          python3 experiments/FT/mpm_init.py --src {src[n]} --out {c}\n")
    return out


_MPM_LOADLOG = ("load-log --log ${OUT}/stdout.log --fresh-prefix " + " ".join(MPM_FRESH)
                + f" --expect-fresh {MPM_N_FRESH}")


# ============================================================ baseline recipes
# TWO BASELINES WERE NOT TRAINED FAIRLY (audit, 2026-09-28). Both are fixed for
# NEW init names only (INITS_LATER scratch-v2 / mpm-s1-v2, and mpm-s2 / mpm-s3,
# never fine-tuned); every launched spec regenerates byte for byte.
#
# FROM SCRATCH. Every scratch cell so far ran at our pretraining rate, 5e-4 --
# weaver's default flat+decay on the legs, constant (--lr-scheduler none) on the
# benchmarks -- which is not how ParT trains from scratch; on top tagging at the
# full size it reached R50 348 +- 8 against ParT's published 413 +- 16. ParT's
# own scripts (jet-universe/particle_transformer @ 2925bdb, model "ParT") train
# from scratch with --start-lr 1e-3, --optimizer ranger, --batch-size 512,
# --use-amp and weaver's default scheduler (flat, then decay to 1% over the last
# 30% of epochs); weight decay 0.01 in train_TopLandscape.sh and
# train_QuarkGluon.sh, none in train_JetClass.sh. scratch-v2 takes exactly that
# per dataset. Epochs, samples per epoch, validation size and the best-validation
# checkpoint stay those of the pretrained cells it is compared with (PRESPEC A6:
# the controls keep the best-validation rule).
#
# SELF-SUPERVISED. Masked-particle modelling never calls the class token, the two
# class-attention blocks or the final norm (MPM_FRESH; ParT_sophon_arch_mpm.py),
# so at fine-tuning they are as untrained as the head, but lr_mult matched the
# head alone and they trained at the trunk rate, 50x below it. ParT's fine-tuning
# recipe (train_TopLandscape.sh ParT-FineTune: 1e-4, lr_mult ("fc.*", 50),
# --lr-scheduler none) gives the head rate to the parameters that did not come
# from pretraining; for a self-supervised init that is the head AND these 39.
# The trunk rate, the multiplier and every supervised cell are unchanged.
PIN_REFS = "mtx-s1.64"   # NOT YET TAGGED: tag the commit carrying this block
LR_SCRATCH_PART = "1e-3"
SCRATCH_REF = "scratch-v2"
MPM_HEAD_ONLY = {"mpm-s1"}   # fine-tuned before the fix; its specs are its record
MPM_LR_MULT = "|".join(re.escape(p) for p in ("mod.fc.",) + MPM_FRESH)
MPM_N_MULT = MPM_N_FRESH + 4   # + mod.fc.0.0.{weight,bias}, mod.fc.1.{weight,bias}


def _baseline(name: str) -> str | None:
    """'scratch' or 'mpm' for an init that takes a baseline recipe above, else None."""
    if name == SCRATCH_REF:
        return "scratch"
    if _is_mpm(name) and name not in MPM_HEAD_ONLY:
        return "mpm"
    return None


REFS_GROUPS = {g for g, inits in INITS_LATER.items() if all(_baseline(n) for n, *_ in inits)}
REFS_NOTE = ("  # BASELINE RECIPES (2026-09-28), overriding the recipe stated below for this init:\n"
             "  # from scratch at ParT's own from-scratch recipe (lr 1e-3, weaver's default\n"
             "  # flat+decay; weight decay 0.01 on top and q/g, none on JetClass); self-supervised\n"
             "  # with the 39 tensors pretraining never trained at the head rate. See BASELINE\n"
             "  # RECIPES in scripts/build_ft_jobs.py. backoffLimit 1: every cell resumes from its\n"
             "  # DONE marker, so a failed job is re-applied, not retried in a loop.\n")


def _refs_note(name: str) -> str:
    """REFS_NOTE, with the retry paragraph for a spec that carries the retry logic."""
    if not robust(name):
        return REFS_NOTE
    old = ("backoffLimit 1: every cell resumes from its\n"
           "  # DONE marker, so a failed job is re-applied, not retried in a loop.\n")
    assert REFS_NOTE.count(old) == 1
    return REFS_NOTE.replace(old, "Every cell resumes from its DONE\n  # marker.\n") + _retry_note(name)


def _mult_count(indent: int) -> str:
    """weaver 0.4.17 optim() logs 'Parameters with lr multiplied by <m>:' and then
    one ' - <name>' line per matched parameter. The header alone is also printed
    when only the head matched -- the defect -- so the names are counted."""
    p = " " * indent
    return ("NMULT=$(awk '/Parameters with lr multiplied by/{f=1; next} f && /^ - /{n++; next} "
            "{f=0} END{print n+0}' ${OUT}/stdout.log)\n"
            f"{p}[ \"${{NMULT}}\" -eq {MPM_N_MULT} ] || {{\n"
            f"{p}  echo \"FATAL: weaver gave the head rate to ${{NMULT}} parameters, not the head's 4\"\n"
            f"{p}  echo \"       plus the {MPM_N_FRESH} pretraining never trained.\"; exit 1; }}\n{p}")


def _refs_subs(inits, bench: bool) -> list:
    """The substitutions that give `inits` its baseline recipe, for legs_w3
    (bench=False) or legs_bench_v2. Empty for every other init."""
    kinds = {_baseline(n) for n, *_ in inits}
    assert len(kinds) == 1, f"a baseline recipe is substituted for a whole spec: {kinds}"
    kind = kinds.pop()
    if kind == "scratch" and not bench:
        return [
            ('            [ "${name}" = "scratch" ] && continue\n',
             '            [ -z "${ckpt}" ] && continue   # from scratch: nothing to check\n', 1),
            ('          COMMON="--use-amp --batch-size 512 --num-workers 2 --fetch-by-files '
             '--fetch-step 1 --optimizer ranger --optimizer-option weight_decay 0.01"\n',
             "          # ParT from scratch on JetClass (train_JetClass.sh): no weight decay.\n"
             '          COMMON="--use-amp --batch-size 512 --num-workers 2 --fetch-by-files '
             '--fetch-step 1 --optimizer ranger"\n', 1),
            ("LR=__LR_SCRATCH__; MULT=()", f"LR={LR_SCRATCH_PART}; MULT=()", 2),
            ("head_lr_mult=__HEAD_MULT__ weight_decay=0.01 wave=3 ",
             "head_lr_mult=1 weight_decay=0 recipe=part-from-scratch wave=3 ", 2),
        ]
    if kind == "scratch":
        return [
            ('            [ "${name}" = "scratch" ] && continue\n',
             '            [ -z "${ckpt}" ] && continue   # from scratch: nothing to check\n', 1),
            ("          # The benchmark recipe, set in ONE place. --lr-scheduler none is the\n"
             "          # constant LR the published recipe specifies; weaver's default is\n"
             "          # flat+decay, which would silently anneal and make the row not\n"
             "          # comparable to the community table.\n",
             "          # ParT FROM SCRATCH (train_TopLandscape.sh / train_QuarkGluon.sh, model\n"
             "          # ParT): weaver's default flat+decay, NOT the fine-tuning recipe's\n"
             "          # constant rate; weight decay 0.01.\n", 1),
            ("--optimizer ranger --lr-scheduler none --num-epochs", "--optimizer ranger --num-epochs", 1),
            ("LR=__LR_SCRATCH__; MULT=()", f"LR={LR_SCRATCH_PART}; MULT=()", 1),
            ("head_lr_mult=__HEAD_MULT__ epochs=__BENCH_EPOCHS__ lr_schedule=constant",
             "head_lr_mult=1 epochs=__BENCH_EPOCHS__ lr_schedule=flat+decay recipe=part-from-scratch", 1),
        ]
    if kind == "mpm":
        grep = 'grep -q "Parameters with lr multiplied by __HEAD_MULT__" ${OUT}/stdout.log || {'
        rec = "head_lr_mult=__HEAD_MULT__ epochs=" if bench else "head_lr_mult=__HEAD_MULT__ weight_decay="
        return [
            ("          HEAD_MULT=(--optimizer-option lr_mult \"(r'mod\\.fc\\..*', __HEAD_MULT__)\")\n",
             "          # Self-supervised init: the class token, class-attention blocks and final\n"
             "          # norm never trained in pretraining, so they take the head rate too.\n"
             f"          HEAD_MULT=(--optimizer-option lr_mult \"(r'{MPM_LR_MULT}', __HEAD_MULT__)\")\n", 1),
            (grep, _mult_count(20 if bench else 18) + grep, 1 if bench else 2),
            (rec, rec.replace("head_lr_mult=__HEAD_MULT__ ", "head_lr_mult=__HEAD_MULT__ lr_mult_prefixes="
                              + ",".join(("mod.fc.",) + MPM_FRESH) + " "), 1 if bench else 2),
        ]
    return []


def _mpm_glob(inits) -> str:
    """The shell case pattern of the self-supervised prefixes `inits` use: `mpm-*` for
    every spec before the leave-one-family-out runs, so their text is unchanged."""
    return "|".join(f"{p}*" for p in MPM_PREFIXES if any(n.startswith(p) for n, *_ in inits))


def legs_w3(inits, shard_name: str, mpm_src: dict | None = None) -> str:
    """Wave 3 = wave 2's script over `inits`, by asserted substitution."""
    has_mpm = any(_is_mpm(n) for n, *_ in inits)
    assert not has_mpm or all(_is_mpm(n) for n, *_ in inits), (
        "a self-supervised init shares a spec only with other self-supervised "
        "inits: the load-log check below is substituted for the whole spec")
    seeds = sorted({s for *_, ss in inits for s in ss})
    subs = [
        ("          ROOT_OUT=/data/results/ft/w2b\n",
         "          ROOT_OUT=/data/results/ft/w2b\n"
         f"          SHARD={shard_name}\n"
         "          NLOCKED=0\n", 1),
        # halt markers per shard: shared ones would let one job stop another
        ("          WAIT_MARK=${ROOT_OUT}/WAIT_TIMEOUT\n",
         "          WAIT_MARK=${ROOT_OUT}/WAIT_TIMEOUT.${SHARD}\n", 1),
        ("          FAIL_MARK=${ROOT_OUT}/FAILED\n",
         "          # Per shard: wave 2 and the other shards write to this same tree,\n"
         "          # and one job's deterministic failure must not halt another's restarts.\n"
         "          FAIL_MARK=${ROOT_OUT}/FAILED.${SHARD}\n", 1),
        # no public checkpoint in any wave-3 init; the self-supervised groups
        # convert their init here instead
        (FETCH_SOPHON, _mpm_convert(inits, mpm_src) if has_mpm else "", 1),
        # name:ckpt:K:seeds -- K is the third field now, not the rest of the line
        ("ckpt=${rest%%:*}; k=${rest#*:}\n",
         "ckpt=${rest%%:*}; k=${rest#*:}; k=${k%%:*}\n", 1),
        # ...AND SO ITS PRECONDITION GOES WITH IT. Leaving the arm-S check behind
        # would hard-fail a shard on three checkpoints it never opens -- the
        # precondition inversion tests/test_spec_preconditions.py exists for
        # ("a spec hard-fails on an OPTIONAL input while never checking a
        # MANDATORY one"). The JetClass-I test-file check below STAYS: leg 2
        # does read those.
        ("          # Leg-2 preconditions, checked HERE rather than days later after leg 1.\n"
         "          for S in 1 2 3; do\n"
         "            [ -f /data/results/e1/arm_s_s${S}/net_best_epoch_state.pt ] || "
         "{ echo \"FATAL: no E1 arm S seed ${S} checkpoint\"; exit 1; }\n"
         "          done\n",
         "          # Leg-2 preconditions, checked HERE rather than days later after leg 1.\n"
         "          # The E1 arm-S checkpoints are NOT among them: wave 2 writes the\n"
         "          # leg2/ref_e1arms-s* rows and this shard does not, so refusing to\n"
         "          # start without a file it never opens would be a precondition on\n"
         "          # someone else's input.\n", 1),
        # THE E1 ARM-S REFERENCE IS WAVE 2's. It is keyed by seed, not init, so
        # five shards and wave 2 would race on the same pred.root; only wave 2
        # writes it and leg2_metrics.py reads it from the shared tree.
        ("          # The N_max scratch reference (E1 arm S, three seeds) on the SAME subset.\n"
         "          for S in 1 2 3; do\n"
         "            OUT=${ROOT_OUT}/leg2/ref_e1arms-s${S}\n"
         "            [ -f ${OUT}/DONE ] && continue\n"
         "            CK=/data/results/e1/arm_s_s${S}/net_best_epoch_state.pt\n"
         "            [ -f \"${CK}\" ] || { echo \"FATAL: no ${CK}\"; exit 1; }\n"
         "            mkdir -p ${OUT}\n"
         "            weaver --predict --data-test ${TEST1} ${PRED} -o fc_params '[(512,0.1)]' "
         "--model-prefix ${CK} --predict-output ${OUT}/pred.root 2>&1 | tee ${OUT}/predict.log | tail -3\n"
         "            # weaver's save_root catches its own write errors and still exits 0.\n"
         "            [ -f ${OUT}/pred.root ] || { echo \"FATAL: no pred.root in ${OUT}\"; exit 1; }\n"
         "            touch ${OUT}/DONE\n"
         "          done\n\n",
         "          # The E1 arm-S reference rows (leg2/ref_e1arms-s*) are written by wave 2\n"
         "          # alone; they are keyed by seed, not init, and five shards racing on one\n"
         "          # pred.root is exactly what the per-cell lock exists to prevent.\n\n", 1),
        # the subset precondition checks every seed any init in this shard runs
        ("          for S in __FT_SEEDS__; do\n"
         "            for N in __SIZES__; do\n"
         "              for SUB in ${SUB2} ${SUB1}; do\n",
         f"          for S in {' '.join(map(str, seeds))}; do\n"
         "            for N in __SIZES__; do\n"
         "              for SUB in ${SUB2} ${SUB1}; do\n", 1),
        # each init runs ITS OWN seeds
        ("            name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}\n"
         "            for S in __FT_SEEDS__; do\n",
         "            name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}; seeds=${spec##*:}\n"
         "            for S in ${seeds//,/ }; do\n", 2),
        ("                [ -f ${OUT}/DONE ] && { echo \"skip ${OUT} (DONE)\"; continue; }\n",
         "                [ -f ${OUT}/DONE ] && { echo \"skip ${OUT} (DONE)\"; continue; }\n"
         + _lock(16), 2),
        ("                touch ${OUT}/DONE\n",
         "                touch ${OUT}/DONE\n"
         "                rm -rf ${OUT}.lock\n", 2),
        # THE 128-d FEATURES NOTHING READS. leg1_metrics.py is the only reader of
        # a leg-1 cache and its discover() gates on logits.npy + label188.npy and
        # opens exactly those two (leg1_metrics.py:84-92, 95-97); no probe, no
        # anomaly job and no phase-0 script is ever pointed at a leg tree
        # (job-ft-phase0a imports probe.py for log1m_auc / rejection_at only, and
        # the phase-0 readers glob pred.root). At 500,000 strided rows the matrix
        # is 256 MB per leg-1 cell, 27.6 GB across wave 3 -- against 199 GB free
        # and ~123 GB owed by waves 2 and 3 plus the benchmarks, i.e. a shard
        # halting mid-wave on space_ok. Deleted AFTER the smoke check above,
        # which loads all three arrays, in the same place and the same way the
        # v2 benchmarks do it. logits.npy, label188.npy, observers.npz and
        # extract_manifest.json stay: those are what the analysis opens.
        #
        # WAVE 2 IS UNTOUCHED, as with every other item-36 cut: its spec is the
        # provenance record of a running job and must stay byte-identical.
        ("                python3 experiments/FT/smoke_checks.py features "
         "--dir ${OUT}/features_v2 --n 500000 --k 162\n",
         "                python3 experiments/FT/smoke_checks.py features "
         "--dir ${OUT}/features_v2 --n 500000 --k 162\n"
         "                rm -f ${OUT}/features_v2/features.npy\n", 1),
        ("weight_decay=0.01 wave=2 ", "weight_decay=0.01 wave=3 ", 2),
        ('echo "FT LEGS WAVE 2 COMPLETE"',
         'echo "FT LEGS WAVE 3 ${SHARD} COMPLETE (${NLOCKED} cells left to another job)"', 1),
    ]
    if has_mpm:
        subs += [
            # no head to self-check; the converter already verified the trunk
            ("            [ -f \"${ckpt}\" ] || { echo \"FATAL: ${name}: no ${ckpt}\"; exit 1; }\n"
             "            python3 experiments/EVAL/extract_features.py --checkpoint ${ckpt} --num-classes ${k}",
             "            [ -f \"${ckpt}\" ] || { echo \"FATAL: ${name}: no ${ckpt}\"; exit 1; }\n"
             f"            case ${{name}} in {_mpm_glob(inits)}) continue;; esac   # no head: verified by mpm_init.py\n"
             "            python3 experiments/EVAL/extract_features.py --checkpoint ${ckpt} --num-classes ${k}", 1),
            ("load-log --log ${OUT}/stdout.log", _MPM_LOADLOG, 2),
        ]
    subs += _refs_subs(inits, bench=False)
    return _derive(legs_w2(), subs, f"wave-3 {shard_name}")


def legs_bench_v2(inits, shard_name: str, mpm_src: dict | None = None) -> str:
    """Benchmarks v2 = LEGS_BENCH over `inits`, by asserted substitution.

    What changes and why: wave 2's prune, validation size at N <= 1e4 and loop
    order (item 36, measured); per-init seeds and the restricted head re-init
    repeats (the approved design); features.npy deleted after its smoke check
    (bench_metrics.py reads logits.npy, label188.npy and DONE; nothing reads
    the 128-d features -- 207 MB per top cell); the Herwig read-out on the q/g
    cells; the per-cell lock and per-shard halt marker. The recipe constants,
    the 85% guard and the constant-LR scheduler are untouched.
    """
    has_mpm = any(_is_mpm(n) for n, *_ in inits)
    assert not has_mpm or all(_is_mpm(n) for n, *_ in inits)
    has_public = any(c == "/workspace/sophon_public.pt" for _, c, *_ in inits)
    spe = "".join(f"{n}) echo {v};; " for n, v in BENCH_SAMPLES_PER_EPOCH.items())
    subs = [
        # 85% -> 92%, PI decision 2026-09-22 (DECISIONS_PENDING item 43, option C,
        # "for now"), the same raise wave 2 got on 2026-09-16 and by the same
        # mechanism. The benchmark wave -- the only route to the two outstanding
        # confirmatory predictions -- was refusing at 85% while waves 2 and 3,
        # which are not on that path, kept writing up to 92%, so it could never
        # restart on its own. `g >= 50`, the absolute floor that actually
        # protects the volume, is untouched. Confined to bench v2: LEGS_BENCH
        # (v1, never launched) and the Herwig staging keep 85%.
        ('[ "$p" -lt 85 ] && [ "$g" -ge 50 ]',
         '[ "$p" -lt 92 ] && [ "$g" -ge 50 ]', 1),
        ("          ROOT_OUT=/data/results/ft\n          mkdir -p ${ROOT_OUT}\n",
         f"          ROOT_OUT={BENCH_V2_ROOT}\n"
         f"          SHARD={shard_name}\n"
         "          NLOCKED=0\n"
         "          mkdir -p ${ROOT_OUT}\n", 1),
        ("            *) echo \"FATAL: no test files for $1\" >&2; exit 1;; esac; }\n",
         "            *) echo \"FATAL: no test files for $1\" >&2; exit 1;; esac; }\n"
         "          # N <= 1e4 validates on 20k jets, as wave 2 does (item 36): a 200k\n"
         "          # pass there is 20-200x the training set and was measured to hold the\n"
         "          # GPU at 16-21%. Best-epoch selection on aggregate accuracy resolves\n"
         "          # the observed ~0.01 epoch-to-epoch step at s.e. 0.003 with 20k jets.\n"
         "          val_for () { if [ \"$1\" -le 10000 ]; then echo 20000; else echo 200000; fi; }\n"
         "          # BENCH_SAMPLES_PER_EPOCH in scripts/build_ft_jobs.py; empty = N itself.\n"
         f"          samples_for () {{ case $1 in {spe}*) echo $1;; esac; }}\n"
         f"          HERWIG=\"{' '.join(HERWIG_TEST)}\"\n"
         "          nrows () { python3 -c \"import sys, pyarrow.parquet as pq; "
         "print(sum(pq.ParquetFile(f).metadata.num_rows for f in sys.argv[1:]))\" \"$@\"; }\n", 1),
        ("            [ -f \"$(cfg_for ${D})\" ] || { echo \"FATAL: ${D}: no $(cfg_for ${D})\"; exit 1; }\n"
         "          done\n",
         "            [ -f \"$(cfg_for ${D})\" ] || { echo \"FATAL: ${D}: no $(cfg_for ${D})\"; exit 1; }\n"
         "          done\n"
         "          for f in ${HERWIG}; do\n"
         "            [ -f \"${f}\" ] || { echo \"FATAL: no ${f} -- run ft-stage-qg-herwig-raunav first\"; exit 1; }\n"
         "          done\n"
         "          # The test sets must be the PUBLISHED splits, or the rows do not drop\n"
         "          # into the community table. Counted from parquet metadata, here, not\n"
         "          # discovered by a failed smoke check after the fine-tune is paid for.\n"
         "          NTEST_top=$(nrows $(test_for top)); NTEST_qg=$(nrows $(test_for qg)); NTEST_herwig=$(nrows ${HERWIG})\n"
         "          echo \"test jets: top ${NTEST_top}  qg ${NTEST_qg}  qg-herwig ${NTEST_herwig}\"\n"
         f"          [ \"${{NTEST_top}}\" -eq {N_TEST['top']} ] && [ \"${{NTEST_qg}}\" -eq {N_TEST['qg']} ] "
         f"&& [ \"${{NTEST_herwig}}\" -eq {N_TEST['herwig']} ] || {{\n"
         f"            echo \"FATAL: test sets are not the published {N_TEST['top']} / {N_TEST['qg']} / "
         f"{N_TEST['herwig']} jets\"; exit 1; }}\n"
         "          ntest_for () { case $1 in top) echo ${NTEST_top};; qg) echo ${NTEST_qg};; esac; }\n", 1),
        ("          FAIL_MARK=${ROOT_OUT}/FAILED_BENCH\n",
         "          FAIL_MARK=${ROOT_OUT}/FAILED_BENCH.${SHARD}\n", 1),
        (FETCH_SOPHON, FETCH_SOPHON if has_public else (_mpm_convert(inits, mpm_src) if has_mpm else ""), 1),
        # seeds travel with the init; repeats are named per init; seeds OUTSIDE
        # sizes so the cheap and expensive cells interleave (item 36 addendum)
        ("              name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}\n"
         "              for N in $(sizes_for ${D}); do\n",
         "              name=${spec%%:*}; rest=${spec#*:}; ckpt=${rest%%:*}\n"
         "              seeds=${spec##*:}; seeds=${seeds//,/ }\n"
         "              # Head re-initialisations: top only, N_max only, and only the inits\n"
         "              # named here -- the benchmark's convention for the headline cell,\n"
         "              # restricted to two inits x 5 (the approved design). A repeat runs\n"
         "              # as seed S on the s1 subset; S=1 IS the ordinary seed-1 cell.\n"
         "              REPS=\"\"\n"
         "              if [ \"${D}\" = \"top\" ]; then\n"
         f"                case \" {' '.join(BENCH_V2_REP_INITS)} \" in *\" ${{name}} \"*) "
         f"REPS=\"{' '.join(map(str, BENCH_V2_REPS))}\";; esac\n"
         "              fi\n"
         "              for S in $(echo ${seeds} ${REPS} | tr ' ' '\\n' | sort -nu); do\n"
         "                for N in $(sizes_for ${D}); do\n", 1),
        ("                # 9 head re-inits at N_max, top only, pretrained arms only --\n"
         "                # the benchmark's convention for the headline cell\n"
         "                # (docs/PRD_PLAN.md 4.1). Everywhere else the three\n"
         "                # fine-tuning seeds are the spread.\n"
         "                REPS=\"__FT_SEEDS__\"\n"
         "                if [ \"${D}\" = \"top\" ] && [ \"${N}\" = \"${NMAX}\" ] && [ -n \"${ckpt}\" ]; then\n"
         "                  REPS=\"__NMAX_REPS__\"\n"
         "                fi\n"
         "                for S in ${REPS}; do\n", "", 1),
        ("                  DSEED=${S}\n"
         "                  [ \"${REPS}\" = \"__NMAX_REPS__\" ] && DSEED=1\n",
         "                  DSEED=${S}\n"
         "                  case \" ${seeds} \" in\n"
         "                    *\" ${S} \"*) ;;\n"
         "                    *) [ \"${N}\" = \"${NMAX}\" ] || continue\n"
         "                       DSEED=1;;\n"
         "                  esac\n", 1),
        ("                  [ -f ${OUT}/DONE ] && { echo \"skip ${OUT} (DONE)\"; continue; }\n",
         "                  [ -f ${OUT}/DONE ] && { echo \"skip ${OUT} (DONE)\"; continue; }\n"
         + _lock(18), 1),
        ("data_config=${CFG} num_classes=2 batch_size=512 steps_per_epoch=$((N/512))",
         "data_config=${CFG} num_classes=2 batch_size=512 "
         "samples_per_epoch=$(samples_for ${N}) steps_per_epoch=$(($(samples_for ${N})/512)) "
         "samples_per_epoch_val=$(val_for ${N}) wave=bench-v2", 1),
        ("--start-lr ${LR} --samples-per-epoch ${N} --samples-per-epoch-val 200000",
         "--start-lr ${LR} --samples-per-epoch $(samples_for ${N}) --samples-per-epoch-val $(val_for ${N})", 1),
        ("                  touch ${OUT}/DONE\n",
         "                  python3 experiments/FT/smoke_checks.py features --dir ${OUT}/features --n $(ntest_for ${D}) --k 2\n"
         "                  # 128 floats per test jet that nothing reads (bench_metrics.py opens\n"
         "                  # logits.npy, label188.npy and DONE): 207 MB per top cell, gone.\n"
         "                  rm -f ${OUT}/features/features.npy\n"
         "                  if [ \"${D}\" = \"qg\" ]; then\n"
         "                    # GENERATOR SHIFT: the same model on Herwig 7.1 jets it never saw\n"
         "                    # (Zenodo 3066475, staged by ft-stage-qg-herwig-raunav). Its own\n"
         "                    # --out, because extract_features refuses to write a cache that\n"
         "                    # holds another manifest; then the pair is moved beside the Pythia\n"
         "                    # one under the names bench_metrics.py --herwig reads.\n"
         "                    python3 experiments/EVAL/extract_features.py --checkpoint ${OUT}/net_best_epoch_state.pt "
         "--num-classes 2 --arm FT_${D}_${name}_N${N}_s${S}_herwig "
         "--data-config ${CFG} --data-test ${HERWIG} --observers jet_pt jet_energy "
         "--out ${OUT}/features_herwig --batch-size 512 --num-workers 1 --fetch-step 1 --save-logits\n"
         "                    python3 experiments/FT/smoke_checks.py features --dir ${OUT}/features_herwig --n ${NTEST_herwig} --k 2\n"
         "                    rm -f ${OUT}/features_herwig/features.npy\n"
         "                    mv ${OUT}/features_herwig/logits.npy ${OUT}/features/logits_herwig.npy\n"
         "                    mv ${OUT}/features_herwig/label188.npy ${OUT}/features/label_herwig.npy\n"
         "                  fi\n"
         "                  # Per-epoch checkpoints (state + optimizer, 20 x ~26 MB), read by\n"
         "                  # nothing once the best-epoch copy exists -- wave 2's prune, item 36.\n"
         + _prune(18)
         + "                  touch ${OUT}/DONE\n"
         "                  rm -rf ${OUT}.lock\n", 1),
        ('echo "FT BENCH LEGS COMPLETE"',
         'echo "FT BENCH V2 ${SHARD} COMPLETE (${NLOCKED} cells left to another job)"', 1),
    ]
    if has_mpm:
        subs.append(("load-log --log ${OUT}/stdout.log", _MPM_LOADLOG, 1))
    subs += _refs_subs(inits, bench=True)
    return _derive(LEGS_BENCH, subs, f"bench-v2 {shard_name}")


# ========================================================= bench v3, last epoch
# WHY THIS WAVE EXISTS (found 2026-09-27). docs/PRESPEC_2026-09.md 2.8 registers
# "Fine-tuning: last epoch", but every fine-tune in the project -- bench v2
# included -- scores net_best_epoch_state.pt, the best-VALIDATION epoch, the rule
# docs/PRD_PLAN.md 4.1 wrote on 2026-09-07. The two documents disagree, and
# bench v2's prune deleted every other epoch, so the registered C2 and C3 cannot
# be computed from what is on disk. This wave reruns exactly their 40 cells --
# the 20 granularity models, fine-tuning seed 1, each benchmark's full training
# set -- with bench v2's script unchanged, and scores BOTH checkpoints of the same
# run: the last epoch into features_last/ (the registered rule) and the best
# epoch into features/ (bench v2's rule), so the two can be compared on one run.
# The last-epoch weights are kept as net_last_epoch_state.pt. New root: nothing
# in bench v2 is read or overwritten.
BENCH_V3_ROOT = "/data/results/ft/bench_v3_lastepoch"
BENCH_V3_LAST_EPOCH = BENCH_EPOCHS - 1          # weaver numbers epochs from 0
_GRANULARITY = re.compile(r"^(l188|l162|r42q1|r16q1)-s[1-5]b?$")
INITS_BENCH_V3 = [(n, c, k, [1]) for n, c, k, _ in INITS_BENCH_V2 if _GRANULARITY.match(n)]
assert len(INITS_BENCH_V3) == 20, [n for n, *_ in INITS_BENCH_V3]


def cells_bench_v3(inits) -> list[tuple]:
    """(leg_<set>, init, N_max, 1): the confirmatory cells only."""
    return [(f"leg_{d}", n, BENCH_SIZES[d][-1], 1) for d in BENCH_SETS for n, *_ in inits]


def _extract_last(indent: int) -> str:
    """Score the last epoch, Pythia and (q/g) Herwig, exactly as bench v2 scores
    the best one, then keep its weights under a name the prune cannot match."""
    p = " " * indent
    last = f"${{OUT}}/net_epoch-{BENCH_V3_LAST_EPOCH}_state.pt"
    ext = ("python3 experiments/EVAL/extract_features.py --checkpoint {ck} --num-classes 2 "
           "--arm FT_${{D}}_${{name}}_N${{N}}_s${{S}}{sfx} --data-config ${{CFG}} --data-test {test} "
           "--observers jet_pt jet_energy --out {out} --batch-size 512 --num-workers 1 "
           "--fetch-step 1 --save-logits\n")
    return (
        f"{p}# PRESPEC 2.8's rule: the LAST epoch. Same extractor, same test set.\n"
        f"{p}[ -f {last} ] || {{ echo \"FATAL: no {last}; the last epoch is what PRESPEC 2.8 registers\"; exit 1; }}\n"
        + p + ext.format(ck=last, sfx="_last", test="${TEST}", out="${OUT}/features_last")
        + f"{p}python3 experiments/FT/smoke_checks.py features --dir ${{OUT}}/features_last --n $(ntest_for ${{D}}) --k 2\n"
        f"{p}rm -f ${{OUT}}/features_last/features.npy\n"
        f"{p}if [ \"${{D}}\" = \"qg\" ]; then\n"
        + p + "  " + ext.format(ck=last, sfx="_last_herwig", test="${HERWIG}",
                                out="${OUT}/features_last_herwig")
        + f"{p}  python3 experiments/FT/smoke_checks.py features --dir ${{OUT}}/features_last_herwig --n ${{NTEST_herwig}} --k 2\n"
        f"{p}  mv ${{OUT}}/features_last_herwig/logits.npy ${{OUT}}/features_last/logits_herwig.npy\n"
        f"{p}  mv ${{OUT}}/features_last_herwig/label188.npy ${{OUT}}/features_last/label_herwig.npy\n"
        f"{p}  rm -rf ${{OUT}}/features_last_herwig\n"
        f"{p}fi\n"
        f"{p}cp {last} ${{OUT}}/net_last_epoch_state.pt\n")


def legs_bench_v3_last(inits, shard_name: str) -> str:
    """bench v2's script for `inits`, by asserted substitution: N_max only, no
    head re-initialisation repeats, its own root and wave label, and the last
    epoch scored beside the best one before the prune."""
    subs = [
        (f"          ROOT_OUT={BENCH_V2_ROOT}\n", f"          ROOT_OUT={BENCH_V3_ROOT}\n", 1),
        ("            top) echo \"1000 10000 100000 1200000\";;\n"
         "            qg)  echo \"1000 10000 100000 1600000\";;\n",
         "            top) echo \"1200000\";;\n"
         "            qg)  echo \"1600000\";;\n", 1),
        (f"REPS=\"{' '.join(map(str, BENCH_V2_REPS))}\";; esac\n", "REPS=\"\";; esac\n", 1),
        ("samples_per_epoch_val=$(val_for ${N}) wave=bench-v2",
         "samples_per_epoch_val=$(val_for ${N}) wave=bench-v3-lastepoch", 1),
        ("                  # Per-epoch checkpoints (state + optimizer, 20 x ~26 MB), read by\n",
         _extract_last(18)
         + "                  # Per-epoch checkpoints (state + optimizer, 20 x ~26 MB), read by\n", 1),
        ("                  touch ${OUT}/DONE\n                  rm -rf ${OUT}.lock\n",
         "                  [ -f ${OUT}/net_last_epoch_state.pt ] || {\n"
         "                    echo \"FATAL: the prune removed net_last_epoch_state.pt in ${OUT}.\"; exit 1; }\n"
         "                  touch ${OUT}/DONE\n                  rm -rf ${OUT}.lock\n", 1),
        ("FAILED_BENCH.${SHARD}", "FAILED_BENCH_V3.${SHARD}", 1),
        ("FT BENCH V2 ${SHARD} COMPLETE", "FT BENCH V3 LAST-EPOCH ${SHARD} COMPLETE", 1),
    ]
    return _derive(legs_bench_v2(inits, shard_name), subs, f"bench-v3 {shard_name}")


STAGE_HERWIG = PREAMBLE + """
          # THE GENERATOR-SHIFT TEST SET: EnergyFlow quark/gluon showered by
          # Herwig 7.1 (Zenodo 3066475; 40 files verified against the API on
          # 2026-09-18, we take two of the 20 PLAIN ones, never *_withbc_*).
          # Only the two evaluated chunks are staged: 200,000 jets, the size of
          # the Pythia test split, so the two read-outs carry the same
          # statistical weight. Same converter, same measured deta/dphi
          # convention, same lepton charge-sign fix as qg_v2.
          OUT=/data/finetune/qg_herwig
          [ -e ${OUT} ] && { echo "FATAL: ${OUT} exists; staged data is never overwritten"; exit 1; }
          space_ok () { local p=$(df --output=pcent /data | tail -1 | tr -dc 0-9); local g=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); echo "/data ${p}% used, ${g}G free"; [ "$p" -lt 85 ] && [ "$g" -ge 50 ] || { echo "FATAL: /data at ${p}% used, ${g}G free: stop and ask the PI"; exit 1; }; }
          space_ok
          # Into a temporary directory, renamed only once complete: a retry can
          # never find a half-staged ${OUT} and refuse, nor overwrite one.
          TMP=${OUT}.staging.$(date -u +%s)
          python3 scripts/stage_downstream.py --dataset qg_herwig --out ${TMP} \\
            --raw /data/finetune/_raw --limit-files 2
          for i in 0 1; do
            [ -f ${TMP}/qg_herwig_chunk${i}.parquet ] || { echo "FATAL: chunk ${i} not written"; exit 1; }
          done
          mv ${TMP} ${OUT}
          ls -la ${OUT}; du -sh ${OUT}
          echo "STAGE QG HERWIG DONE"
"""


# ================================================================== v2 (2026-09-29)
# THE AUDIT OF 2026-09-29, item 4 and must-fix 6, 7 and 14:
#   * JetClass-II fine-tuning trained on jets from the PRETRAINING files. v2 draws
#     its subsets from the fine-tuning held-out files only (make_subsets.py
#     jc2v2), one draw per size used by every cell, and validates on a fixed
#     20,480-jet sample evaluated whole every epoch (--steps-per-epoch-val -1: a
#     finite validation pass, and weaver drops no partial batch because the size
#     is a multiple of 512), where v1 drew 19,968 jets per epoch from a rotating
#     200k stream.
#   * The manifests recorded steps_per_epoch = N/512 (1 at N = 1e3) while weaver
#     ran samples_per_epoch // 512 (19). v2 records the samples and steps from the
#     variable weaver is given, and each cell checks weaver's own log agrees.
#   * Every v2 cell loads its pretrained checkpoint by RULE, resolved in the pod
#     (experiments/FT/ft_v2.py resolve): `best70`, the primary (amendment A14),
#     the first maximum on the fixed validation sample within epochs 70-79;
#     `wavg`, the robustness check, the weight average of epochs 70-79 that the
#     v2 pretraining writes (net_wavg70-79_state.pt; chosen after the
#     output-layer diagnostic, experiments/FIGS/data/head_epoch_diag). Each rule
#     has its own tree. The self-supervised runs resolve by the same rules.
#   * JetClass and the benchmarks keep their subsets and recipe, so the complete
#     from-scratch cells of v1 are reused; every v2 job first checks that the
#     subsets it reads have the sha256 on record (V2_SHA_TABLE), the record the
#     staging job wrote and the read-outs check reused cells against.
# Nothing here that loads a v2 checkpoint may be applied before the checkpoints
# exist (no pretraining launches): only the staging job and the from-scratch
# JetClass-II reference, which load none.
# The specs that load a v2 checkpoint: the tag with the best70 resolver.
PIN_V2 = "mtx-s1.98"
# The from-scratch reference loads none; it was launched at this tag
# (ledger ft-v2-legs-scratch), and its spec is the record of that run.
PIN_V2_SCRATCH = "mtx-s1.88"
# The staging job runs before the sha256 record exists, so it is tagged first.
PIN_V2_SUBSETS = "mtx-s1.83"
# The first tag with the whole resumable logic (cell_resume.py, ft_weaver.py,
# gpu_probe.py, slim_outputs.py): every resumable spec pins it or later.
PIN_RESUME = "mtx-s1.88"
V2_SUBSETS = "/data/finetune/jc2_v2"
V2_SHA_TABLE = "experiments/FT/data/ft_v2_subsets_sha256.json"
V2_ROOT = "/data/results/ft_v2"
MTX_V2 = "/data/results/mtx_v2"
# The primary and A8's robustness check, which A8 requires for every result,
# fine-tuning included. The global best epoch (`bestval`) is not fine-tuned: A14
# lists it as a sensitivity check without A8's "fine-tuning included", and a third
# rule would add half again to the fine-tuning cost (~1,370 GPU-h by cost_h on the
# 88-run grid of 2026-10-02). It is read out frozen only
# (scripts/build_extract_jobs.py, V2_CHECKPOINTS).
# PI, 2026-10-09: one fine-tuning per pretrained model ("one per seed"), from the primary
# checkpoint; the weight average stays a check of the frozen readouts only.
V2_RULES = ("best70",)
V2_VAL_JETS = 20_480
V2_GRID = ROOT / "configs" / "arms" / "v2_grid.json"
V2_EXPECTED = "experiments/FT/data/ft_v2_expected_cells.json"
# STORAGE BUDGET (coordinator, 2026-10-01). Bytes a DONE v2 cell keeps, measured on
# the v1 cells by job-ft-inspect-retries-3-raunav (2026-10-01) with the v2 read-outs
# slimmed (experiments/FT/slim_outputs.py): leg 1 = net_best 9.3 MB + the logits of
# every LEG1_AUC_STRIDE-th row 81 MB + argmax, labels 2 MB + observers 8 MB + logs
# 4.4 MB; leg 2 = net_best 8.9 MB + pred.root's label/score branches 80.1 MB + logs
# 4.9 MB; a benchmark cell 16.6 MB, at the full training set 44.2 MB with its last
# epoch kept and scored. While a cell trains it also holds one state + optimizer
# pair per epoch (26.8 MB), so each running spec adds its largest cell's epochs.
LEG1_AUC_STRIDE = 4
V2_CELL_BYTES = {"leg1": 105e6, "leg2": 95e6, "bench": 17e6, "bench_nmax": 45e6}
EPOCH_PAIR_BYTES = 26.8e6
assert V2_VAL_JETS % 512 == 0
V2_POOL = ("/jc2/jet_data/Res2P_{0204..0249}.parquet /jc2/jet_data/Res34P_{0876..1074}.parquet "
           "/jc2/jet_data/QCD_{0285..0349}.parquet")
# The subsets v2 reuses unchanged, and the Herwig test pair: hashed by the
# staging job, checked by every v2 job before it reads them.
V2_REUSED = (["/data/finetune/jc1/val.parquet", "/data/finetune/top_sub/val.parquet",
              "/data/finetune/qg_v2_sub/val.parquet"] + HERWIG_TEST
             + [f"/data/finetune/jc1/train_N{n}_s{s}.parquet" for n in SIZES for s in FT_SEEDS]
             + [f"/data/finetune/{d}/train_N{n}_s{s}.parquet"
                for d, b in (("top_sub", "top"), ("qg_v2_sub", "qg"))
                for n in BENCH_SIZES[b] for s in FT_SEEDS])


def v2_runs() -> list[tuple[str, str, int, int]]:
    """(init name, run directory, head width K, tier) for every pretraining run in
    configs/arms/v2_grid.json. The run directory is mtx-<arm, lower case, no
    underscores>-s<seed>, as v1 named the same arms (L162_MASS -> mtx-l162mass-s1),
    and the init name drops the mtx-. K is the checkpoint's head: the classes, plus
    the mass node, 0 for a self-supervised arm. The arm named MPM's inits are
    mpm-v2-s<seed> and MPM_LOFO4P's mpmlofo4p-v2-s<seed>: the prefix routes them
    through the self-supervised recipe (MPM_PREFIXES, _baseline, BASELINE RECIPES),
    and mpm-s1 would not -- it is v1's head-only record (MPM_HEAD_ONLY)."""
    if not V2_GRID.exists():
        raise SystemExit(f"FATAL: {V2_GRID.relative_to(ROOT)} does not exist; it lists the v2 runs")
    out = []
    for arm in json.loads(V2_GRID.read_text())["arms"]:
        slug = arm["name"].lower().replace("_", "")
        mpm = arm["objective"] == "mpm"
        k = 0 if mpm else arm["num_classes"] + (1 if arm["mass_lambda"] else 0)
        for s in range(1, arm["runs"] + 1):
            out.append((f"{slug}-v2-s{s}" if mpm else f"{slug}-s{s}",
                        f"{MTX_V2}/mtx-{slug}-s{s}", k, arm["tier"]))
    names = [n for n, *_ in out]
    assert len(names) == len(set(names)), names
    return out


def cells_bench_v2ckpt(inits) -> list[tuple]:
    """cells_bench without the head re-initialisation repeats, which v2 does not run."""
    return [(f"leg_{d}", n, N, s) for d in BENCH_SETS for n, _, _, seeds in inits
            for s in seeds for N in BENCH_SIZES[d]]


def _between(text: str, start: str, end: str, new: str, what: str) -> str:
    """Replace start..end (start included, end kept), each marker exactly once."""
    for mk in (start, end):
        if text.count(mk) != 1:
            raise SystemExit(f"FATAL: {what}: marker {mk[:60]!r} found {text.count(mk)} times")
    a = text.index(start)
    b = text.index(end, a)
    return text[:a] + new + text[b:]


_LEG2_MARK = "          # ---------------------------------------------------------------- leg 2\n"
_MPM_MARK = "          # THE SELF-SUPERVISED INIT IS CONVERTED, NOT LOADED RAW. Its keys are\n"


def _v2_mpm_src(inits) -> dict | None:
    """The conversion's source for v2 self-supervised inits: the file resolve links."""
    src = {n: f"/workspace/ckpt/{n}.src.pt" for n, *_ in inits if _is_mpm(n)}
    return src or None
_NAN_MARK = "# A run whose loss went to NaN is not a result even if it finishes: weaver\n"


def _verify_block(files: list[str]) -> str:
    return ("          # EVERY SUBSET THIS JOB READS, against its sha256 record, before any GPU\n"
            "          # work: the bytes the record holds, or the job stops (ft_v2.py verify).\n"
            f"          python3 experiments/FT/ft_v2.py verify --table {V2_SHA_TABLE} \\\n"
            f"            --files {' '.join(files)} || exit ${{HALT}}\n\n")


def _resolve_block(inits, rule: str) -> str:
    """Resolve every init's checkpoint by `rule`. A self-supervised init's
    selected file is linked as <init>.src.pt, which the conversion reads."""
    run = ({n: d for n, d, *_ in v2_runs()} | {"l188kin-s1": "/data/results/mtx_v2/mtx-l188kin-s1"}   # + kin_full_spec's
           | dict(v2_ssl_inits()))                                                                  # + ssl_full_specs'
    out = (f"          # v2 PRETRAINED CHECKPOINTS, rule {rule}: ft_v2.py resolve links each run's\n"
           "          # selected epoch to /workspace/ckpt/<init>.pt and records the choice in\n"
           "          # <init>.pt.json, which every cell copies beside its result.\n")
    for n, *_ in inits:
        link = f"/workspace/ckpt/{n}.src.pt" if _is_mpm(n) else f"/workspace/ckpt/{n}.pt"
        out += (f"          python3 experiments/FT/ft_v2.py resolve --run-dir {run[n]} "
                f"--rule {rule} --link {link} || exit ${{HALT}}\n")
        if _is_mpm(n):
            out += f"          cp {link}.json /workspace/ckpt/{n}.pt.json\n"
    return out + "\n"


def _steps_guard(p: str, spe: str) -> str:
    return (f"{p}# TRUE BOOKKEEPING (must-fix 14): weaver's own log must show the steps the\n"
            f"{p}# manifest records.\n"
            f"{p}grep -q \"('steps_per_epoch', $(({spe}/512)))\" ${{OUT}}/train.log || {{\n"
            f"{p}  echo \"FATAL: ${{OUT}}: weaver did not run $(({spe}/512)) steps per epoch\"; exit 1; }}\n")


def legs_v2(inits, name: str, rule: str | None) -> str:
    """wave 3's script (robust) over v2 inits, by asserted substitution. rule None is
    the from-scratch JetClass-II reference: leg 1 only, its own tree."""
    scratch = rule is None
    seeds = sorted({s for *_, ss in inits for s in ss})
    base = robust_script(legs_w3(inits, name, _v2_mpm_src(inits)), name)
    head, tail = base.split(_LEG2_MARK) if base.count(_LEG2_MARK) == 1 else (None, None)
    assert head is not None, "legs script: leg-2 marker not found once"
    fixed = (f"val_jets={V2_VAL_JETS} steps_per_epoch_val={V2_VAL_JETS // 512} "
             "val_rule=fixed-sample-whole-pass")
    wave = f"wave=v2 ckpt_rule={rule or 'none'} "
    p = " " * 16
    head = _derive(head, [
        ("          SUB2=/data/finetune/jc2\n", f"          SUB2={V2_SUBSETS}\n", 1),
        ("          ROOT_OUT=/data/results/ft/w2b\n",
         f"          ROOT_OUT={V2_ROOT}/{'scratch' if scratch else rule}\n", 1),
        ('[ "$p" -lt 92 ] && [ "$g" -ge 50 ]', '[ "$p" -lt 85 ] && [ "$g" -ge 50 ]', 1),
        ("${SUB2}/train_N${N}_s${S}.parquet", "${SUB2}/train_N${N}_s1.parquet", 2),
        ("wave=3 epochs=${EP} subset=", wave + "epochs=${EP} subset=", 1),
        ("num_classes=162 batch_size=512 steps_per_epoch=$((N/512))",
         "num_classes=162 batch_size=512 samples_per_epoch=${SPE} steps_per_epoch=$((SPE/512)) "
         + fixed, 1),
        ("--samples-per-epoch ${SPE} --samples-per-epoch-val 20000 --num-epochs ${EP}",
         "--samples-per-epoch ${SPE} --steps-per-epoch-val -1 --num-epochs ${EP}", 1),
        # only what leg1_metrics.py reads (storage budget): the logits at its AUC stride
        (f"{p}rm -f ${{OUT}}/features_v2/features.npy\n",
         f"{p}rm -f ${{OUT}}/features_v2/features.npy\n"
         f"{p}python3 experiments/FT/slim_outputs.py leg1 --dir ${{OUT}}/features_v2 --stride {LEG1_AUC_STRIDE}\n", 1),
        (p + _NAN_MARK, _steps_guard(p, "SPE")
         + f"{p}# ...and every epoch validated on the whole fixed sample, {V2_VAL_JETS} jets.\n"
         f"{p}[ \"$(grep -c \"Processed {V2_VAL_JETS} entries\" ${{OUT}}/train.log)\" -eq \"${{EP}}\" ] || {{\n"
         f"{p}  echo \"FATAL: ${{OUT}}: not every epoch validated on the fixed sample\"; exit 1; }}\n"
         + p + _NAN_MARK, 1),
    ], f"v2 legs {name} leg 1")
    tail = _derive(tail, [
        ("wave=3 epochs=${EP} subset=", wave + "epochs=${EP} subset=", 1),
        ("num_classes=10 batch_size=512 steps_per_epoch=$((N/512))",
         "num_classes=10 batch_size=512 samples_per_epoch=${SPE} steps_per_epoch=$((SPE/512)) "
         "samples_per_epoch_val=20000 steps_per_epoch_val=39 val_rule=rotating-stream", 1),
        (p + _NAN_MARK, _steps_guard(p, "SPE") + p + _NAN_MARK, 1),
        # only the branches leg2_metrics.py reads (storage budget)
        (f"{p}[ -f ${{OUT}}/pred.root ] || {{ echo \"FATAL: no pred.root in ${{OUT}}\"; exit 1; }}\n",
         f"{p}[ -f ${{OUT}}/pred.root ] || {{ echo \"FATAL: no pred.root in ${{OUT}}\"; exit 1; }}\n"
         f"{p}python3 experiments/FT/slim_outputs.py pred --file ${{OUT}}/pred.root\n", 1),
        ('echo "FT LEGS WAVE 3 ${SHARD} COMPLETE',
         f'echo "FT V2 LEGS ({"scratch" if scratch else rule}) ${{SHARD}} COMPLETE', 1),
    ], f"v2 legs {name} leg 2")
    jc2 = [f"{V2_SUBSETS}/train_N{n}_s1.parquet" for n in SIZES] + [f"{V2_SUBSETS}/val.parquet"]
    if scratch:
        # leg 1 only: JetClass's from-scratch cells are v1's, reused.
        text = _between(head, "          # Leg-2 preconditions, checked HERE rather than days later after leg 1.\n",
                        "          epochs_for () {", _verify_block(jc2), f"v2 scratch {name}")
        text = _derive(text, [("          SUB1=/data/finetune/jc1\n", "", 1),
                              ("          wait_for ${SUB1}/DONE\n", "", 1)], f"v2 scratch {name}")
        end = tail[tail.index('          echo "FT V2 LEGS'):]
        return text + end
    jc1 = ([f"/data/finetune/jc1/train_N{n}_s{s}.parquet" for n in SIZES for s in seeds]
           + ["/data/finetune/jc1/val.parquet"])
    text = _between(head, "          # Checked HERE, not hours later, for the reason item 33 records.\n",
                    "          epochs_for () {", _verify_block(jc2 + jc1), f"v2 legs {name}")
    cp = f"{p}cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n"
    anchor = _MPM_MARK if _v2_mpm_src(inits) else '          INITS="__INITS__"\n'
    text = _derive(text, [(anchor, _resolve_block(inits, rule) + anchor, 1),
                          (f"{p}CELL=${{OUT}}\n", f"{p}CELL=${{OUT}}\n" + cp, 1)], f"v2 legs {name}")
    tail = _derive(tail, [(f"{p}CELL=${{OUT}}\n", f"{p}CELL=${{OUT}}\n" + cp, 1)], f"v2 legs {name}")
    return text + _LEG2_MARK + tail


def bench_v2ckpt(inits, name: str, rule: str) -> str:
    """bench v2's script (robust) over v2 inits, by asserted substitution: its own
    tree, no head re-initialisation repeats, and the last epoch scored beside the
    best one at the full training set, as bench v3 does for C2 and C3 (A6)."""
    p = " " * 18
    files = (HERWIG_TEST + [f"/data/finetune/{d}_sub/train_N{n}_s1.parquet"
                            for d, b in (("top", "top"), ("qg_v2", "qg")) for n in BENCH_SIZES[b]]
             + ["/data/finetune/top_sub/val.parquet", "/data/finetune/qg_v2_sub/val.parquet"])
    anchor = _MPM_MARK if _v2_mpm_src(inits) else '          INITS="__INITS__"\n'
    return _derive(robust_script(legs_bench_v2(inits, name, _v2_mpm_src(inits)), name), [
        (f"          ROOT_OUT={BENCH_V2_ROOT}\n", f"          ROOT_OUT={V2_ROOT}/{rule}\n", 1),
        ('[ "$p" -lt 92 ] && [ "$g" -ge 50 ]', '[ "$p" -lt 85 ] && [ "$g" -ge 50 ]', 1),
        (anchor, _verify_block(files) + _resolve_block(inits, rule) + anchor, 1),
        (f"REPS=\"{' '.join(map(str, BENCH_V2_REPS))}\";; esac\n", "REPS=\"\";; esac\n", 1),
        ("samples_per_epoch_val=$(val_for ${N}) wave=bench-v2",
         "samples_per_epoch_val=$(val_for ${N}) steps_per_epoch_val=$(($(val_for ${N})/512)) "
         f"val_rule=rotating-stream wave=v2 ckpt_rule={rule}", 1),
        (f"{p}CELL=${{OUT}}\n",
         f"{p}CELL=${{OUT}}\n{p}cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n", 1),
        (p + _NAN_MARK, _steps_guard(p, "$(samples_for ${N})") + p + _NAN_MARK, 1),
        (f"{p}# Per-epoch checkpoints (state + optimizer, 20 x ~26 MB), read by\n",
         f"{p}if [ \"${{N}}\" = \"${{NMAX}}\" ]; then\n" + _extract_last(20) + f"{p}fi\n"
         f"{p}# Per-epoch checkpoints (state + optimizer, 20 x ~26 MB), read by\n", 1),
        ("FT BENCH V2 ${SHARD} COMPLETE", f"FT V2 BENCH ({rule}) ${{SHARD}} COMPLETE", 1),
    ], f"v2 bench {name}")


SUBSETS_JC2_V2 = PREAMBLE + f"""
          HALT={EXIT_HALT}   # the pod failure policy fails the Job at once on this code
          OUT={V2_SUBSETS}
          [ -f ${{OUT}}/DONE ] && {{ echo "FATAL: ${{OUT}} is complete; staged data is never rebuilt"; exit ${{HALT}}; }}
          POOL=({V2_POOL})
          n_present () {{ local n=0; for f in "$@"; do [ -f "$f" ] && n=$((n+1)); done; echo $n; }}
          [ "$(n_present "${{POOL[@]}}")" -eq 310 ] || {{ echo "FATAL: not all 310 held-out files are present"; exit ${{HALT}}; }}
          df -h /data
          p=$(df --output=pcent /data | tail -1 | tr -dc 0-9); g=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)
          [ "$p" -lt 85 ] && [ "$g" -ge 100 ] || {{ echo "FATAL: /data at ${{p}}% used, ${{g}}G free"; exit ${{HALT}}; }}
          # Built in ${{OUT}}.staging, moved into place only when complete. An attempt
          # killed with its pod leaves an incomplete build there, which no job has
          # read, and the next attempt starts it again.
          rm -rf ${{OUT}}.staging
          python3 experiments/FT/make_subsets.py jc2v2 --pool-files "${{POOL[@]}}" \\
            --out ${{OUT}}.staging --sizes {' '.join(map(str, SIZES))} --seeds 1 \\
            --n-files 60 --take-fraction 0.30 --val-size {V2_VAL_JETS} --n-val-files 12 || exit ${{HALT}}
          mv ${{OUT}}.staging ${{OUT}}
          ls -la ${{OUT}}; du -sh ${{OUT}}
          # The sha256 record every v2 job checks: the new subsets, and the ones
          # v2 reuses (their builds recorded no sha256). Read-only on the latter.
          python3 experiments/FT/ft_v2.py hash --out ${{OUT}}/ft_v2_subsets_sha256.json \\
            --files ${{OUT}}/train_N*_s1.parquet ${{OUT}}/val.parquet {' '.join(V2_REUSED)} || exit ${{HALT}}
          df -h /data
          # The two records the repository keeps (experiments/FT/data/), read back from this log.
          echo "BEGIN-TAR"
          tar czf - -C ${{OUT}} manifest.json ft_v2_subsets_sha256.json | base64 -w 0
          echo
          echo "END-TAR"
          echo "SUBSETS JC2 V2 DONE"
"""
# THE STAGING JOB AS IT RAN (mtx-s1.83, Complete 2026-10-01) moved the build into
# place, DONE included, BEFORE hashing ~22 GB: a pod evicted during the hash left a
# complete-looking ${OUT} with no record, which its own DONE check then refused for
# ever, and the record itself was not written atomically. Its spec stays as the
# record of that job (V2_SUBSETS_RAN). The fixed order, for any rebuild: hash the
# build where it is, under its final paths (ft_v2.py hash --as-dir), written to a
# temporary file and renamed (ft_v2.py), then move it; and a DONE without its
# record only hashes.
V2_SUBSETS_RAN = True
_SUBSETS_JC2_V2_FIXED = _derive(SUBSETS_JC2_V2, [
    ("          [ -f ${OUT}/DONE ] && { echo \"FATAL: ${OUT} is complete; staged data is never rebuilt\"; exit ${HALT}; }\n",
     "          [ -f ${OUT}/DONE ] && [ -f ${OUT}/ft_v2_subsets_sha256.json ] && {\n"
     "            echo \"FATAL: ${OUT} is complete; staged data is never rebuilt\"; exit ${HALT}; }\n"
     "          if [ ! -f ${OUT}/DONE ]; then\n", 1),
    ("          mv ${OUT}.staging ${OUT}\n"
     "          ls -la ${OUT}; du -sh ${OUT}\n"
     "          # The sha256 record every v2 job checks: the new subsets, and the ones\n"
     "          # v2 reuses (their builds recorded no sha256). Read-only on the latter.\n"
     "          python3 experiments/FT/ft_v2.py hash --out ${OUT}/ft_v2_subsets_sha256.json \\\n"
     "            --files ${OUT}/train_N*_s1.parquet ${OUT}/val.parquet ",
     "          # The sha256 record every v2 job checks -- the new subsets, under their final\n"
     "          # paths, and the ones v2 reuses -- written inside the build BEFORE it is moved.\n"
     "          python3 experiments/FT/ft_v2.py hash --out ${OUT}.staging/ft_v2_subsets_sha256.json \\\n"
     "            --as-dir ${OUT}.staging ${OUT} \\\n"
     "            --files ${OUT}.staging/train_N*_s1.parquet ${OUT}.staging/val.parquet " + " ".join(V2_REUSED)
     + " || exit ${HALT}\n"
     "          mv ${OUT}.staging ${OUT}\n"
     "          else\n"
     "          # DONE without its record: moved into place by the version that hashed after the move.\n"
     "          python3 experiments/FT/ft_v2.py hash --out ${OUT}/ft_v2_subsets_sha256.json \\\n"
     "            --files ${OUT}/train_N*_s1.parquet ${OUT}/val.parquet ", 1),
    (" || exit ${HALT}\n          df -h /data\n          # The two records",
     " || exit ${HALT}\n          fi\n          ls -la ${OUT}; du -sh ${OUT}\n          df -h /data\n          # The two records", 1),
], "staging, hash before the move")


# Nodes whose GPU faulted under the v2 jobs (scripts/build_extract_jobs.py V2_GPU_FAULT_NODES).
V2_FAULT_NODES = ("ry-gpu-04.sdsc.optiputer.net", "ry-gpu-09.sdsc.optiputer.net",
                  "nrp-01.laccd.edu", "k8s-chase-ci-01.calit2.optiputer.net")
V2_PAPER_RUNS = ROOT / "configs" / "arms" / "v2_paper_runs.txt"


def v2_paper_runs() -> list[str]:
    """The run directories the paper reports (PI, 2026-10-22), in file order."""
    return [ln.strip() for ln in V2_PAPER_RUNS.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]


def v2_groups() -> list[tuple[str, list]]:
    """(suffix, inits) per spec: one spec per run the paper reports, named by its init,
    so each run is fine-tuned as soon as it is DONE (PI, 2026-10-24) rather than in
    shards that wait for their slowest run. All are supervised. One fine-tuning seed."""
    runs = {d.rsplit("/", 1)[1]: (n, k) for n, d, k, _ in v2_runs()}
    paper = v2_paper_runs()
    assert set(paper) <= set(runs) and all(runs[d][1] for d in paper), paper
    return [(runs[d][0], [(runs[d][0], f"/workspace/ckpt/{runs[d][0]}.pt", runs[d][1], [1])])
            for d in paper]


# THE LAST RUNS' FINE-TUNING, SPLIT (2026-10-26). These runs were still pretraining when
# the others' fine-tuning was nearly done. One job does a run's fine-tunes one after another
# (the first 18 runs: ~17 h legs, ~11 h bench), so these would be the last thing the results
# wait for. Each of their jobs is split over disjoint cells: legs one job per training size
# (~4.4 h), bench one per data set (~5-6 h). Same cells, commands and seeds; only how many
# run at once differs.
V2_SPLIT_RUNS = ("r16q1mass-s1", "l162mass-s1", "l162mass-s2", "l188-s1", "r16q1-s2",
                 "flavf1r-s2", "l188-s2", "l162-s3", "r16q1-s3")
# ...and on V100 only (PI, 2026-10-27): every fine-tune of the 18 runs before them ran on a
# V100 (gpu_device_name of all 288 cells), so the paper's fine-tuning is on one GPU type.
V2_SPLIT_GPUS = ("Tesla-V100-SXM2-32GB",)


def v2_parts(kind: str, suffix: str) -> list:
    """[(name part, what the job keeps)] of one run's legs or bench fine-tuning: the one
    job, or for V2_SPLIT_RUNS one job per training size (legs) or data set (bench)."""
    if suffix not in V2_SPLIT_RUNS:
        return [("", None)]
    return [(f"-n{n}", n) for n in SIZES] if kind == "legs" else [(f"-{d}", d) for d in BENCH_SETS]


def _part_cells(cells, kind: str, part) -> list:
    return cells if part is None else [c for c in cells
                                       if (c[2] == part if kind == "legs" else c[0] == f"leg_{part}")]


def _part_script(text: str, kind: str, part, what: str) -> str:
    if part is None:
        return text
    if kind == "legs":
        loop = f"              for N in {' '.join(map(str, SIZES))}; do\n"
        return _derive(text, [(loop, f"              for N in {part}; do\n", 2)], what)
    loop = f"          for PASS in smoke nmax rest; do\n          for D in {' '.join(BENCH_SETS)}; do\n"
    return _derive(text, [(loop, f"          for PASS in smoke nmax rest; do\n          for D in {part}; do\n", 1)], what)


def cell_bytes(cell) -> float:
    leg, _, n, _ = cell
    if leg in ("leg1", "leg2"):
        return V2_CELL_BYTES[leg]
    return V2_CELL_BYTES["bench_nmax" if n == BENCH_SIZES[leg[4:]][-1] else "bench"]


def spec_bytes(cells) -> float:
    """What a spec leaves on /data, plus its largest cell's epoch checkpoints while training."""
    epochs = max(EPOCHS[n] if leg in ("leg1", "leg2") else BENCH_EPOCHS for leg, _, n, _ in cells)
    return sum(cell_bytes(c) for c in cells) + epochs * EPOCH_PAIR_BYTES


def v2_need() -> dict[str, float]:
    """{spec: bytes it leaves on /data} for every v2 fine-tuning spec _v2_specs emits. The
    v2 extraction's sizing (experiments/EVAL/extraction_v2_sizing.py) counts the same total,
    so the two plans are checked against one /data budget."""
    need = {f"job-ft-v2-{kind}-{rule}-{suffix}{p}-raunav.yaml": spec_bytes(_part_cells(cells_of(s), kind, part))
            for rule in V2_RULES
            for kind, cells_of in (("legs", cells_legs), ("bench", cells_bench_v2ckpt))
            for suffix, s in v2_groups() for p, part in v2_parts(kind, suffix)}
    # The from-scratch reference is already running (ledger ft-v2-legs-scratch), so the df
    # the budget is checked against may already hold part of its output: counting it in
    # full is an upper bound, conservative by at most its 2.6 GB.
    need["job-ft-v2-legs-scratch-raunav.yaml"] = spec_bytes(
        [c for c in cells_legs(INITS_LATER[SCRATCH_REF]) if c[0] == "leg1"])
    return need


# The grid is tier 1 alone since 2026-10-09 (tiers 2-3 cut before they started), so the
# freeze is the whole grid and each read-out is emitted once, over every cell.
V2_READOUT_SCOPES = ("",)


def v2_expected_cells() -> dict:
    """Every v2 cell the generator emits, "init/N<N>/s<S>" under "<rule>/<leg>": the lists
    the read-outs check they read in full (--expect-cells)."""
    out = {}
    for rule in V2_RULES:
        for kind, cells_of in (("legs", cells_legs), ("bench", cells_bench_v2ckpt)):
            for suffix, s in v2_groups():
                for leg, n, N, sd in cells_of(s):
                    out.setdefault(f"{rule}/{leg}", []).append(f"{n}/N{N}/s{sd}")
    out["scratch/leg1"] = [f"{SCRATCH_REF}/N{N}/s{sd}" for sd in INITS_LATER[SCRATCH_REF][0][3] for N in SIZES]
    return {k: sorted(v) for k, v in sorted(out.items())}


def _mtx_launch():
    """scripts/build_mtx_launch.py, loaded by path: the v2 grid's reserve and runtime pins."""
    spec = importlib.util.spec_from_file_location("build_mtx_launch", ROOT / "scripts" / "build_mtx_launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _v2_off_nodes() -> tuple:
    """Every node a v2 fine-tuning job stays off: this generator's lists and the v2 grid's."""
    return tuple(dict.fromkeys(BAD_NODES + LOST_GPU_NODES + _mtx_launch().V2_BAD_NODES + V2_FAULT_NODES))


def v2_grid_reserve_gb() -> float:
    """GB of /data the v2 pretraining grid can take at its peak (scripts/build_mtx_launch.py
    V2_GRID_RESERVE_GIB): held back from the headroom until v2 pretraining has finished."""
    return _mtx_launch().V2_GRID_RESERVE_GIB * 2**30 / 1e9


def v2_extraction_gb() -> float:
    """GB the v2 extraction writes: since the scope of 2026-10-09, the downstream linear
    probes' features (scripts/build_linprobe_jobs.py planned_bytes). It shares /data with
    these specs, so it is held back from their headroom until the extraction has finished
    (--v2-extraction-done)."""
    spec = importlib.util.spec_from_file_location("build_linprobe_jobs", ROOT / "scripts" / "build_linprobe_jobs.py")
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)
    return bl.planned_bytes() / 1e9


def kin_full_spec(pin: str) -> tuple:
    """The kinematic-only run (l188kin-s1) on the full top training set the way the 27 paper runs were fine-tuned there
    (PI 2026-11-15): bench_v2ckpt's script and recipe (ParT's 20 epochs, 1e-4, head x50, rotating validation stream,
    best70 checkpoint), top only, the full set only, its kinematic-input data config, under best70_kin. The training
    code is byte-identical to the 27's tag (mtx-s1.98); only the config differs, by design."""
    n, k = "l188kin-s1", 188          # not in the v2 grid file (a reference run); its head has the 188 classes
    s = [(n, f"/workspace/ckpt/{n}.pt", k, [1])]
    name = "ft-v2-bench-best70-kinfull-raunav"
    text = _part_script(_fill(bench_v2ckpt(s, name, "best70"), pin, inits=s), "bench", "top", name)
    text = _derive(text, [('top) echo "configs/finetune/TopReference.yaml";;',
                           'top) echo "configs/finetune/TopReference_kin.yaml";;', 1),
                          (f'top) echo "{" ".join(map(str, BENCH_SIZES["top"]))}";;',
                           f'top) echo "{BENCH_SIZES["top"][-1]}";;', 1),
                          (f"ROOT_OUT={V2_ROOT}/best70\n", f"ROOT_OUT={V2_ROOT}/best70_kin\n", 1),
                          ('[ "$p" -lt 85 ]', '[ "$p" -le 90 ]', 1)], name)     # the finishing line (storage_line)
    gpu = dict(gpu=True, cpu="4", memory="88Gi", shm="8Gi", backoff=1, pin=pin,
               gpus=_mtx_launch().V2_ANY_GPU, exclude_hosts=_v2_off_nodes())
    h = ("  # GENERATED by scripts/build_ft_jobs.py --kin-full -- do not hand-edit. Regenerate.\n"
         "  # The kinematic-only run on the full top set, as the 27 paper runs (PI 2026-11-15). Root "
         f"{V2_ROOT}/best70_kin.\n")
    return name, job(name, text, **_retry_kw(name, gpu), header=h + _retry_note(name))


# The self-supervised model (configs/arms/v2_ssl_runs.txt; LEDGER 2026-12-18 ~22:0x, 1) on the full top and quark/gluon
# sets exactly as the 27 paper runs were fine-tuned there: bench_v2ckpt's script and recipe (ParT's 20 epochs, 1e-4, head
# x50, constant, rotating validation stream, best70 checkpoint; no rate search), as kin_full_spec. The init is
# self-supervised, so the BASELINE RECIPES apply (_refs_subs "mpm"): the converted checkpoint (mpm_init.py), the 39
# tensors pretraining never trained at the head rate (NMULT check), the load log requiring exactly those 39 fresh.
# Init names mpmcfm-s<k> for the flow-matching runs (mpm-v2-s<k> for an mpm- run, not v1's head-only mpm-s1,
# MPM_HEAD_ONLY); one job per run and data set; root best70_ssl (build_ft_budget_jobs.SSL_FULL_ROOT; read by
# budget_metrics.py --expect-ssl); storage line 90. Before training, each cell loads the converted trunk into its network
# as weaver will (smoke_checks.py fresh-check, SSL_FRESH_CHECK; user 20 Dec) and stops unless it is whole.
V2_SSL_RUNS = ROOT / "configs" / "arms" / "v2_ssl_runs.txt"
V2_SSL_FULL_ROOT = f"{V2_ROOT}/best70_ssl"


def v2_ssl_inits() -> list:
    """[(init name, run directory)]: mtx-mpmcfm-s<k> -> ("mpmcfm-s<k>", /data/results/mtx_v2/mtx-mpmcfm-s<k>); an mpm-
    run would be mpm-v2-s<k>."""
    runs = [l.strip() for l in V2_SSL_RUNS.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return [(r.removeprefix("mtx-").replace("mpm-", "mpm-v2-", 1), f"{MTX_V2}/{r}") for r in runs]


SSL_FRESH_CHECK = (
    'LOAD=(--load-model-weights ${ckpt} --exclude-model-weights "mod\\.fc\\..*")\n',
    'LOAD=(--load-model-weights ${ckpt} --exclude-model-weights "mod\\.fc\\..*")\n'
    '                    python3 experiments/FT/smoke_checks.py fresh-check --src /workspace/ckpt/${name}.src.pt --trunk ${ckpt} \\\n'
    '                      --network experiments/MTX/ParT_sophon_arch_mtx.py --data-config ${CFG} --num-classes 2 \\\n'
    f'                      --fresh-prefix {" ".join(MPM_FRESH)} --expect-fresh {MPM_N_FRESH} --out ${{OUT}}/fresh_check.json || exit ${{HALT}}\n',
    1)


# mpm_init.py writes its own record over <init>.pt.json, so the cell copies the resolved start from <init>.src.pt.json, as the
# fixed-size cells keep both
SSL_START = ("cp /workspace/ckpt/${name}.pt.json ${OUT}/init_checkpoint.json\n",
             "cp /workspace/ckpt/${name}.src.pt.json ${OUT}/init_checkpoint.json; cp /workspace/ckpt/${name}.pt.json ${OUT}/mpm_init.json\n", 1)


def ssl_full_specs(pin: str) -> dict:
    """{job name: spec} of the self-supervised full-set cells: per run, top (1.2e6) and quark/gluon (1.6e6, + Herwig)."""
    gpu = dict(gpu=True, cpu="4", memory="88Gi", shm="8Gi", backoff=1, pin=pin,
               gpus=_mtx_launch().V2_ANY_GPU, exclude_hosts=_v2_off_nodes())
    out = {}
    for n, _run in v2_ssl_inits():
        s = [(n, f"/workspace/ckpt/{n}.pt", 0, [1])]
        assert _baseline(n) == "mpm", n
        for d in BENCH_SETS:
            name = f"ft-v2-bench-best70ssl-{n}-{d}-raunav"
            case = f"{d})".ljust(5) + "echo "          # sizes_for's column: 'top) echo', 'qg)  echo'
            text = _part_script(_fill(bench_v2ckpt(s, name, "best70"), pin, inits=s), "bench", d, name)
            text = _derive(text, [(f'{case}"{" ".join(map(str, BENCH_SIZES[d]))}";;', f'{case}"{BENCH_SIZES[d][-1]}";;', 1),
                                  (f"ROOT_OUT={V2_ROOT}/best70\n", f"ROOT_OUT={V2_SSL_FULL_ROOT}\n", 1),
                                  ('[ "$p" -lt 85 ]', '[ "$p" -le 90 ]', 1), SSL_FRESH_CHECK, SSL_START], name)
            h = ("  # GENERATED by scripts/build_ft_jobs.py --ssl-full -- do not hand-edit. Regenerate.\n"
                 f"  # The self-supervised run {n} on the full {d} set, as the 27 paper runs (LEDGER 2026-12-18). Root "
                 f"{V2_SSL_FULL_ROOT}.\n")
            out[name] = _mtx_launch().pin_runtime(job(name, text, **_retry_kw(name, gpu), header=h + _retry_note(name)))
    return out


def _v2_specs(pin: str, subsets: bool, finetune: bool, headroom_gb: float | None = None,
              only: list | None = None, v2_pretraining_done: bool = False,
              v2_extraction_done: bool = False) -> dict:
    # Unlike the extraction, fine-tuning does not wait on A14's BatchNorm readout
    # (experiments/DIAG/head_bn_diag.py): the BatchNorm-recomputed variant is for frozen
    # readouts only, since fine-tuning re-estimates BatchNorm statistics on its own data.
    h = "  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n  #\n"
    gpu = dict(gpu=True, cpu="4", memory="88Gi", shm="8Gi", backoff=1, pin=pin,
               exclude_hosts=BAD_NODES + LOST_GPU_NODES)
    # The fine-tuning of each run trains on any GPU the v2 pretraining may use (PI,
    # 2026-10-21 and 2026-10-24; build_mtx_launch.V2_ANY_GPU), off every node the v2 jobs
    # exclude. Each cell records its GPU. The from-scratch reference keeps its spec.
    any_gpu = {**gpu, "gpus": _mtx_launch().V2_ANY_GPU, "exclude_hosts": _v2_off_nodes()}
    specs = {}
    if subsets:
        name = "ft-subsets-jc2-v2-raunav"
        specs[f"job-{name}.yaml"] = job(
            name, _fill(SUBSETS_JC2_V2 if V2_SUBSETS_RAN else _SUBSETS_JC2_V2_FIXED, pin),
            **_retry_kw(name, dict(
                gpu=False, cpu="4", memory="48Gi", shm="4Gi", backoff=1, pin=pin)),
            header=h + RETRY_NOTE_POLICY
            + "  # v2 JetClass-II fine-tuning subsets (audit must-fix 7): 1e3..1e6 jets and a\n"
              f"  # {V2_VAL_JETS:,}-jet validation set, from the fine-tuning held-out files only.\n"
              "  # CPU, ~5 GB written. Then the sha256 record of these and of the reused subsets.\n")
    if not finetune:
        return specs
    if not (ROOT / V2_SHA_TABLE).exists():
        raise SystemExit(f"FATAL: {V2_SHA_TABLE} is not in the tree: copy it from "
                         f"{V2_SUBSETS}/ft_v2_subsets_sha256.json after the staging job")
    need = v2_need()
    assert set(V2_SPLIT_RUNS) <= {s for s, _ in v2_groups()}, V2_SPLIT_RUNS
    for rule in V2_RULES:
        for kind, cells_of, script in (("legs", cells_legs, legs_v2),
                                       ("bench", cells_bench_v2ckpt, bench_v2ckpt)):
            for suffix, s in v2_groups():
              for p, part in v2_parts(kind, suffix):
                name = f"ft-v2-{kind}-{rule}-{suffix}{p}-raunav"
                cells = _part_cells(cells_of(s), kind, part)
                what = ("JetClass-II on the held-out subsets (fixed-sample validation) and\n"
                        "  # JetClass, wave 3's recipe" if kind == "legs" else
                        "top and quark/gluon (with Herwig) at bench v2's\n"
                        "  # recipe; the full training set also scored at its last epoch")
                specs[f"job-{name}.yaml"] = job(
                    name, _part_script(_fill(script(s, name, rule), pin, inits=s), kind, part, name),
                    **_retry_kw(name, {**any_gpu, "gpus": V2_SPLIT_GPUS} if suffix in V2_SPLIT_RUNS
                                else any_gpu),
                    header=h + _retry_note(name)
                    + f"  # v2 FINE-TUNING ({kind}), pretrained checkpoint rule {rule}: {what}.\n"
                    + (f"  # This job: {'training size N=' if kind == 'legs' else 'data set '}{part} only "
                       "(V2_SPLIT_RUNS).\n" if part is not None else "")
                    + "  # DO NOT APPLY before these v2 checkpoints exist.\n"
                      f"  # inits: {' '.join(n for n, *_ in s)}\n"
                      f"  # {len(cells)} fine-tunes, ~{math.fsum(cost_h(c) for c in cells):.0f} GPU-h. "
                      f"Root {V2_ROOT}/{rule}.\n")
    ref = INITS_LATER[SCRATCH_REF]
    name = "ft-v2-legs-scratch-raunav"
    specs[f"job-{name}.yaml"] = job(
        name, _fill(legs_v2(ref, name, None), PIN_V2_SCRATCH, inits=ref),
        **_retry_kw(name, {**gpu, "pin": PIN_V2_SCRATCH}),
        header=h + _retry_note(name)
        + "  # v2 FROM-SCRATCH REFERENCE on the held-out JetClass-II subsets: ParT's own\n"
          "  # from-scratch recipe (BASELINE RECIPES), three fine-tuning seeds on the one\n"
          "  # subset per size, leg 1 only; loads no pretrained checkpoint.\n"
          f"  # 12 fine-tunes, ~12 GPU-h. Root {V2_ROOT}/scratch.\n")
    assert set(need) == {n for n in specs if n != "job-ft-subsets-jc2-v2-raunav.yaml"}
    # THE STORAGE BUDGET: refuse to emit what does not fit. The decision to make room
    # is the PI's; headroom_gb is the space below the 85% line, from df in a pod, less
    # what v2 pretraining may still take until --v2-pretraining-done, and less the v2
    # extraction until --v2-extraction-done: one budget for both plans, whose own
    # check (scripts/build_extract_jobs.py v2_plan_fits) counts these specs in turn.
    picked = [n for n in specs if not only or any(k in n for k in only)]
    total, every = sum(need[n] for n in picked), sum(need.values())
    reserve = 0.0 if v2_pretraining_done else v2_grid_reserve_gb()
    extraction = 0.0 if v2_extraction_done else v2_extraction_gb()
    print(f"v2 storage: {len(picked)} specs need {total / 1e9:.1f} GB (all {len(specs)}: "
          f"{every / 1e9:.1f} GB); headroom to the 85% line {headroom_gb} GB, "
          f"{reserve:.1f} GB of it held for v2 pretraining and {extraction:.1f} GB for the v2 extraction")
    if headroom_gb is None or total > (headroom_gb - reserve - extraction) * 1e9:
        raise SystemExit(f"FATAL: storage budget: {len(picked)} v2 specs need {total / 1e9:.1f} GB "
                         f"against {headroom_gb} GB below the 85% line (--headroom-gb, from df in a "
                         f"pod) less {reserve:.1f} GB held for v2 pretraining (--v2-pretraining-done "
                         f"releases it) and {extraction:.1f} GB for the v2 extraction (--v2-extraction-done "
                         f"releases it); all {len(specs)} need {every / 1e9:.1f} GB. Making room is the PI's call.")
    return {n: specs[n] for n in picked}


# ===================================================================== v2 read-outs
# THE READ-OUTS OF THE v2 FINE-TUNING, derived from the one that ran,
# job-ft-scratch-v2-leg1-metrics-raunav.yaml (written by hand; ledger
# ft-v2-scratch-leg1-metrics, complete 2026-10-03): v2_readout(None, "leg1", ...)
# reproduces it, and tests/test_ft_v2_readout_specs.py states each difference. One
# spec per rule in V2_RULES (A14: fine-tuning starts from the primary and the weight
# average only) and per leg:
#   leg1   JetClass-II, best-validation epoch (A6), beside the v2 from-scratch reference
#   leg2   JetClass, best-validation epoch, macro AUC from pred.root, beside v1's
#          from-scratch cells, whose subsets v2 kept (--ref-init checks each against
#          the sha256 record)
#   bench  top tagging and quark/gluon at every size, best-validation epoch, beside
#          v1's from-scratch cells, and the Herwig quark/gluon; then the full training
#          set at its last epoch, A6's rule for C2, C3 and S5 (v1's from-scratch cells
#          kept no last epoch, so those two tables have no reference row)
# Each fails unless every cell the generator emitted for its rule is read
# (--expect-cells) and every reference cell is DONE, and the scripts refuse a cell
# trained to a NaN loss (diverged()). The JSONs are copied to
# experiments/FIGS/data/v2/{finetune,benchmarks}/<rule>[_t12]_<file> (make_tables.py's v2 layout). They
# write ~10 MB to /data in all, so neither the storage budget nor space_ok applies.
# mtx-s2.10: the 27 paper runs' expected cells (82998f2); mtx-s2.12: eval_arm's tie for a jet
# whose two probabilities round to 0, which stopped the JetClass read-out of the finished runs;
# mtx-s2.19: the final read-outs (2026-10-29), which wait in the pod for the last cells
# (_wait_done), read the V100 references, and run the leg1_metrics.py of leg1_188's tag
PIN_V2_READOUT = "mtx-s2.19"   # NOT YET TAGGED (mtx-s2.18 is the 188-class linear probes' tag)
EVAL_ARM_TIE = {"experiments/EVAL/eval_arm.py": "scores the tie"}
V2_READOUT_LEGS = ("leg1", "leg2", "bench")
# where each read-out's JSONs are committed: make_tables.py's v2 layout (experiments/FIGS/data/v2/)
V2_READOUT_COPY = {"leg1": "finetune", "leg2": "finetune", "bench": "benchmarks"}
V2_READOUT_FILES = {"leg1": ("leg1_metrics.json",), "leg2": ("leg2_metrics.json",),
                    "bench": ("bench_metrics.json", "bench_metrics_herwig.json",
                              "bench_metrics_last.json", "bench_metrics_herwig_last.json")}
# What the read-outs' tag must carry: each script's NaN guard, the full-set-only
# last-epoch read, and the two records the read-outs check against.
V2_READOUT_NEEDED = {**EVAL_ARM_TIE, "experiments/FT/leg1_metrics.py": "def diverged",
                     "experiments/FT/leg2_metrics.py": "def diverged",
                     "experiments/FT/bench_metrics.py": "--sizes",
                     V2_EXPECTED: '"best70/leg_qg"',
                     V2_SHA_TABLE: '"files"'}
_LEG1_SUMMARY = r'''
          echo "=== summary ==="
          python3 -c "
          import json
          d=json.load(open('${OUT}/leg1_metrics.json'))
          for init,per in sorted(d['summary'].items()):
              for N,s in sorted(per.items()):
                  sd=s['accuracy_sd']
                  print(f\"{init:16} {N:10} acc={s['accuracy_mean']:.5f}\" +
                        (f\" +-{sd:.5f}\" if sd is not None else '') +
                        f\" macroAUC={s['macro_auc_mean']:.5f} n={s['n_seeds']}\")
          "
'''


def _brace(xs) -> str:
    return "{" + ",".join(map(str, xs)) + "}"


def _braces(base: str, cells) -> list[str]:
    """Bash brace patterns that name exactly `cells` ("init/N<N>/s<S>") under base: one per
    group of inits sharing their sizes and seeds (each init's cells must be all of them)."""
    per = {}
    for c in cells:
        i, n, s = c.split("/")
        per.setdefault(i, set()).add((int(n[1:]), int(s[1:])))
    groups = {}
    for i, ns in per.items():
        sizes, seeds = sorted({n for n, _ in ns}), sorted({s for _, s in ns})
        assert ns == {(n, s) for n in sizes for s in seeds}, f"{i}: not every size x seed"
        groups.setdefault((tuple(sizes), tuple(seeds)), []).append(i)
    b = lambda xs: str(xs[0]) if len(xs) == 1 else _brace(xs)    # bash leaves {x} unexpanded
    return [f"{base}/{b(i)}/N{b(n)}/s{b(s)}" for (n, s), i in groups.items()]


# WAITING IN THE POD (plan 2026-10-29, A9). We cannot create Roles, so no job in the cluster
# can create another, and the laptop loops are retired: a read-out is applied with (or
# before) the fine-tuning it reads and polls the cells' DONE markers itself.
WAIT_POLL_S = 1800
WAIT_LIMIT_S = 6 * 86400


def _wait_done(patterns: list[str], what: str) -> str:
    """Bash that returns once every cell the brace patterns name has DONE; after WAIT_LIMIT_S
    it exits ${HALT}, which fails the Job at once."""
    return (f"          # WAIT IN THE POD until every {what} cell is DONE: poll every {WAIT_POLL_S // 60} min,\n"
            f"          # and after {WAIT_LIMIT_S // 86400} days exit ${{HALT}}, which fails the Job at once.\n"
            "          waited=0\n"
            "          while :; do\n"
            "            left=0\n"
            f"            for w in {' '.join(patterns)}; do\n"
            '              [ -f "${w}/DONE" ] || left=$((left+1))\n'
            "            done\n"
            '            [ "${left}" -eq 0 ] && break\n'
            f'            [ "${{waited}}" -lt {WAIT_LIMIT_S} ] || {{ echo "FATAL: ${{left}} {what} cells not DONE after '
            f'{WAIT_LIMIT_S // 86400} days"; exit ${{HALT}}; }}\n'
            '            echo "$(date -u +%FT%TZ) waiting for ${left} cells"\n'
            f"            sleep {WAIT_POLL_S}; waited=$((waited+{WAIT_POLL_S}))\n"
            "          done\n\n")


def _v2_wait(rule: str, leg: str) -> list[str]:
    """The brace patterns of every cell the generator emitted for this rule and leg."""
    exp = v2_expected_cells()
    trees = [f"leg_{d}" for d in BENCH_SETS] if leg == "bench" else [leg]
    return [p for t in trees for p in _braces(f"{V2_ROOT}/{rule}/{t}", exp[f"{rule}/{t}"])]


def _readout_preamble(out: str, target: str) -> str:
    """A read-out's first lines: refuse an existing output, then clone the tag."""
    return ("          set -euo pipefail\n"
            f"          HALT={EXIT_HALT}   # the pod failure policy fails the Job at once on this code\n"
            f"          OUT={out}\n"
            f'          [ ! -e "{target}" ] || {{ echo "FATAL: {target} exists; use a new output directory"; '
            "exit ${HALT}; }\n"
            f"          pip install --no-cache-dir -q {_mtx_launch().V2_PYARROW}\n"
            '          git clone --depth 1 --branch "${REPO_REF}" \\\n'
            "            https://github.com/raunavm/transferlearningsophon.git \\\n"
            "            /workspace/transferlearningsophon\n"
            "          cd /workspace/transferlearningsophon\n"
            "          git rev-parse HEAD\n"
            "          export PYTHONUNBUFFERED=1\n\n")


# THE FROM-SCRATCH REFERENCES AGAIN, ON V100 (PI, 2026-10-27). All 48 reference cells (three
# seeds x four sizes on JetClass-II, JetClass, top and q/g) trained on RTX 3090s, 17 of them on
# ry-gpu-04/09, the nodes later excluded for a GPU fault; every pretrained fine-tune ran on a
# V100. Each reference job runs again from the spec that ran (its record, on disk), with only
# its name, ROOT_OUT (one directory per job, under V2_REF_ROOT) and GPU changed, and JetClass's
# job without its leg 1 (wave 3's first-grid JetClass-II, not a reference here). Its pin stays
# the one it ran at, so the code is the code that made the cells it replaces; the old cells stay.
V2_REF_ROOT = f"{V2_ROOT}/ref_v100"
V2_REF_GPU = "Tesla-V100-SXM2-32GB"
V2_REF_SRC = {"jc2": ("job-ft-v2-legs-scratch-raunav.yaml", f"{V2_ROOT}/scratch"),
              "jc1": ("job-ft-legs-baseline-scratch-v2-raunav.yaml", W3_ROOT),
              "bench": ("job-ft-legs-bench-baseline-scratch-v2-raunav.yaml", BENCH_V2_ROOT)}
_LEG_MARK = "          # ---------------------------------------------------------------- leg "


def v2_ref_v100_specs() -> dict:
    out = {}
    for part, (src, root) in V2_REF_SRC.items():
        text = (OUT_DIR / src).read_text()
        old = re.search(r"^metadata:\n(?:[ \t]+.*\n)*?[ \t]+name: *(\S+)", text, re.M).group(1)
        name = f"ft-v2-ref-v100-{part}-raunav"
        if part == "jc1":
            a, b = text.index(_LEG_MARK + "1\n"), text.index(_LEG_MARK + "2\n")
            loop = "              for N in 1000 10000 100000 1000000; do\n"
            if text[a:b].count(loop) != 1:
                raise SystemExit(f"FATAL: {src}: leg 1 has {text[a:b].count(loop)} size loops")
            text = text[:a] + text[a:b].replace(loop, "              for N in ; do   # leg 1 is not rerun\n") + text[b:]
        out[f"job-{name}.yaml"] = _derive(text, [
            (old, name, 2),
            (f"ROOT_OUT={root}\n", f"ROOT_OUT={V2_REF_ROOT}/{part}\n", 1),
            ('values: ["NVIDIA-GeForce-RTX-3090"]', f'values: ["{V2_REF_GPU}"]', 1),
            ('value: "NVIDIA-GeForce-RTX-3090"', f'value: "{V2_REF_GPU}"', 1),
            ("  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n",
             "  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n"
             f"  # FROM-SCRATCH REFERENCE ON V100 (V2_REF_SRC): {src} as it ran, but its name,\n"
             f"  # ROOT_OUT ({root} -> {V2_REF_ROOT}/{part}) and GPU (RTX 3090 -> V100)"
             + (", without its leg 1" if part == "jc1" else "") + ".\n", 1)], f"reference {part}")
    return out


def _v2_refs(leg: str, v100: bool) -> list:
    """(reference init directory, its sizes) the read-out of leg reads beside the rule's cells."""
    if leg == "bench":
        base = {d: f"{V2_REF_ROOT}/bench/leg_{d}" if v100 else f"{BENCH_V2_ROOT}/leg_{d}" for d in BENCH_SETS}
        return [(f"{base[d]}/{SCRATCH_REF}", BENCH_SIZES[d]) for d in BENCH_SETS]
    if leg == "leg1":
        return [(f"{V2_REF_ROOT}/jc2/leg1/{SCRATCH_REF}" if v100 else f"{V2_ROOT}/scratch/leg1/{SCRATCH_REF}", SIZES)]
    return [(f"{V2_REF_ROOT}/jc1/leg2/{SCRATCH_REF}" if v100 else f"{W3_ROOT}/leg2/{SCRATCH_REF}", SIZES)]


def _v2_readout_script(rule: str | None, leg: str, scope: str = "", v100_refs: bool = True,
                       wait: list | None = None) -> str:
    """One read-out's script (see above); rule None is the from-scratch reference's leg 1;
    scope "t12" expects the cells of tiers 1-2 only (V2_FREEZE_TIERS), "" those of every tier;
    wait, brace patterns of cells it waits for in the pod (_wait_done) before reading."""
    prefix = rule or "scratch"
    expect = f"--expect-cells {V2_EXPECTED}:{prefix}{'@' + scope if scope else ''}"
    sha = f"--sha-table {V2_SHA_TABLE}"
    # bench writes four tables into a directory of the attempt, moved into place whole
    target = "${OUT}" if leg == "bench" else f"${{OUT}}/{V2_READOUT_FILES[leg][0]}"
    text = _readout_preamble(f"{V2_ROOT}/{prefix}{'_' + scope if scope else ''}_{leg}_metrics", target)
    if wait:
        text += _wait_done(wait, "expected")
    if leg == "bench":
        text += (f"          ROOT={V2_ROOT}/{rule}\n"
                 f"          for d in {' '.join(f'leg_{d}' for d in BENCH_SETS)}; do\n"
                 '            [ -d "${ROOT}/${d}" ] || { echo "FATAL: no ${ROOT}/${d}"; exit ${HALT}; }\n'
                 "          done\n"
                 f"          n=$(find {' '.join(f'${{ROOT}}/leg_{d}' for d in BENCH_SETS)} -name DONE | wc -l)\n"
                 '          echo "complete benchmark cells: ${n}"\n')
    else:
        text += (f"          ROOT={V2_ROOT}/{prefix}/{leg}\n"
                 '          [ -d "${ROOT}" ] || { echo "FATAL: no ${ROOT}"; exit ${HALT}; }\n'
                 "          n=$(find ${ROOT} -name DONE | wc -l)\n"
                 f'          echo "complete {leg} cells: ${{n}}"\n')
    # The from-scratch reference: (init directory, its sizes) per tree read.
    refs = [] if rule is None else _v2_refs(leg, v100_refs)
    if refs:
        seeds = _brace(INITS_LATER[SCRATCH_REF][0][3])
        text += ("          # The from-scratch reference is read beside the rule's cells, and\n"
                 "          # --expect-cells covers the rule's cells only: every reference cell must be DONE.\n"
                 "          missing=0\n"
                 f"          for c in {' '.join(f'{d}/N{_brace(n)}/s{seeds}' for d, n in refs)}; do\n"
                 '            [ -f "${c}/DONE" ] || { echo "MISSING reference cell ${c}"; missing=$((missing+1)); }\n'
                 "          done\n"
                 '          [ "${missing}" -eq 0 ] || { echo "FATAL: ${missing} reference cells not DONE"; exit ${HALT}; }\n')
    if leg == "leg1":
        roots = " ".join(["${ROOT}"] + [d.rsplit("/", 1)[0] for d, _ in refs])
        return text + ("\n          mkdir -p ${OUT}\n"
                       "          python3 experiments/FT/leg1_metrics.py \\\n"
                       f"            --root {roots} \\\n"
                       "            --out ${OUT} \\\n"
                       f"            --auc-stride {LEG1_AUC_STRIDE} \\\n"
                       f"            {expect}\n" + _LEG1_SUMMARY)
    if leg == "leg2":
        return text + (
            "          # A cell with a log but no DONE stops the job rather than being read half-written.\n"
            "          open=0\n"
            '          for f in $(find ${ROOT} -name predict.log -not -path "*.partial.*"); do\n'
            '            [ -f "$(dirname ${f})/DONE" ] || { echo "NOT DONE: $(dirname ${f})"; open=$((open+1)); }\n'
            "          done\n"
            '          [ "${open}" -eq 0 ] || { echo "FATAL: ${open} cells have a log but no DONE"; exit ${HALT}; }\n'
            "\n          mkdir -p ${OUT}\n"
            "          python3 experiments/FT/leg2_metrics.py \\\n"
            "            --root ${ROOT} \\\n"
            "            --out ${OUT} \\\n"
            f"            --macro-auc --auc-stride {LEG1_AUC_STRIDE} \\\n"
            f"            --ref-init {refs[0][0]} {sha} \\\n"
            f"            {expect}\n"
            "          ls -la ${OUT}\n")
    run = "          python3 experiments/FT/bench_metrics.py --root ${ROOT} --out ${TMP} " + expect
    nmax = " ".join(str(BENCH_SIZES[d][-1]) for d in BENCH_SETS)
    return text + (
        "\n          # Written into a directory of this attempt and moved into place whole: an\n"
        "          # attempt that dies part-way leaves no partial ${OUT} for the next one to refuse.\n"
        "          TMP=${OUT}.staging.$(date -u +%s)\n"
        "          mkdir -p ${TMP}\n"
        "          # The best-validation epoch at every size (A6), beside v1's from-scratch cells.\n"
        f"{run} \\\n            {' '.join(f'--ref-init {d}' for d, _ in refs)} {sha}\n"
        f"{run} --herwig \\\n            --ref-init {refs[1][0]} {sha}\n"
        "          # The full training set at its last epoch, A6's rule for C2, C3 and S5.\n"
        f"{run} \\\n            --features-dir features_last --sizes {nmax}\n"
        f"{run} --herwig \\\n            --features-dir features_last --sizes {nmax}\n"
        "          mv ${TMP} ${OUT}\n"
        "          ls -la ${OUT}\n")


def v2_readout(rule: str | None, leg: str, pin: str, scope: str = "", v100_refs: bool = True,
               wait: list | None = None) -> tuple[str, str]:
    """(file name, spec) of one v2 read-out (_readout_spec); wait as _v2_readout_script's."""
    prefix = rule or "scratch"
    tag = prefix + (f"_{scope}" if scope else "")
    name = f"ft-v2-{prefix}{'-' + scope if scope else ''}-{leg}-metrics-raunav"
    what = {"leg1": "leg 1 (JetClass-II), experiments/FT/leg1_metrics.py",
            "leg2": "leg 2 (JetClass), experiments/FT/leg2_metrics.py --macro-auc",
            "bench": "top tagging and quark/gluon (Pythia and Herwig), experiments/FT/bench_metrics.py:\n"
                     "  # the best-validation epoch at every size, and the full training set at its last epoch"}[leg]
    header = ("  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n  #\n"
              + RETRY_NOTE_POLICY
              + f"  # v2 READ-OUT, {f'pretrained checkpoint rule {rule}' if rule else 'the from-scratch reference'}: "
              f"{what}.\n"
              f"  # Fails unless every cell {V2_EXPECTED} lists under {prefix}{'@' + scope if scope else ''}/ is read"
              + (" (tiers 1-2, the analysis freeze).\n" if scope else ".\n")
              + ("  # It WAITS IN THE POD until every cell it reads is DONE (_wait_done), so it may be\n"
                 "  # applied while the last fine-tunes run. CPU.\n" if wait else
                 "  # DO NOT APPLY before the v2 fine-tuning it reads has finished. CPU.\n")
              + f"  # Output {V2_ROOT}/{tag}_{leg}_metrics; copy each JSON to\n"
              + "".join(f"  #   experiments/FIGS/data/v2/{V2_READOUT_COPY[leg]}/{tag}_{f}\n"
                        for f in V2_READOUT_FILES[leg]))
    memory, cpu = ("16Gi", "4") if leg == "bench" else ("32Gi", "8")
    return f"job-{name}.yaml", _readout_spec(name, _v2_readout_script(rule, leg, scope, v100_refs, wait),
                                             pin, header, memory, cpu)


def _readout_spec(name: str, script: str, pin: str, header: str, memory: str, cpu: str) -> str:
    """A read-out's spec: job()'s CPU pod on /data alone, the image by digest as in the v2
    grid, and the plain pod failure policy (no cells to resume)."""
    text = job(name, script, gpu=False, cpu=cpu, memory=memory, shm="1Gi",
               backoff=1, pin=pin, header=header, failure_policy=POD_FAILURE_POLICY)
    return _derive(text, [
        (f"        image: {IMAGE}\n", f"        image: {_mtx_launch().V2_IMAGE}\n", 1),
        ('ephemeral-storage: "20Gi"', 'ephemeral-storage: "10Gi"', 2),
        ("        - { name: jc2,  mountPath: /jc2, readOnly: true }\n", "", 1),
        ("        - { name: dshm, mountPath: /dev/shm }\n", "", 1),
        ("      - name: jc2\n        persistentVolumeClaim:\n          claimName: tn-pvc-base-jetclass2\n"
         "          readOnly: true\n", "", 1),
        ('      - name: dshm\n        emptyDir: { medium: Memory, sizeLimit: "1Gi" }\n', "", 1),
    ], f"v2 read-out {name}")


# A READ-OUT OF THE RUNS FINISHED SO FAR (2026-10-27). The read-outs above refuse to start
# before every expected cell is DONE, so they would first run when the last run's fine-tuning
# ends. This one reads the 18 runs fine-tuned before the split (every paper run not in
# V2_SPLIT_RUNS) with the same scripts and options, restricted to their init directories
# (--inits) and checked against their own expected cells, so the read-outs and the tables
# built on them are exercised two days early. Its own output directories (best70_done18_*);
# the read-outs above are unchanged.
V2_TRIAL = "done18"
V2_TRIAL_EXPECTED = "experiments/FT/data/ft_v2_expected_cells_done18.json"
# per leg, as each ran: mtx-s2.11 the metric scripts' --inits; leg 2 stopped there on a 0/0
# (ledger ft-v2-best70-done18-metrics) and ran again at mtx-s2.12, which has eval_arm's tie
PIN_V2_TRIAL = {"leg1": "mtx-s2.11", "leg2": "mtx-s2.12", "bench": "mtx-s2.11"}
V2_TRIAL_NEEDED = {**{f"experiments/FT/{s}_metrics.py": '"--inits"' for s in ("leg1", "leg2", "bench")},
                   V2_TRIAL_EXPECTED: '"best70/leg_qg"', V2_SHA_TABLE: '"files"'}


def v2_trial_inits() -> list[str]:
    return [s for s, _ in v2_groups() if s not in V2_SPLIT_RUNS]


def v2_trial_expected_cells() -> dict:
    keep = set(v2_trial_inits())
    return {k: [c for c in v if c.split("/")[0] in keep] for k, v in v2_expected_cells().items()
            if k.startswith(f"{V2_RULES[0]}/")}


def v2_trial_readout(leg: str, pin: str) -> tuple[str, str]:
    """(file name, spec) of the read-out of the finished runs: the final read-out of this
    leg, by asserted substitution, reading only v2_trial_inits() (and, on leg 1, the
    from-scratch reference beside them, which it reads through --root)."""
    rule = V2_RULES[0]
    # the references it read when it ran: the RTX 3090 cells (V2_REF_SRC)
    name, text = v2_readout(rule, leg, pin, v100_refs=False)
    inits = v2_trial_inits() + ([SCRATCH_REF] if leg == "leg1" else [])
    expect = f"--expect-cells {V2_EXPECTED}:{rule}"
    n_runs = {"leg1": 1, "leg2": 1, "bench": 4}[leg]
    subs = [(f"ft-v2-{rule}-{leg}-metrics-raunav", f"ft-v2-{rule}-{V2_TRIAL}-{leg}-metrics-raunav", 1),
            (f"{rule}_{leg}_metrics", f"{rule}_{V2_TRIAL}_{leg}_metrics", 2 + len(V2_READOUT_FILES[leg])),
            (expect, f"--inits {' '.join(inits)} --expect-cells {V2_TRIAL_EXPECTED}:{rule}", n_runs),
            (f"every cell {V2_EXPECTED} lists", f"every cell {V2_TRIAL_EXPECTED} lists", 1),
            ("  # DO NOT APPLY before the v2 fine-tuning it reads has finished. CPU.\n",
             f"  # TRIAL: the {len(v2_trial_inits())} runs fine-tuned before the split (V2_TRIAL_INITS)"
             " only; the final read-out is the spec without done18.\n"
             "  # DO NOT APPLY before the v2 fine-tuning it reads has finished. CPU.\n", 1)]
    if leg == "leg2":
        subs.append(('for f in $(find ${ROOT} -name predict.log',
                     'for f in $(find ' + " ".join("${ROOT}/" + i for i in inits) + ' -name predict.log', 1))
    return f"job-{name[4:].replace(f'{rule}-{leg}', f'{rule}-{V2_TRIAL}-{leg}')}", _derive(text, subs, f"trial {leg}")


def _v2_readout_specs(pin: str) -> dict:
    """One per rule, leg and scope: the final read-outs of every paper run, beside the V100
    references, each waiting in the pod for the cells still fine-tuning (2026-10-29: four of
    432, l162-s3 at 1e5 and 1e6 and r16q1-s3 at 1e6). The from-scratch reference's leg 1 is
    not emitted: it ran from its own file, which stays its record."""
    return dict(v2_readout(rule, leg, pin, scope, wait=_v2_wait(rule, leg)) for rule in V2_RULES
                for leg in V2_READOUT_LEGS for scope in V2_READOUT_SCOPES)


# ================================================ leg1_188 and the top-tagging recipe check
# THE 188-CLASS JetClass-II TASK (plan 2026-10-29, A1). Leg 1 is the 162-class label set
# itself, so it cannot see the one distinction between the 188- and 162-class label sets.
# leg1_188 fine-tunes the 16 runs whose fine-tuning the paper reports on the 188 native
# classes, with the launched leg-1 cells' recipe and rules (lr 1e-4, head x50, weight decay
# 0.01, epochs and samples per epoch by size, the fixed validation sample, best70, subset s1,
# cell_resume and its earliest-best-epoch rule) but -o num_classes 188 and V2_LEG188_DATA;
# and the V100 from-scratch reference on it at the V100 references' recipe (ParT's: lr 1e-3,
# no multiplier, no weight decay), seeds 1-3 on subset s1. Its test read-out is leg 1's (every
# 4th of the first 2M test jets, native labels), and it keeps the logits of all 500,000 of
# them, the linear probe's AUC jets, so fine-tuning and probe are scored on the same jets.
#
# ONE INDEXED JOB EACH, released by the Job controller (no laptop loop; A9): completionMode
# Indexed, one cell per index in paper order, so many at once; backoffLimitPerIndex with the
# resumable policy, exit 42 failing that index only (FailIndex). Each index has its own lock
# owner and halt markers (SHARD), and a DONE cell completes its index at once.
PIN_V2_LEG188 = PIN_V2_READOUT   # NOT YET TAGGED: tag the commit carrying this block
# Its two read-outs had not run when experiments/EVAL/probe.py changed (da6e0be), so they clone
# a later tag; the two Indexed Jobs keep the tag they ran at.
PIN_V2_LEG188_READOUT = "mtx-s2.20"   # NOT YET TAGGED
V2_LEG188_RUNS = ("l188-s1", "l188-s2", "l188-s3", "l162-s1", "l162-s2", "l162-s3",
                  "r42q1-s1", "r42q1-s2", "r42q1-s3", "r16q1-s1", "r16q1-s2", "r16q1-s3",
                  "l162mass-s1", "l162mass-s2", "r16q1mass-s1", "r16q1mass-s2")
V2_LEG188_DATA = "configs/finetune/JetClassII_L188_noweight.yaml"
LEG188_TREE = "leg1_188"
LEG188_PARALLEL = 6
# A DONE cell keeps a leg-1 cell's files (V2_CELL_BYTES) with all 500,000 x 188 float32
# logits (376 MB) in place of the stride-4 162-wide ones (81 MB). Measured on the 162-class
# V100 cells: 1.5-2.5 h per cell (plan, J6).
LEG188_CELL_BYTES = V2_CELL_BYTES["leg1"] - 81e6 + 376e6
# The read-out checks that the cells' test jets are the linear probe's AUC jets, in order,
# against one probe test cache's labels (every model's cache holds the same jets).
LEG188_PROBE_LABELS = "/data/results/eval/v2_linprobe/init-s1/jc2/test/init/label188.npy"
# THE TOP-TAGGING RECIPE CHECK (plan A3). At top 1e4 all 18 pretrained fine-tunes are worse
# than all 3 from-scratch runs: 380 steps at 1e-4, validation still rising at the last of 20
# epochs. The launched leg_top cells of the 188-class runs at N = 1e4 again, with
# TOPCHECK_EPOCHS epochs, and the from-scratch reference likewise (the V100 references'
# recipe), seeds 1-3; every cell on subset s1, so the check holds the data fixed.
TOPCHECK_RUNS = ("l188-s1", "l188-s2", "l188-s3")
TOPCHECK_N = 10_000
TOPCHECK_EPOCHS = 100
TOPCHECK_ROOT = f"{V2_ROOT}/recipe_check/leg_top_e100"
TOPCHECK_PARALLEL = 3
INDEXED_NOTE = (
    f"  # RETRIES (2026-10-01), PER INDEX: pod failure policy -- evictions are not counted, exit {EXIT_HALT}\n"
    "  # fails this pod's index (FailIndex) and no other. An interrupted cell resumes from its last\n"
    f"  # completed epoch; an index halts on two failed attempts of its cell or {STALL_LIMIT} attempts\n"
    "  # without progress. See \"retries that survive a flaky cluster\" and \"leg1_188\" in\n"
    "  # scripts/build_ft_jobs.py.\n")


def leg188_cells() -> list[tuple]:
    """(ROOT_OUT, run directory or "" from scratch, init, K, N, seed) per index, in paper
    order: the 16 runs at every size, then the from-scratch reference."""
    runs = {n: (d, k) for n, d, k, _ in v2_runs()}
    return ([(f"{V2_ROOT}/{V2_RULES[0]}", runs[r][0], r, runs[r][1], n, 1) for r in V2_LEG188_RUNS for n in SIZES]
            + [(f"{V2_REF_ROOT}/jc2", "", SCRATCH_REF, 0, n, s)
               for s in INITS_LATER[SCRATCH_REF][0][3] for n in SIZES])


def topcheck_cells() -> list[tuple]:
    """As leg188_cells, for the top-tagging recipe check."""
    runs = {n: (d, k) for n, d, k, _ in v2_runs()}
    return ([(TOPCHECK_ROOT, runs[r][0], r, runs[r][1], TOPCHECK_N, 1) for r in TOPCHECK_RUNS]
            + [(TOPCHECK_ROOT, "", SCRATCH_REF, 0, TOPCHECK_N, s) for s in INITS_LATER[SCRATCH_REF][0][3]])


def _cell_dirs(cells, tree: str) -> list[str]:
    return [f"{r}/{tree}/{i}/N{n}/s{s}" for r, _, i, _, n, s in cells]


def _cell_patterns(cells, tree: str) -> list[str]:
    """The brace patterns of these cells' directories, one tree root at a time."""
    roots = list(dict.fromkeys(r for r, *_ in cells))
    return [p for root in roots
            for p in _braces(f"{root}/{tree}", [f"{i}/N{n}/s{s}" for r, _, i, _, n, s in cells if r == root])]


def _cell_table(name: str, cells, tree: str, recipe: str, trees: list | None = None) -> str:
    """Bash that sets this pod's cell from its index, skips it if DONE, then the recipe of its kind.
    trees, one per cell, also sets CELL_TREE (pass tree "${CELL_TREE}") for a job over several trees."""
    rows = "".join(f"            {x}) ROOT_OUT={r}; RUN_DIR={d}; "
                   f"INITS=\"{i}:{'/workspace/ckpt/' + i + '.pt' if d else ''}:{k}:{s}\"; CELL_N={n};"
                   + (f" CELL_TREE={trees[x]};" if trees else "") + ";\n"
                   for x, (r, d, i, k, n, s) in enumerate(cells))
    return ("          # THE CELL OF THIS POD. An Indexed Job gives each pod its index (JOB_COMPLETION_INDEX),\n"
            "          # which names one cell below, in paper order; the Job controller starts the next index\n"
            "          # when a pod finishes. A DONE cell is skipped here, before the GPU checks, and its\n"
            "          # index completes at once.\n"
            "          IDX=${JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}\n"
            "          case ${IDX} in\n" + rows
            + f"            *) echo \"FATAL: no cell for index ${{IDX}}\"; exit {EXIT_HALT};;\n"
            "          esac\n"
            "          # Per index: the lock owner and the halt markers, so a halt stops this index alone.\n"
            f"          SHARD={name}-i${{IDX}}\n"
            f"          CELL_DONE=${{ROOT_OUT}}/{tree}/${{INITS%%:*}}/N${{CELL_N}}/s${{INITS##*:}}/DONE\n"
            "          [ -f ${CELL_DONE} ] && { echo \"skip ${CELL_DONE%/DONE} (DONE)\"; exit 0; }\n" + recipe)


_RESOLVE_CELL = (f"          # v2 PRETRAINED CHECKPOINT, rule {V2_RULES[0]} (a pretrained cell only): ft_v2.py resolve\n"
                 "          # links the run's selected epoch to /workspace/ckpt/<init>.pt and records the choice\n"
                 "          # in <init>.pt.json, which the cell copies beside its result.\n"
                 "          [ -z \"${RUN_DIR}\" ] || python3 experiments/FT/ft_v2.py resolve --run-dir ${RUN_DIR} "
                 f"--rule {V2_RULES[0]} --link /workspace/ckpt/${{INITS%%:*}}.pt || exit ${{HALT}}\n\n")
_SCRATCH_SKIP = ('            [ "${name}" = "scratch" ] && continue\n',
                 '            [ -z "${ckpt}" ] && continue   # from scratch: nothing to check\n', 1)


def _base_init(run: str) -> list:
    """The one-init list the per-cell scripts are derived from (its name is replaced at run time)."""
    k = {n: k for n, _, k, _ in v2_runs()}[run]
    return [(run, f"/workspace/ckpt/{run}.pt", k, [1])]


def leg188_script(name: str) -> str:
    """legs_v2's leg 1 for one cell, picked by the pod's index, by asserted substitution."""
    rule, base, p = V2_RULES[0], _base_init(V2_LEG188_RUNS[0]), " " * 16
    head, tail = legs_v2(base, name, rule).split(_LEG2_MARK)
    jc2 = [f"{V2_SUBSETS}/train_N{n}_s1.parquet" for n in SIZES] + [f"{V2_SUBSETS}/val.parquet"]
    head = _between(head, "          # Leg-2 preconditions, checked HERE rather than days later after leg 1.\n",
                    "          epochs_for () {", _verify_block(jc2), name)
    recipe = ("          # The recipe of the cell's kind. Pretrained: the launched leg-1 cells' (lr 1e-4, head\n"
              "          # x50, weight decay 0.01). From scratch: the V100 references' (ParT's own: lr 1e-3, no\n"
              "          # multiplier, no weight decay; BASELINE RECIPES). Both weaver's flat+decay.\n"
              "          if [ -n \"${RUN_DIR}\" ]; then\n"
              f"            WD=\"--optimizer-option weight_decay 0.01\"; RECIPE=\"head_lr_mult=__HEAD_MULT__ "
              f"weight_decay=0.01\"; RULE={rule}\n"
              "          else\n"
              "            WD=\"\"; RECIPE=\"head_lr_mult=1 weight_decay=0 recipe=part-from-scratch\"; RULE=none\n"
              "          fi\n")
    head = _derive(head, [
        ("          SUB1=/data/finetune/jc1\n", "", 1),
        ("          wait_for ${SUB1}/DONE\n", "", 1),
        (f"          ROOT_OUT={V2_ROOT}/{rule}\n          SHARD={name}\n", _cell_table(name, leg188_cells(), LEG188_TREE, recipe), 1),
        (_resolve_block(base, rule), _RESOLVE_CELL, 1),
        ('          INITS="__INITS__"\n', "", 1),
        _SCRATCH_SKIP,
        ('--optimizer ranger --optimizer-option weight_decay 0.01"', '--optimizer ranger ${WD}"', 1),
        ("          # R16_Q1 (and every other init) -> the 162-way vocabulary. Readout:\n"
         "          # frozen 128-d features + 162 logits on the paper's 2M-jet test subset.\n",
         "          # leg1_188: the cell's init -> the 188 native classes. Readout: the 188 logits of every\n"
         "          # 4th of the paper's first 2M test jets (500,000, the linear probe's AUC jets), all kept.\n", 1),
        ("              for N in __SIZES__; do\n", "              for N in ${CELL_N}; do\n", 1),
        ("OUT=${ROOT_OUT}/leg1/${name}/", f"OUT=${{ROOT_OUT}}/{LEG188_TREE}/${{name}}/", 1),
        (f"{p}cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n",
         f"{p}[ -z \"${{ckpt}}\" ] || cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n", 1),
        ("LR=__LR_SCRATCH__; MULT=()", f"LR={LR_SCRATCH_PART}; MULT=()", 1),
        (f"head_lr_mult=__HEAD_MULT__ weight_decay=0.01 wave=v2 ckpt_rule={rule} ",
         "${RECIPE} wave=v2 ckpt_rule=${RULE} task=jc2_188 ", 1),
        ("configs/finetune/JetClassII_L162_noweight.yaml", V2_LEG188_DATA, 2),
        ("num_classes=162 ", "num_classes=188 ", 1),
        ("-o num_classes 162 ", "-o num_classes 188 ", 1),
        ("--num-classes 162 --arm FT1_${name}", "--num-classes 188 --arm FT188_${name}", 1),
        ("--n 500000 --k 162\n", "--n 500000 --k 188\n", 1),
        (f"--dir ${{OUT}}/features_v2 --stride {LEG1_AUC_STRIDE}\n", "--dir ${OUT}/features_v2 --stride 1\n", 1),
    ], name)
    end = tail[tail.index('          echo "FT V2 LEGS'):]
    return head + _derive(end, [(f'echo "FT V2 LEGS ({rule}) ${{SHARD}} COMPLETE',
                                 'echo "FT V2 LEG1 188 ${SHARD} COMPLETE', 1)], name)


def topcheck_script(name: str) -> str:
    """bench_v2ckpt's top-tagging cells for one cell, picked by the pod's index, by asserted
    substitution: N = TOPCHECK_N only, TOPCHECK_EPOCHS epochs, subset s1, both recipes."""
    rule, base, p = V2_RULES[0], _base_init(TOPCHECK_RUNS[0]), " " * 18
    recipe = ("          # The recipe of the cell's kind, the launched cells' but for the epochs. Pretrained:\n"
              "          # 1e-4, head x50, constant. From scratch: the V100 references' (ParT's own: 1e-3, no\n"
              "          # multiplier, weaver's flat+decay). Weight decay 0.01 in both.\n"
              "          if [ -n \"${RUN_DIR}\" ]; then\n"
              "            SCHED=\"--lr-scheduler none\"; RECIPE=\"head_lr_mult=__HEAD_MULT__ lr_schedule=constant\"; "
              f"RULE={rule}\n"
              "          else\n"
              "            SCHED=\"\"; RECIPE=\"head_lr_mult=1 lr_schedule=flat+decay recipe=part-from-scratch\"; RULE=none\n"
              "          fi\n")
    text = _between(bench_v2ckpt(base, name, rule), f'{p}if [ "${{N}}" = "${{NMAX}}" ]; then\n',
                    f"{p}# Per-epoch checkpoints (state + optimizer, 20 x ~26 MB), read by\n", "", name)
    return _derive(text, [
        (f"          ROOT_OUT={V2_ROOT}/{rule}\n          SHARD={name}\n", _cell_table(name, topcheck_cells(), "leg_top", recipe), 1),
        (_resolve_block(base, rule), _RESOLVE_CELL, 1),
        ('          INITS="__INITS__"\n', "", 1),
        _SCRATCH_SKIP,
        ("          for PASS in smoke nmax rest; do\n          for D in __BENCH_SETS__; do\n",
         "          for PASS in smoke nmax rest; do\n          for D in top; do\n", 1),
        ('            top) echo "1000 10000 100000 1200000";;\n', f'            top) echo "{TOPCHECK_N}";;\n', 1),
        ("--optimizer ranger --lr-scheduler none --num-epochs", "--optimizer ranger ${SCHED} --num-epochs", 1),
        ("head_lr_mult=__HEAD_MULT__ epochs=__BENCH_EPOCHS__ lr_schedule=constant",
         f"${{RECIPE}} epochs={TOPCHECK_EPOCHS}", 1),
        ("__BENCH_EPOCHS__", str(TOPCHECK_EPOCHS), 2),
        ("LOAD=(); LR=__LR_SCRATCH__; MULT=()", f"LOAD=(); LR={LR_SCRATCH_PART}; MULT=()", 1),
        (f"{p}DSEED=${{S}}\n", f"{p}DSEED=1   # every cell on subset s1: the check holds the data fixed\n", 1),
        (f"{p}cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n",
         f"{p}[ -z \"${{ckpt}}\" ] || cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n", 1),
        (f"val_rule=rotating-stream wave=v2 ckpt_rule={rule}",
         "val_rule=rotating-stream wave=v2 ckpt_rule=${RULE} recipe_check=leg_top_e100", 1),
        (f"FT V2 BENCH ({rule}) ${{SHARD}} COMPLETE", "FT V2 TOP RECIPE CHECK ${SHARD} COMPLETE", 1),
        (f"{p}# Per-epoch checkpoints (state + optimizer, 20 x ~26 MB), read by\n",
         f"{p}# Per-epoch checkpoints (state + optimizer, {TOPCHECK_EPOCHS} x ~26 MB), read by\n", 1),
    ], name)


def _indexed(text: str, completions: int, parallelism: int, what: str, halts: int = 1) -> str:
    """A resumable GPU spec as an Indexed Job: retries per index, exit 42 failing that index.
    halts: how many scripts the spec carries, each with its own HALT line."""
    return _derive(text, [
        (f"  backoffLimit: {ROBUST_BACKOFF}\n",
         f"  completionMode: Indexed\n  completions: {completions}\n  parallelism: {parallelism}\n"
         f"  backoffLimitPerIndex: {ROBUST_BACKOFF}\n", 1),
        ("    - action: FailJob\n", "    - action: FailIndex\n", 1),
        ("   # the pod failure policy fails the Job at once on this code\n",
         "   # the pod failure policy fails this pod's index at once on this code\n", halts)], what)


def leg188_readout(pin: str) -> tuple[str, str]:
    """The final leg-1 read-out, by asserted substitution, over leg1_188 and its reference:
    --num-classes 188 on every extracted jet, waiting in the pod for every cell."""
    rule = V2_RULES[0]
    name, text = v2_readout(rule, "leg1", pin, wait=_cell_patterns(leg188_cells(), LEG188_TREE))
    new = "ft-v2-leg188-metrics-raunav"
    return f"job-{new}.yaml", _derive(text, [
        (f"ft-v2-{rule}-leg1-metrics-raunav", new, 1),
        ("leg 1 (JetClass-II), experiments/FT/leg1_metrics.py.\n",
         "leg1_188 (JetClass-II, 188 classes) and its V100 from-scratch\n"
         "  # reference, experiments/FT/leg1_metrics.py --num-classes 188, on every extracted jet,\n"
         "  # checked to be the linear probe's AUC jets (--probe-labels).\n", 1),
        (f"  # Fails unless every cell {V2_EXPECTED} lists under {rule}/ is read.\n", "", 1),
        (f"{rule}_leg1_metrics", f"{rule}_leg188_leg1_metrics", 3),
        (f"ROOT={V2_ROOT}/{rule}/leg1\n", f"ROOT={V2_ROOT}/{rule}/{LEG188_TREE}\n", 1),
        ('echo "complete leg1 cells', f'echo "complete {LEG188_TREE} cells', 1),
        (f"{V2_REF_ROOT}/jc2/leg1/", f"{V2_REF_ROOT}/jc2/{LEG188_TREE}/", 1),
        (f"{V2_REF_ROOT}/jc2/leg1 \\\n", f"{V2_REF_ROOT}/jc2/{LEG188_TREE} \\\n", 1),
        (f"--auc-stride {LEG1_AUC_STRIDE} \\\n            --expect-cells {V2_EXPECTED}:{rule}\n",
         f"--auc-stride 1 --num-classes 188 \\\n            --probe-labels {LEG188_PROBE_LABELS}\n", 1),
        ("          # The from-scratch reference is read beside the rule's cells, and\n"
         "          # --expect-cells covers the rule's cells only: every reference cell must be DONE.\n",
         "          # The from-scratch reference is read beside the rule's cells; the wait above\n"
         "          # covers both, and this check stays as the final read-outs have it.\n", 1),
    ], new)


def topcheck_readout(pin: str) -> tuple[str, str]:
    """The recipe check's read-out: bench_metrics.py on top tagging, waiting in the pod."""
    name, out = "ft-v2-topcheck-metrics-raunav", f"{TOPCHECK_ROOT}_bench_metrics"
    script = (_readout_preamble(out, "${OUT}")
              + _wait_done(_cell_patterns(topcheck_cells(), "leg_top"), "recipe-check")
              + "          # Written into a directory of this attempt and moved into place whole.\n"
                "          TMP=${OUT}.staging.$(date -u +%s)\n"
                "          mkdir -p ${TMP}\n"
                f"          python3 experiments/FT/bench_metrics.py --root {TOPCHECK_ROOT} --out ${{TMP}} --datasets top\n"
                "          mv ${TMP} ${OUT}\n"
                "          ls -la ${OUT}\n")
    header = ("  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n  #\n"
              + RETRY_NOTE_POLICY
              + f"  # READ-OUT OF THE TOP-TAGGING RECIPE CHECK (job-ft-v2-topcheck-raunav, {TOPCHECK_EPOCHS} epochs\n"
                f"  # at N={TOPCHECK_N}): experiments/FT/bench_metrics.py --datasets top. It WAITS IN THE POD until\n"
                "  # every cell is DONE (_wait_done), so it may be applied with the fine-tuning. CPU.\n"
                f"  # Output {out}/bench_metrics.json.\n"
                "  # The 20-epoch cells it is compared with are read out by the final benchmark read-out,\n"
                f"  # {V2_ROOT}/{V2_RULES[0]}_bench_metrics (pretrained and the V100 references).\n")
    return f"job-{name}.yaml", _readout_spec(name, script, pin, header, "16Gi", "4")


def v2_leg188_specs(pin: str) -> dict:
    """leg1_188 and the top-tagging recipe check: two Indexed Jobs on V100 and their read-outs
    (at PIN_V2_LEG188_READOUT)."""
    h = "  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n  #\n"
    kw = dict(gpu=True, cpu="4", memory="88Gi", shm="8Gi", backoff=1, pin=pin, gpus=V2_SPLIT_GPUS,
              exclude_hosts=_v2_off_nodes())
    l188, top = leg188_cells(), topcheck_cells()
    jobs = [("ft-v2-leg188-raunav", leg188_script, l188, LEG188_PARALLEL,
             f"  # leg1_188: JetClass-II with the 188 native classes, the launched leg-1 recipe, for the\n"
             f"  # {len(V2_LEG188_RUNS)} runs whose fine-tuning the paper reports, then the V100 from-scratch\n"
             f"  # reference (ParT's recipe, seeds 1-3); see \"leg1_188\" in scripts/build_ft_jobs.py.\n"
             f"  # INDEXED JOB: {len(l188)} cells, one per index in paper order, {LEG188_PARALLEL} at once, V100 only;\n"
             f"  # ~1.5-2.5 V100-h per cell. Roots {V2_ROOT}/{V2_RULES[0]}/{LEG188_TREE} and\n"
             f"  # {V2_REF_ROOT}/jc2/{LEG188_TREE}; ~{len(l188) * LEG188_CELL_BYTES / 1e9:.0f} GB kept "
             f"(+{50 * EPOCH_PAIR_BYTES / 1e9:.1f} GB per running cell's epochs).\n"),
            ("ft-v2-topcheck-raunav", topcheck_script, top, TOPCHECK_PARALLEL,
             f"  # TOP-TAGGING RECIPE CHECK: the launched leg_top cells of {' '.join(TOPCHECK_RUNS)} at\n"
             f"  # N={TOPCHECK_N} with {TOPCHECK_EPOCHS} epochs instead of {BENCH_EPOCHS}, and the from-scratch reference\n"
             f"  # likewise (the V100 references' recipe, seeds 1-3), all on subset s1.\n"
             f"  # INDEXED JOB: {len(top)} cells, {TOPCHECK_PARALLEL} at once, V100 only. Root {TOPCHECK_ROOT};\n"
             f"  # ~{len(top) * V2_CELL_BYTES['bench'] / 1e9:.1f} GB kept (+{TOPCHECK_EPOCHS * EPOCH_PAIR_BYTES / 1e9:.1f} GB "
             f"per running cell's epochs).\n")]
    specs = {}
    for name, script, cells, par, what in jobs:
        text = job(name, _fill(script(name), pin), **_retry_kw(name, kw), header=h + INDEXED_NOTE + what)
        specs[f"job-{name}.yaml"] = _indexed(text, len(cells), par, name)
    return {**specs, **dict([leg188_readout(PIN_V2_LEG188_READOUT), topcheck_readout(PIN_V2_LEG188_READOUT)])}


# ============================== the from-scratch reference on subset s1, and leg 2 at 50 epochs
# THE FROM-SCRATCH REFERENCE ON THE PRETRAINED FINE-TUNES' SUBSET (2026-10-30). The V100
# from-scratch reference trains seed S on subset sS (DSEED=${S}), while every pretrained
# fine-tune trains on subset s1, so below the full training set the two differ in the jets
# as well as the init. Seeds 2 and 3 again, on subset s1, at every size whose subsets differ
# by seed (JetClass 1e3-1e6; top and q/g 1e3-1e5, whose full sets are the same jets for every
# seed), at the V100 references' recipe (ParT's: lr 1e-3, no multiplier, weaver's flat+decay,
# weight decay 0 on JetClass and 0.01 on top and q/g; epochs, batch, samples per epoch and
# validation as launched). Seed 1 on s1 is the V100 reference's own cell and is not rerun, so
# the two read-outs' summary blocks cover seeds 2-3 only; the paper's three-seed baseline joins
# seed 1 from ref_v100 (V2_REF_ROOT).
# ONE INDEXED JOB on V100, one cell at a time: the pod's cell names its tree (CELL_TREE),
# which picks the JetClass (legs_v2's leg 2) or the benchmark (bench_v2ckpt) script.
#
# THE LONGER-TRAINING CHECK ON JetClass: leg 2 at N=1e6 with LEG2E50_EPOCHS epochs instead
# of EPOCHS[1e6], everything else as launched: the 188-class runs from best70 at the launched
# pretrained leg-2 recipe, and the from-scratch reference at the V100 references' recipe,
# seeds 1-3; every cell on subset s1. Laid out as the top-tagging recipe check.
PIN_V2_EXTRA = "mtx-s2.20"   # NOT YET TAGGED: tag the commit carrying this block
V2_REF_S1_ROOT = f"{V2_ROOT}/ref_v100_s1"
REF_S1_SEEDS = (2, 3)
REF_S1_TREES = {"leg2": ("jc1", SIZES), "leg_top": ("bench", BENCH_SIZES["top"][:-1]),
                "leg_qg": ("bench", BENCH_SIZES["qg"][:-1])}
LEG2E50_RUNS = ("l188-s1", "l188-s2", "l188-s3")
LEG2E50_N = 1_000_000
LEG2E50_EPOCHS = 50
LEG2E50_ROOT = f"{V2_ROOT}/recipe_check/leg2_e50"
_LEG1_MARK = "          # ---------------------------------------------------------------- leg 1\n"
_CLONE_END = "          export PYTHONUNBUFFERED=1\n\n"
_LEG2_RECIPE = (
    "          # The recipe of the cell's kind. Pretrained: the launched leg-2 cells' (lr 1e-4, head\n"
    "          # x50, weight decay 0.01). From scratch: the V100 references' (ParT's own: lr 1e-3, no\n"
    "          # multiplier, no weight decay; BASELINE RECIPES). Both weaver's flat+decay.\n"
    "          if [ -n \"${RUN_DIR}\" ]; then\n"
    "            WD=\"--optimizer-option weight_decay 0.01\"; RECIPE=\"head_lr_mult=__HEAD_MULT__ "
    f"weight_decay=0.01\"; RULE={V2_RULES[0]}\n"
    "          else\n"
    "            WD=\"\"; RECIPE=\"head_lr_mult=1 weight_decay=0 recipe=part-from-scratch\"; RULE=none\n"
    "          fi\n")
_BENCH_RECIPE = (
    "          # The recipe of the cell's kind, as launched. Pretrained: 1e-4, head x50, constant.\n"
    "          # From scratch: the V100 references' (ParT's own: 1e-3, no multiplier, weaver's\n"
    "          # flat+decay). Weight decay 0.01 in both.\n"
    "          if [ -n \"${RUN_DIR}\" ]; then\n"
    "            SCHED=\"--lr-scheduler none\"; RECIPE=\"head_lr_mult=__HEAD_MULT__ lr_schedule=constant\"; "
    f"RULE={V2_RULES[0]}\n"
    "          else\n"
    "            SCHED=\"\"; RECIPE=\"head_lr_mult=1 lr_schedule=flat+decay recipe=part-from-scratch\"; RULE=none\n"
    "          fi\n")


def ref_s1_cells() -> list[tuple]:
    """(tree, (ROOT_OUT, "", init, 0, N, seed)) per index: JetClass, then top, then q/g."""
    return [(t, (f"{V2_REF_S1_ROOT}/{part}", "", SCRATCH_REF, 0, n, s))
            for t, (part, sizes) in REF_S1_TREES.items() for s in REF_S1_SEEDS for n in sizes]


def leg2e50_cells() -> list[tuple]:
    """As leg188_cells, for the longer-training check: the runs, then the from-scratch reference."""
    runs = {n: (d, k) for n, d, k, _ in v2_runs()}
    return ([(LEG2E50_ROOT, runs[r][0], r, runs[r][1], LEG2E50_N, 1) for r in LEG2E50_RUNS]
            + [(LEG2E50_ROOT, "", SCRATCH_REF, 0, LEG2E50_N, s) for s in INITS_LATER[SCRATCH_REF][0][3]])


def _leg2_cell_script(name: str, table: str, tag: str = "", epochs: int | None = None) -> str:
    """legs_v2's leg 2 for one cell, by asserted substitution: `table` (the pod's cell and its
    recipe) in place of the job's root and shard, subset s1, both recipes; `tag` appended to
    the manifest, and `epochs` in place of the launched budget when given."""
    rule, base, p = V2_RULES[0], _base_init(LEG2E50_RUNS[0]), " " * 16
    head, tail = legs_v2(base, name, rule).split(_LEG2_MARK)
    if head.count(_LEG1_MARK) != 1:
        raise SystemExit(f"FATAL: {name}: leg-1 marker found {head.count(_LEG1_MARK)} times")
    head = head[:head.index(_LEG1_MARK)]
    jc2 = [f"{V2_SUBSETS}/train_N{n}_s1.parquet" for n in SIZES] + [f"{V2_SUBSETS}/val.parquet"]
    jc1 = [f"/data/finetune/jc1/train_N{n}_s1.parquet" for n in SIZES] + ["/data/finetune/jc1/val.parquet"]
    head = _derive(head, [
        (f"          SUB2={V2_SUBSETS}\n", "", 1),
        ("          wait_for ${SUB2}/DONE\n", "", 1),
        (f"          ROOT_OUT={V2_ROOT}/{rule}\n          SHARD={name}\n", table, 1),
        (_verify_block(jc2 + jc1), _verify_block(jc1), 1),
        (_resolve_block(base, rule), _RESOLVE_CELL, 1),
        ('          INITS="__INITS__"\n', "", 1),
        _SCRATCH_SKIP,
        ('--optimizer ranger --optimizer-option weight_decay 0.01"', '--optimizer ranger ${WD}"', 1),
    ], name)
    subs = [
        ("              for N in __SIZES__; do\n", "              for N in ${CELL_N}; do\n", 1),
        ("${SUB1}/train_N${N}_s${S}.parquet", "${SUB1}/train_N${N}_s1.parquet", 2),
        (f"{p}cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n",
         f"{p}[ -z \"${{ckpt}}\" ] || cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n", 1),
        ("LR=__LR_SCRATCH__; MULT=()", f"LR={LR_SCRATCH_PART}; MULT=()", 1),
        (f"head_lr_mult=__HEAD_MULT__ weight_decay=0.01 wave=v2 ckpt_rule={rule} ",
         "${RECIPE} wave=v2 ckpt_rule=${RULE} " + (f"{tag} " if tag else ""), 1),
        (f'echo "FT V2 LEGS ({rule}) ${{SHARD}} COMPLETE', 'echo "FT V2 LEG2 ${SHARD} COMPLETE', 1)]
    if epochs:
        subs.append((f"{p}EP=$(epochs_for ${{N}})\n",
                     f"{p}EP={epochs}   # the longer-training check, in place of $(epochs_for ${{N}})\n", 1))
    return head + _LEG2_MARK + _derive(tail, subs, name)


def _bench_cell_script(name: str, table: str) -> str:
    """bench_v2ckpt for one cell, by asserted substitution: `table` in place of the job's root
    and shard, the cell's data set (CELL_TREE) and size only, subset s1, both recipes."""
    rule, base, p = V2_RULES[0], _base_init(LEG2E50_RUNS[0]), " " * 18
    return _derive(bench_v2ckpt(base, name, rule), [
        (f"          ROOT_OUT={V2_ROOT}/{rule}\n          SHARD={name}\n", table, 1),
        (_resolve_block(base, rule), _RESOLVE_CELL, 1),
        ('          INITS="__INITS__"\n', "", 1),
        _SCRATCH_SKIP,
        ("          for PASS in smoke nmax rest; do\n          for D in __BENCH_SETS__; do\n",
         "          for PASS in smoke nmax rest; do\n          for D in ${CELL_TREE#leg_}; do\n", 1),
        ("for N in $(sizes_for ${D}); do\n", "for N in ${CELL_N}; do\n", 1),
        ("--optimizer ranger --lr-scheduler none --num-epochs", "--optimizer ranger ${SCHED} --num-epochs", 1),
        ("head_lr_mult=__HEAD_MULT__ epochs=__BENCH_EPOCHS__ lr_schedule=constant",
         "${RECIPE} epochs=__BENCH_EPOCHS__", 1),
        ("LOAD=(); LR=__LR_SCRATCH__; MULT=()", f"LOAD=(); LR={LR_SCRATCH_PART}; MULT=()", 1),
        (f"{p}DSEED=${{S}}\n", f"{p}DSEED=1   # every cell on subset s1, the pretrained fine-tunes' subset\n", 1),
        (f"{p}cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n",
         f"{p}[ -z \"${{ckpt}}\" ] || cp /workspace/ckpt/${{name}}.pt.json ${{OUT}}/init_checkpoint.json\n", 1),
        (f"val_rule=rotating-stream wave=v2 ckpt_rule={rule}", "val_rule=rotating-stream wave=v2 ckpt_rule=${RULE}", 1),
        (f"FT V2 BENCH ({rule}) ${{SHARD}} COMPLETE", "FT V2 BENCH ${SHARD} COMPLETE", 1),
    ], name)


def ref_s1_script(name: str) -> str:
    """One pod, one cell of ref_s1_cells: the shared clone, the cell table, then the script of
    the cell's tree (the two scripts' own clone lines dropped)."""
    cells = ref_s1_cells()
    leg2 = _leg2_cell_script(name, _LEG2_RECIPE)
    bench = _bench_cell_script(name, _BENCH_RECIPE)
    for t in (leg2, bench):
        if t.count(_CLONE_END) != 1:
            raise SystemExit(f"FATAL: {name}: clone end found {t.count(_CLONE_END)} times")
    pre, leg2 = leg2.split(_CLONE_END)
    pre_bench, bench = bench.split(_CLONE_END)
    assert pre == pre_bench, "the two scripts clone differently"
    table = _cell_table(name, [c for _, c in cells], "${CELL_TREE}", "", [t for t, _ in cells])
    return (pre + _CLONE_END + table
            + "          # The script of the cell's tree: JetClass (leg 2), or a benchmark (top, q/g).\n"
              "          if [ \"${CELL_TREE}\" = leg2 ]; then\n" + leg2 + "          else\n" + bench + "          fi\n")


def leg2e50_script(name: str) -> str:
    return _leg2_cell_script(name, _cell_table(name, leg2e50_cells(), "leg2", _LEG2_RECIPE),
                             f"recipe_check=leg2_e{LEG2E50_EPOCHS}", LEG2E50_EPOCHS)


def _extra_readout(name: str, out: str, waits: list[str], runs: str, pin: str, what: str,
                   memory: str, cpu: str) -> tuple[str, str]:
    """A read-out that waits in the pod for its cells, then runs `runs` into a directory of the
    attempt moved into place whole (topcheck_readout's layout)."""
    script = (_readout_preamble(out, "${OUT}") + _wait_done(waits, "expected")
              + "          # Written into a directory of this attempt and moved into place whole.\n"
                "          TMP=${OUT}.staging.$(date -u +%s)\n"
                "          mkdir -p ${TMP}\n" + runs + "          mv ${TMP} ${OUT}\n          ls -la ${OUT}\n")
    header = ("  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n  #\n"
              + RETRY_NOTE_POLICY + what
              + "  # It WAITS IN THE POD until every cell is DONE (_wait_done), so it may be applied with\n"
                f"  # the fine-tuning. CPU. Output {out}.\n")
    return f"job-{name}.yaml", _readout_spec(name, script, pin, header, memory, cpu)


def v2_extra_specs(pin: str) -> dict:
    """The from-scratch reference on subset s1 and the 50-epoch leg-2 check: two Indexed Jobs on
    V100, one cell at a time, and their read-outs."""
    h = "  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n  #\n"
    kw = dict(gpu=True, cpu="4", memory="88Gi", shm="8Gi", backoff=1, pin=pin, gpus=V2_SPLIT_GPUS,
              exclude_hosts=_v2_off_nodes())
    # robust_script's TRAINED anchor is not changed here (launched specs): top cells inherit it as
    # launched, where it sits in the q/g Herwig branch, so a top cell's retry retrains.
    s1, e50 = ref_s1_cells(), leg2e50_cells()
    n_leg2 = sum(t == "leg2" for t, _ in s1)
    # (name, script, cells, scripts in the spec, header)
    jobs = [("ft-v2-ref-v100-s1-raunav", ref_s1_script, s1, 2,
             f"  # FROM-SCRATCH REFERENCE ON SUBSET s1: seeds {' and '.join(map(str, REF_S1_SEEDS))} of the V100 "
             f"references at their recipe, on the\n"
             f"  # pretrained fine-tunes' subset s1 (DSEED=1) in place of sS: JetClass N={' '.join(map(str, SIZES))};\n"
             f"  # top and q/g N={' '.join(map(str, BENCH_SIZES['top'][:-1]))}. Seed 1 on s1 is the V100 reference's "
             f"own cell ({V2_REF_ROOT}).\n"
             f"  # INDEXED JOB: {len(s1)} cells, one at a time, V100 only. Root {V2_REF_S1_ROOT};\n"
             f"  # ~{(n_leg2 * V2_CELL_BYTES['leg2'] + (len(s1) - n_leg2) * V2_CELL_BYTES['bench']) / 1e9:.1f} GB kept "
             f"(+{EPOCHS[1_000] * EPOCH_PAIR_BYTES / 1e9:.1f} GB while a cell trains).\n"),
            ("ft-v2-leg2e50-raunav", leg2e50_script, e50, 1,
             f"  # LEG-2 RECIPE CHECK: JetClass at N={LEG2E50_N} with {LEG2E50_EPOCHS} epochs instead of "
             f"{EPOCHS[LEG2E50_N]}: {' '.join(LEG2E50_RUNS)}\n"
             f"  # from {V2_RULES[0]} at the launched leg-2 recipe, and the from-scratch reference at the V100\n"
             f"  # references' recipe (seeds 1-3), all on subset s1.\n"
             f"  # INDEXED JOB: {len(e50)} cells, one at a time, V100 only. Root {LEG2E50_ROOT};\n"
             f"  # ~{len(e50) * V2_CELL_BYTES['leg2'] / 1e9:.1f} GB kept "
             f"(+{LEG2E50_EPOCHS * EPOCH_PAIR_BYTES / 1e9:.1f} GB while a cell trains).\n")]
    specs = {}
    for name, script, cells, halts, what in jobs:
        text = job(name, _fill(script(name), pin), **_retry_kw(name, kw), header=h + INDEXED_NOTE + what)
        specs[f"job-{name}.yaml"] = _indexed(text, len(cells), 1, name, halts)
    leg2 = lambda root: (f"          python3 experiments/FT/leg2_metrics.py --root {root}/leg2 --out ${{TMP}} "
                         f"--macro-auc --auc-stride {LEG1_AUC_STRIDE}\n")
    bench = f"          python3 experiments/FT/bench_metrics.py --root {V2_REF_S1_ROOT}/bench --out ${{TMP}}"
    by_tree = lambda t: [c for u, c in s1 if u == t]
    readouts = [
        _extra_readout("ft-v2-ref-v100-s1-leg2-metrics-raunav", f"{V2_REF_S1_ROOT}_leg2_metrics",
                       _cell_patterns(by_tree("leg2"), "leg2"), leg2(f"{V2_REF_S1_ROOT}/jc1"), pin,
                       "  # READ-OUT OF THE FROM-SCRATCH REFERENCE ON SUBSET s1, JetClass (job-ft-v2-ref-v100-s1-raunav):\n"
                       "  # experiments/FT/leg2_metrics.py --macro-auc. Its summary block covers seeds 2-3 only; seed 1\n"
                       "  # on s1 is the V100 reference's, and the paper's three-seed baseline joins it from ref_v100\n"
                       f"  # ({V2_REF_ROOT}, read by {V2_ROOT}/{V2_RULES[0]}_leg2_metrics).\n",
                       "32Gi", "8"),
        _extra_readout("ft-v2-ref-v100-s1-bench-metrics-raunav", f"{V2_REF_S1_ROOT}_bench_metrics",
                       [p for t in ("leg_top", "leg_qg") for p in _cell_patterns(by_tree(t), t)],
                       f"{bench}\n{bench} --herwig\n", pin,
                       "  # READ-OUT OF THE FROM-SCRATCH REFERENCE ON SUBSET s1, top and q/g (job-ft-v2-ref-v100-s1-raunav):\n"
                       "  # experiments/FT/bench_metrics.py, Pythia and Herwig. Its summary block covers seeds 2-3 only;\n"
                       "  # seed 1 on s1 is the V100 reference's, and the paper's three-seed baseline joins it from ref_v100\n"
                       f"  # ({V2_REF_ROOT}, read by {V2_ROOT}/{V2_RULES[0]}_bench_metrics).\n",
                       "16Gi", "4"),
        _extra_readout("ft-v2-leg2e50-metrics-raunav", f"{LEG2E50_ROOT}_leg2_metrics",
                       _cell_patterns(e50, "leg2"), leg2(LEG2E50_ROOT), pin,
                       f"  # READ-OUT OF THE LEG-2 RECIPE CHECK (job-ft-v2-leg2e50-raunav, {LEG2E50_EPOCHS} epochs at "
                       f"N={LEG2E50_N}):\n"
                       "  # experiments/FT/leg2_metrics.py --macro-auc. The 10-epoch cells it is compared with are read\n"
                       f"  # out by the final JetClass read-out ({V2_ROOT}/{V2_RULES[0]}_leg2_metrics).\n",
                       "32Gi", "8")]
    return {**specs, **dict(readouts)}


def _new_specs(pin: str, wave3: bool, bench_v2: bool, later: list | None,
               bench_v3: bool = False) -> dict:
    """The 2026-09-18 specs. Every one pins PIN_W3 or later."""
    if _tag_index(pin) < _tag_index(PIN_W3):
        raise SystemExit(f"FATAL: these specs run code that first exists at {PIN_W3} "
                         f"(mpm_init.py, load-log --fresh-prefix, the Herwig source); "
                         f"{pin} predates it")
    refs = [g for g in later or [] if g in REFS_GROUPS]
    if refs and _tag_index(pin) < _tag_index(PIN_REFS):
        raise SystemExit(f"FATAL: {refs} carry the baseline recipes, first emitted at "
                         f"{PIN_REFS}; {pin} predates them")
    unrec = [g for g in later or [] if g in REFS_GROUPS and g not in LAUNCHED_LATER]
    if unrec and _tag_index(pin) < _tag_index(PIN_RESUME):
        raise SystemExit(f"FATAL: {unrec} resume their cells (cell_resume.py, ft_weaver.py), "
                         f"first at {PIN_RESUME}; {pin} predates them")
    h = "  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n  #\n"
    gpu = dict(gpu=True, cpu="4", memory="88Gi", shm="8Gi", backoff=50, pin=pin,
               exclude_hosts=BAD_NODES)
    # The baseline specs: ry-gpu-01 folded in (LOST_GPU_NODES), backoffLimit 1, and
    # named `baseline`, not w3 / bench-v2 -- experiments/FIGS/make_tables.py globs
    # those two names for the recipe table, which states the recipe of the rows
    # the paper reports now; it moves when these rows replace scratch and mpm-s1.
    gpu_refs = {**gpu, "backoff": 1, "exclude_hosts": BAD_NODES + LOST_GPU_NODES}
    groups = []                      # (suffix, inits)
    if later:
        groups += [(g, INITS_LATER[g]) for g in later]
    specs = {}
    if wave3:
        shards = [] if later else [(chr(ord("a") + i), s)
                                   for i, s in enumerate(shard(INITS_W3, cells_legs))]
        for suffix, inits in shards + groups:
            ref = suffix in REFS_GROUPS
            name = f"ft-legs-{'baseline' if ref else 'w3'}-{suffix}-raunav"
            cells = cells_legs(inits)
            script = legs_w3(inits, name)
            specs[f"job-{name}.yaml"] = job(
                name, _fill(robust_script(script, name) if robust(name) else script, pin, inits=inits),
                **_retry_kw(name, gpu_refs if ref else gpu),
                header=h + (_refs_note(name) if ref else "")
                         + f"  # WAVE 3 of the fine-tuning legs, shard {suffix}: wave 2's script over the\n"
                           "  # checkpoints wave 2 does not cover, ONE fine-tuning seed per pretrained\n"
                           "  # checkpoint (the pretraining seed is the unit of replication), same tree.\n"
                           f"  # inits: {' '.join(n for n, *_ in inits)}\n"
                           f"  # {len(cells)} fine-tunes, ~{math.fsum(cost_h(c) for c in cells):.0f} GPU-h. "
                           "Per-cell mkdir lock; per-shard halt markers.\n")
    if bench_v2:
        shards = [] if later else [(chr(ord("a") + i), s)
                                   for i, s in enumerate(shard(INITS_BENCH_V2, cells_bench))]
        for suffix, inits in shards + groups:
            ref = suffix in REFS_GROUPS
            name = f"ft-legs-bench-{'baseline' if ref else 'v2'}-{suffix}-raunav"
            cells = cells_bench(inits)
            script = legs_bench_v2(inits, name)
            specs[f"job-{name}.yaml"] = job(
                name, _fill(robust_script(script, name) if robust(name) else script, pin, inits=inits),
                **_retry_kw(name, gpu_refs if ref else {**gpu, "exclude_hosts": BAD_NODES + LOST_GPU_NODES}),
                header=h + (_refs_note(name) if ref else "")
                         + f"  # BENCHMARKS v2, shard {suffix}: top tagging and quark/gluon at the\n"
                           "  # published recipe (20 epochs, 1e-4 trunk / 5e-3 head, constant LR,\n"
                           "  # weight decay 0.01), one fine-tuning seed per pretrained checkpoint,\n"
                           "  # three for scratch; wave 2's prune, 20k validation at N <= 1e4 and\n"
                           "  # loop order; the Herwig read-out on every q/g cell. Supersedes\n"
                           "  # job-ft-legs-bench-raunav.yaml, which never ran.\n"
                           f"  # inits: {' '.join(n for n, *_ in inits)}\n"
                           f"  # {len(cells)} fine-tunes, ~{math.fsum(cost_h(c) for c in cells):.0f} GPU-h.\n")
        if not later:
            specs["job-ft-stage-qg-herwig-raunav.yaml"] = job(
                "ft-stage-qg-herwig-raunav", _fill(STAGE_HERWIG, pin), gpu=False, cpu="4",
                memory="32Gi", shm="4Gi", backoff=1, pin=pin,
                header=h + "  # Stage the Herwig 7.1 quark/gluon test set (generator shift). CPU.\n"
                           "  # Two chunks of Zenodo 3066475: ~0.2 GB downloaded, ~0.4 GB written.\n"
                           "  # Run BEFORE any bench-v2 shard; they refuse to start without it.\n")
    if bench_v3:
        for i, inits in enumerate(shard(INITS_BENCH_V3, cells_bench_v3)):
            name = f"ft-legs-bench-v3-last-{chr(ord('a') + i)}-raunav"
            cells = cells_bench_v3(inits)
            script = legs_bench_v3_last(inits, name)
            specs[f"job-{name}.yaml"] = job(
                name, _fill(robust_script(script, name) if robust(name) else script, pin, inits=inits),
                **_retry_kw(name, {**gpu, "exclude_hosts": BAD_NODES + LOST_GPU_NODES}),
                header=h + (_retry_note(name) if robust(name) else "")
                         + "  # BENCHMARKS v3, LAST EPOCH: the 40 cells behind C2 and C3 (20 granularity\n"
                           "  # models x top and q/g, fine-tuning seed 1, full training set), rerun\n"
                           "  # with bench v2's script and scored at BOTH the last epoch (PRESPEC 2.8,\n"
                           "  # features_last/) and the best-validation epoch (features/). Bench v2\n"
                           "  # kept only the best epoch, so the registered rule was not computable.\n"
                           f"  # inits: {' '.join(n for n, *_ in inits)}\n"
                           f"  # {len(cells)} fine-tunes, ~{math.fsum(cost_h(c) for c in cells):.0f} GPU-h. Root {BENCH_V3_ROOT}.\n")
    return specs


def _tag_index(pin: str) -> int:
    m = re.fullmatch(r"mtx-s1\.(\d+)", pin)
    if not m:
        raise SystemExit(f"FATAL: {pin!r} is not an mtx-s1.<n> tag")
    return int(m.group(1))


# What a baseline spec's tag must carry: the builder that wrote the recipe, and
# the two in-pod scripts whose flags the self-supervised cells call.
REFS_NEEDED = {"scripts/build_ft_jobs.py": "MPM_LR_MULT",
               "experiments/FT/mpm_init.py": "N_FRESH",
               "experiments/FT/smoke_checks.py": "--fresh-prefix"}


# What a v2 spec's tag must carry: the builder of the held-out subsets and the
# resolver / verifier every v2 job calls; the fine-tuning specs also the sha256
# record they verify against.
V2_SUBSETS_NEEDED = {"experiments/FT/make_subsets.py": "def build_jc2v2",
                     "experiments/FT/ft_v2.py": "def cmd_hash"}
V2_NEEDED = {"experiments/FT/make_subsets.py": "def build_jc2v2",
             "experiments/FT/ft_v2.py": "def window_best",
             "experiments/FT/cell_resume.py": "def lock",
             "experiments/FT/ft_weaver.py": "exact validation metric",
             "experiments/FT/gpu_probe.py": "def main",
             "experiments/FT/slim_outputs.py": "def slim_pred",
             V2_SHA_TABLE: '"files"'}
# What the leg1_188 / top-check specs' tag must carry: the v2 fine-tuning's scripts and record,
# the 188-class data config, and the read-out's 188-class path.
V2_LEG188_NEEDED = {**V2_NEEDED, V2_LEG188_DATA: "-o num_classes 188",
                    "experiments/FT/leg1_metrics.py": "--probe-labels"}
# ...and the from-scratch seeds on subset s1 and the 50-epoch leg-2 check's: the v2 fine-tuning's
# scripts and record, and eval_arm's tie, which their leg2_metrics.py --macro-auc runs.
V2_EXTRA_NEEDED = {**V2_NEEDED, **EVAL_ARM_TIE}


def verify_pin(pin: str, not_yet_tagged: bool, needed: dict = REFS_NEEDED) -> None:
    """The pod clones a TAG, so check the tag's tree (scripts/build_anomaly_jobs.py
    and build_aoj_jobs.py): a tag that does not exist yet is refused unless it is
    declared with --pin-not-yet-tagged, and then the working tree is checked."""
    tagged = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "-q", "--verify",
                             f"refs/tags/{pin}"], capture_output=True).returncode == 0
    if not tagged and not not_yet_tagged:
        sys.exit(f"FATAL: tag {pin} does not exist. Pass --pin-not-yet-tagged if it is about "
                 "to be created on the commit carrying these specs, and create it BEFORE "
                 "applying any of them.")
    for path, flag in needed.items():
        text = ((ROOT / path).read_text() if not tagged else subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{pin}:{path}"], capture_output=True, text=True).stdout)
        if flag not in text:
            sys.exit(f"FATAL: {path} {'in the working tree' if not tagged else 'at ' + pin} has no {flag}")
    if not tagged:
        print(f"WARNING: tag {pin} DOES NOT EXIST YET. Create it on a commit carrying "
              f"{', '.join(needed)} before applying any spec that clones it.")


def plan(later: list | None = None) -> str:
    """Cell counts and expected GPU-hours per shard, for the launch note."""
    lines = []
    for what, inits, cells_of in (("wave 3", INITS_W3, cells_legs),
                                  ("bench v2", INITS_BENCH_V2, cells_bench)):
        total = 0.0
        for i, s in enumerate(shard(inits, cells_of)):
            cells = cells_of(s)
            h = math.fsum(cost_h(c) for c in cells)
            total += h
            lines.append(f"{what} shard {chr(ord('a') + i)}: {len(s):2d} inits "
                         f"{len(cells):3d} cells {h:6.1f} GPU-h  "
                         f"[{' '.join(n for n, *_ in s)}]")
        lines.append(f"{what} total: {len(cells_of(inits))} cells {total:.1f} GPU-h")
    for g in later or []:
        for what, cells_of in (("wave 3", cells_legs), ("bench v2", cells_bench)):
            cells = cells_of(INITS_LATER[g])
            lines.append(f"{what} later {g}: {len(cells)} cells "
                         f"{math.fsum(cost_h(c) for c in cells):.1f} GPU-h")
    return "\n".join(lines)


def _fill(script: str, pin: str, inits=None) -> str:
    # Waves 1 and 2 emit `name:ckpt:K` and loop over the global FT_SEEDS; wave
    # 3 and the v2 benchmarks emit `name:ckpt:K:s1,s2,..` -- the seeds travel
    # with the init. The first form is what the launched specs carry.
    if inits is None:
        init_str = " ".join(f"{n}:{c}:{k}" for n, c, k, _ in INITS)
    else:
        init_str = " ".join(f"{n}:{c}:{k}:{','.join(map(str, ss))}" for n, c, k, ss in inits)
    return (script
            .replace("__TEST2M__", test2m_list())
            .replace("__INITS__", init_str)
            .replace("__SIZES__", " ".join(str(s) for s in SIZES))
            .replace("__FT_SEEDS__", " ".join(str(s) for s in FT_SEEDS))
            .replace("__E0__", str(EPOCHS[1_000]))
            .replace("__S0__", str(SAMPLES_PER_EPOCH[1_000]))
            .replace("__E1__", str(EPOCHS[10_000]))
            .replace("__E2__", str(EPOCHS[100_000]))
            .replace("__E3__", str(EPOCHS[1_000_000]))
            .replace("__LR_PRE__", LR_PRETRAINED)
            .replace("__LR_SCRATCH__", LR_SCRATCH)
            .replace("__LAMBDA__", LAMBDA)
            .replace("__JC1_CLASSES__", JC1_CLASSES)
            .replace("__BENCH_EPOCHS__", str(BENCH_EPOCHS))
            .replace("__HEAD_MULT__", str(BENCH_HEAD_MULT))
            .replace("__BENCH_SETS__", " ".join(BENCH_SETS))
            .replace("__NMAX_REPS__", " ".join(str(r) for r in NMAX_REPS))
            .replace("__SOPHON_SHA256__", SOPHON_SHA256))


def build(pin: str, wave2: bool = False, wave3: bool = False, bench_v2: bool = False,
          later: list | None = None, bench_v3: bool = False, v2_subsets: bool = False,
          v2: bool = False, headroom_gb: float | None = None, only: list | None = None,
          v2_pretraining_done: bool = False, v2_extraction_done: bool = False,
          v2_readouts: bool = False, v2_trial_readouts: bool = False,
          v2_leg188: bool = False, v2_extra: bool = False) -> dict[str, str]:
    h = "  # GENERATED by scripts/build_ft_jobs.py -- do not hand-edit. Regenerate.\n  #\n"
    specs = {
        "job-ft-subsets-jc2-raunav.yaml": job(
            "ft-subsets-jc2-raunav", _fill(SUBSETS_JC2, pin), gpu=False, cpu="4",
            memory="48Gi", shm="4Gi", backoff=1, pin=pin,
            header=h + "  # Nested fine-tuning subsets from JetClass-II (leg 1). CPU. ~1.5M-row\n"
                       "  # pool per seed held in memory, hence 48Gi.\n"),
        "job-ft-subsets-jc1-raunav.yaml": job(
            "ft-subsets-jc1-raunav", _fill(SUBSETS_JC1, pin), gpu=False, cpu="4",
            memory="32Gi", shm="4Gi", backoff=1, pin=pin,
            header=h + "  # Nested fine-tuning subsets from JetClass-I (leg 2). CPU.\n"),
        "job-ft-subsets-bench-raunav.yaml": job(
            "ft-subsets-bench-raunav", _fill(SUBSETS_BENCH, pin), gpu=False, cpu="4",
            memory="64Gi", shm="4Gi", backoff=1, pin=pin,
            header=h + "  # Nested subsets for the two published benchmarks, top and q/g\n"
                       "  # (legs 3 and 4). CPU. q/g N_max is its whole 1.6M-jet training\n"
                       "  # split, held in memory and then COPIED by the shuffle, so the\n"
                       "  # peak is roughly twice the pool: 64Gi, not the 48Gi that sizes\n"
                       "  # the 1.2M-row JetClass-II job.\n"),
        "job-ft-legs-bench-raunav.yaml": job(
            "ft-legs-bench-raunav", _fill(LEGS_BENCH, pin), gpu=True, cpu="4",
            memory="88Gi", shm="8Gi", backoff=50, pin=pin,
            header=h + "  # LEGS 3 AND 4 -- the two PUBLISHED benchmarks (top tagging and\n"
                       "  # EnergyFlow quark/gluon). The recipe is the benchmark's, not ours\n"
                       "  # (docs/PRD_PLAN.md 4.1): 20 epochs, trunk 1e-4 with the head at\n"
                       "  # 50x = 5e-3, CONSTANT lr, weight decay 0.01. weaver's default\n"
                       "  # scheduler is flat+decay, which would anneal and quietly make the\n"
                       "  # row incomparable to the community table, so --lr-scheduler none\n"
                       "  # is explicit. Top additionally takes 9 head re-inits at N_max.\n"),
        "job-ft-smoke-raunav.yaml": job(
            "ft-smoke-raunav", _fill(SMOKE, pin), gpu=False, cpu="4", memory="32Gi",
            shm="4Gi", backoff=0, pin=pin,
            header=h + "  # CPU SMOKE, run and read BEFORE any GPU job in this wave starts:\n"
                       "  # the hybrid mass loop on the image's weaver, both fine-tune paths\n"
                       "  # (load + head exclusion + readout), the subset writers, and the\n"
                       "  # released checkpoint, all on a few thousand jets. Prints SMOKE PASS.\n"),
        "job-ft-legs-raunav.yaml": job(
            "ft-legs-raunav", _fill(LEGS, pin), gpu=True, cpu="4", memory="88Gi",
            shm="8Gi", backoff=50, pin=pin,
            header=h + "  # THE FINE-TUNING LEGS (DECISIONS_PENDING item 14): every (init, N,\n"
                       "  # seed) of leg 1 then leg 2 in ONE pod on ONE GPU, sequential and\n"
                       "  # resumable per fine-tune. backoffLimit 50 for the same reason the\n"
                       "  # training jobs carry it: the queue reaps Pending pods.\n"
                       "  # Memory 88Gi, as the MTX training arms: at N=1e6 the subset is\n"
                       "  # ONE file, so weaver caps the train loader at one worker and its\n"
                       "  # async prefetch holds a second copy of the same 1e6 jets. CLAUDE.md\n"
                       "  # section 8's measured band is 35-58 GB for ~1.6M jets in flight and\n"
                       "  # records 64Gi OOM-killing g1-r16q1-lr5e4; this is ~2.2M in flight.\n"
                       "  # 31 of 37 us-west 3090 nodes allocate >= 88Gi (measured 2026-09-05).\n"
                       "  # Storage: ~250 GB on /data over the wave; space_ok guards every\n"
                       "  # fine-tune at CLAUDE.md's 85% line.\n"),
    }
    if wave2:
        # Emit ONLY the wave-2 specs, so a --wave2 run can never write a wave-1
        # file even by accident.
        bodies = {"SUBSETS_JC2": SUBSETS_JC2, "SUBSETS_JC1": SUBSETS_JC1}
        specs = {
            fn: job(jobname, _fill(bodies[body], pin), gpu=False, cpu="4",
                    memory=mem, shm="4Gi", backoff=1, pin=pin,
                    header=h + f"  # WAVE 2 subset rebuild -- {what}. CPU.\n"
                               "  # Adds the N=1e3 point (item 25) to the grid already on disk.\n"
                               "  # make_subsets.py grows DOWNWARD: every existing subset is kept\n"
                               "  # byte-identical, so this does not invalidate wave 1.\n"
                               "  # New name, not a repin of job-ft-subsets-*-raunav: that spec is\n"
                               "  # the provenance record for the subsets already built.\n")
            for fn, (jobname, body, mem, what) in W2_SUBSETS.items()
        }
        specs["job-ft-legs-w2-raunav.yaml"] = job(
            "ft-legs-w2-raunav", _fill(legs_w2(), pin), gpu=True, cpu="4",
            memory="88Gi", shm="8Gi", backoff=50, pin=pin, exclude_hosts=BAD_NODES,
            header=h + "  # WAVE 2 of the fine-tuning legs (item 33, option A, PI-approved).\n"
                       "  # 6 inits x 4 sizes x 3 seeds x 2 legs = 144 fine-tunes, ~145 GPU-h.\n"
                       "  #\n"
                       "  # THREE THINGS DIFFER FROM WAVE 1, and all three are the point:\n"
                       "  #  (1) ParT's published recipe -- head at 50x the trunk via lr_mult,\n"
                       "  #      weight decay 0.01 -- so the legs, our own LR sweep and the\n"
                       "  #      paper we compare against are finally ONE protocol. Item 32\n"
                       "  #      found wave 1 passed neither, so at a nominal 1e-4 the sweep's\n"
                       "  #      fresh head ran at 5e-3 and the legs' at 1e-4, a factor of 50.\n"
                       "  #  (2) The LAST-epoch checkpoints (item 18). Wave 1 loaded\n"
                       "  #      net_best_epoch_state.pt, i.e. epochs 74/64/76/78 -- a pilot.\n"
                       "  #  (3) N=1e3 is in the grid (item 25). Run the w2 subset rebuild\n"
                       "  #      FIRST or the first N=1e3 cell dies on a missing parquet.\n"
                       "  #\n"
                       "  # OUTPUT ROOT IS /data/results/ft/w2. Wave 1's 108 cells are keyed by\n"
                       "  # the same init names and sizes, so a shared root would make every\n"
                       "  # wave-2 cell hit `[ -f DONE ]` and skip. Wave 1 is untouched and the\n"
                       "  # two are reported side by side as the curve.\n")
    if v2_subsets or v2:
        # ONLY the v2 specs.
        specs = _v2_specs(pin, v2_subsets, v2, headroom_gb, only, v2_pretraining_done,
                          v2_extraction_done)
        for name, text in specs.items():
            left = re.findall(r"__[A-Z0-9_]+__", text)
            assert not left, f"{name}: unfilled {sorted(set(left))}"
    elif v2_readouts:
        specs = _v2_readout_specs(pin)
    elif v2_trial_readouts:
        specs = dict(v2_trial_readout(leg, PIN_V2_TRIAL[leg]) for leg in V2_READOUT_LEGS)
    elif v2_leg188:
        specs = v2_leg188_specs(pin)
        for name, text in specs.items():
            left = re.findall(r"__[A-Z0-9_]+__", text)
            assert not left, f"{name}: unfilled {sorted(set(left))}"
    elif v2_extra:
        specs = v2_extra_specs(pin)
        for name, text in specs.items():
            left = re.findall(r"__[A-Z0-9_]+__", text)
            assert not left, f"{name}: unfilled {sorted(set(left))}"
    elif wave3 or bench_v2 or bench_v3:
        # ONLY the new specs, so a --wave3 / --bench-v2 run can never rewrite a
        # launched wave-1 or wave-2 file.
        specs = _new_specs(pin, wave3, bench_v2, later, bench_v3)
        for name, text in specs.items():
            left = re.findall(r"__[A-Z0-9_]+__", text)
            assert not left, f"{name}: unfilled {sorted(set(left))}"
    for name, text in specs.items():
        d = yaml.safe_load(text)
        assert d["metadata"]["name"].endswith("-raunav"), name
        args = d["spec"]["template"]["spec"]["containers"][0]["args"][0]
        assert 'git clone --depth 1 --branch "${REPO_REF}"' in args, name
        for tok in ("__TEST2M__", "__INITS__", "__SIZES__", "__E0__", "__S0__", "__E1__", "__LAMBDA__", "__SOPHON_SHA256__"):
            assert tok not in args, f"{name}: {tok} unfilled"
        assert "--checkpoint models/" not in args, f"{name}: the released checkpoint is not in a clone"
        if name in ("job-ft-smoke-raunav.yaml", "job-ft-legs-raunav.yaml"):
            assert 'curl -fsSL -o "${SOPHON}"' in args and 'sha256sum "${SOPHON}"' in args, name
    return specs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", default=PIN)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--kin-full", metavar="TAG", help="emit ONLY the kinematic-only full-set top spec at TAG")
    ap.add_argument("--ssl-full", metavar="TAG", help="emit ONLY the self-supervised full-set top and q/g specs at TAG")
    # A spec on disk can carry edits this generator does not know about: the node
    # exclusions scripts/exclude_node.py appends, a raised attempt_ok threshold, a
    # provenance note, a pin moved past the generator's default. Regenerating the
    # whole set silently reverts them -- it did, to job-ft-legs on 2026-09-07,
    # dropping REPO_REF from mtx-s1.11 to mtx-s1.10 while that job was running.
    # Name what to write when only one spec is meant to change.
    ap.add_argument("--only", nargs="+", metavar="NAME",
                    help="write only these spec files (substring match on the name)")
    ap.add_argument("--wave2", action="store_true",
                    help="emit ONLY the wave-2 subset rebuild specs, under new names")
    ap.add_argument("--repin", action="store_true",
                    help="allow moving REPO_REF on specs whose jobs may have run")
    ap.add_argument("--wave3", action="store_true",
                    help=f"emit ONLY the five wave-3 shards (pin {PIN_W3})")
    ap.add_argument("--bench-v2", action="store_true",
                    help=f"emit ONLY the five bench-v2 shards + the Herwig staging (pin {PIN_W3})")
    ap.add_argument("--bench-v3-last", action="store_true",
                    help="emit ONLY the bench-v3 last-epoch shards: C2 and C3's 40 cells, "
                         "scored at the last and the best-validation epoch")
    ap.add_argument("--later", nargs="+", choices=sorted(INITS_LATER), metavar="GROUP",
                    help="with --wave3/--bench-v2: emit the not-yet-launchable group(s) "
                         f"{sorted(INITS_LATER)} instead of the shards")
    ap.add_argument("--v2-subsets", action="store_true",
                    help=f"emit ONLY the v2 JetClass-II subset staging job (pin {PIN_V2_SUBSETS})")
    ap.add_argument("--v2", action="store_true",
                    help=f"emit ONLY the v2 fine-tuning specs (pin {PIN_V2}); needs {V2_SHA_TABLE}")
    ap.add_argument("--headroom-gb", type=float,
                    help="with --v2: GB below /data's 85%% line (df in a pod); specs that do not fit are refused")
    ap.add_argument("--v2-pretraining-done", action="store_true",
                    help="with --v2: v2 pretraining has finished, so its reserve is no longer held back")
    ap.add_argument("--v2-extraction-done", action="store_true",
                    help="with --v2: the v2 extraction has finished, so it is in df and no longer held back")
    ap.add_argument("--v2-readouts", action="store_true",
                    help=f"emit ONLY the v2 read-out specs (pin {PIN_V2_READOUT}), alone")
    ap.add_argument("--v2-ref-v100", action="store_true",
                    help="emit ONLY the V100 reruns of the from-scratch references (V2_REF_SRC), each at "
                         "the pin of the spec it reruns")
    ap.add_argument("--v2-trial-readouts", action="store_true",
                    help=f"emit ONLY the read-outs of the runs finished before the split (pins {PIN_V2_TRIAL}) "
                         f"and {V2_TRIAL_EXPECTED}, alone")
    ap.add_argument("--v2-leg188", action="store_true",
                    help=f"emit ONLY leg1_188 and the top-tagging recipe check, two Indexed Jobs and their "
                         f"read-outs (pins {PIN_V2_LEG188} and {PIN_V2_LEG188_READOUT}), alone")
    ap.add_argument("--v2-extra", action="store_true",
                    help="emit ONLY the from-scratch seeds 2-3 on subset s1 and the 50-epoch leg-2 check, "
                         f"two Indexed Jobs and their read-outs (pin {PIN_V2_EXTRA}), alone")
    ap.add_argument("--plan", action="store_true",
                    help="print cells and expected GPU-hours per shard, write nothing")
    ap.add_argument("--pin-not-yet-tagged", action="store_true",
                    help=f"the baseline groups {sorted(REFS_GROUPS)} pin {PIN_REFS}, tagged after "
                         "the commit: check the working tree instead of the tag")
    args = ap.parse_args()
    if args.kin_full:
        name, text = kin_full_spec(args.kin_full)
        (OUT_DIR / f"job-{name}.yaml").write_text(text)
        print(OUT_DIR / f"job-{name}.yaml")
        return 0
    if args.ssl_full:
        # their own folder: k8s/job-ft-v2-*.yaml are the --v2 generator's (tests/test_ft_v2_finetune_specs.py)
        (OUT_DIR / "ssl").mkdir(exist_ok=True)
        for name, text in ssl_full_specs(args.ssl_full).items():
            ssl_guards.check(args.ssl_full, text)
            (OUT_DIR / "ssl" / f"job-{name}.yaml").write_text(text)
            print(OUT_DIR / "ssl" / f"job-{name}.yaml")
        return 0
    if args.plan:
        print(plan(args.later))
        return 0
    if args.later and not (args.wave3 or args.bench_v2):
        sys.exit("FATAL: --later needs --wave3 and/or --bench-v2")
    if args.v2_readouts and (args.v2 or args.v2_subsets or args.wave2 or args.wave3 or args.bench_v2
                             or args.bench_v3_last):
        sys.exit("FATAL: --v2-readouts is emitted alone; it pins its own tag")
    refs = set(args.later or []) & REFS_GROUPS
    if refs and args.pin == PIN:
        args.pin = PIN_REFS
    if (args.wave3 or args.bench_v2 or args.bench_v3_last) and args.pin == PIN:
        args.pin = PIN_W3
    if refs:
        verify_pin(args.pin, args.pin_not_yet_tagged)
    if args.v2_subsets or args.v2:
        if args.pin == PIN:
            args.pin = PIN_V2 if args.v2 else PIN_V2_SUBSETS
        verify_pin(args.pin, args.pin_not_yet_tagged,
                   V2_NEEDED if args.v2 else V2_SUBSETS_NEEDED)
    # before --v2-ref-v100, which writes its specs and returns
    if args.v2_extra and (args.v2_leg188 or args.v2_ref_v100 or args.v2_readouts or args.v2_trial_readouts
                          or args.v2 or args.v2_subsets or args.wave2 or args.wave3 or args.bench_v2
                          or args.bench_v3_last):
        sys.exit("FATAL: --v2-extra is emitted alone; it pins its own tag")
    if args.v2_ref_v100:
        if args.pin != PIN or args.only:
            sys.exit("FATAL: --v2-ref-v100 is emitted whole and pins each spec as it ran")
        for name, text in v2_ref_v100_specs().items():
            if not args.check_only:
                (OUT_DIR / name).write_text(text)
            ref = re.search(r'REPO_REF\n\s+value: "([^"]+)"', text).group(1)
            print(f"{name:34s} {'checked' if args.check_only else 'written'} (pin {ref})")
        return 0
    if args.v2_trial_readouts and (args.v2_readouts or args.v2 or args.v2_subsets or args.wave2
                                   or args.wave3 or args.bench_v2 or args.bench_v3_last):
        sys.exit("FATAL: --v2-trial-readouts is emitted alone; it pins its own tag")
    if args.v2_trial_readouts:
        if args.pin != PIN:
            sys.exit("FATAL: --v2-trial-readouts pins each leg itself (PIN_V2_TRIAL)")
        if not args.check_only:
            (ROOT / V2_TRIAL_EXPECTED).write_text(json.dumps(v2_trial_expected_cells(), indent=1) + "\n")
            print(f"{V2_TRIAL_EXPECTED} written")
        for leg, pin in PIN_V2_TRIAL.items():
            verify_pin(pin, args.pin_not_yet_tagged, {**V2_TRIAL_NEEDED, **(EVAL_ARM_TIE if leg == "leg2" else {})})
    if args.v2_readouts:
        if args.pin == PIN:
            args.pin = PIN_V2_READOUT
        verify_pin(args.pin, args.pin_not_yet_tagged, V2_READOUT_NEEDED)
    if args.v2_leg188:
        if (args.v2_readouts or args.v2_trial_readouts or args.v2 or args.v2_subsets or args.wave2
                or args.wave3 or args.bench_v2 or args.bench_v3_last):
            sys.exit("FATAL: --v2-leg188 is emitted alone; it pins its own tag")
        if args.pin == PIN:
            args.pin = PIN_V2_LEG188
        verify_pin(args.pin, args.pin_not_yet_tagged, V2_LEG188_NEEDED)
        verify_pin(PIN_V2_LEG188_READOUT, args.pin_not_yet_tagged, V2_LEG188_NEEDED)
    if args.v2_extra:
        if args.pin == PIN:
            args.pin = PIN_V2_EXTRA
        verify_pin(args.pin, args.pin_not_yet_tagged, V2_EXTRA_NEEDED)
    specs = build(args.pin, wave2=args.wave2, wave3=args.wave3, bench_v2=args.bench_v2,
                  later=args.later, bench_v3=args.bench_v3_last,
                  v2_subsets=args.v2_subsets, v2=args.v2, headroom_gb=args.headroom_gb,
                  v2_pretraining_done=args.v2_pretraining_done,
                  v2_extraction_done=args.v2_extraction_done, v2_readouts=args.v2_readouts,
                  v2_trial_readouts=args.v2_trial_readouts, v2_leg188=args.v2_leg188,
                  v2_extra=args.v2_extra,
                  only=args.only if args.v2 else None)
    if args.v2 and not args.check_only:
        (ROOT / V2_EXPECTED).write_text(json.dumps(v2_expected_cells(), indent=1) + "\n")
        print(f"{V2_EXPECTED} written")
    if args.only:
        keep = {n: t for n, t in specs.items() if any(k in n for k in args.only)}
        missing = [k for k in args.only if not any(k in n for n in specs)]
        if missing:
            sys.exit(f"FATAL: --only matched nothing for {missing}; have {sorted(specs)}")
        specs = keep
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # REPIN GUARD. A bare run of this script regenerates EVERY spec, including
    # those of jobs that have already run or are running -- silently moving
    # their REPO_REF to the current PIN, reverting hand-edits applied after
    # generation, and (for the legs) swapping the checkpoints under 20 results
    # already on disk. The spec is part of the provenance record
    # (docs/RECORD.md), so rewriting it detaches a completed run from the code
    # that produced it. Regenerating one spec is what --only is for.
    if not args.check_only:
        blocked = []
        for name, text in specs.items():
            p = OUT_DIR / name
            if not p.exists():
                continue
            old = re.search(r'REPO_REF\n\s+value: "([^"]+)"', p.read_text())
            new = re.search(r'REPO_REF\n\s+value: "([^"]+)"', text)
            if old and new and old.group(1) != new.group(1):
                blocked.append(f"  {name}: {old.group(1)} -> {new.group(1)}")
        if blocked and not args.repin:
            sys.exit("FATAL: this would move the pin on specs whose jobs may "
                     "already have run:\n" + "\n".join(blocked) +
                     "\nRegenerate just the spec you mean with --only <name>, "
                     "or pass --repin if you really mean to move all of them.")
    for name, text in specs.items():
        if not args.check_only:
            (OUT_DIR / name).write_text(text)
        ref = re.search(r'REPO_REF\n\s+value: "([^"]+)"', text)
        print(f"{name:34s} {'checked' if args.check_only else 'written'} (pin {ref.group(1) if ref else args.pin})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
