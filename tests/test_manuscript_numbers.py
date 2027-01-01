"""The manuscript may not contain a number the generator did not produce.

docs/PLAN.md block G and the project plan both promise this: "The table
generator is the only writer of manuscript numbers; a test fails if the
manuscript contains a number it did not produce." Without it, the provenance
chain stops at `results_generated.tex` -- every macro in that file carries its
source file, the path inside it and a sha256, and then a person types "about
1300" into a sentence and none of that machinery is load-bearing any more.

The rule enforced here: every numeric literal in hand-written manuscript prose
is either (a) a `\\ProbeFoo`-style macro from the generator, or (b) listed in
ALLOWED below with a reason. Number words are prose (user 2026-12-15, RW-T 1:
the check on numbers in words is deleted). Generated files are exempt because they ARE the
provenance; they are checked by tests/test_make_tables.py instead.

Deliberately a literal scan rather than a LaTeX parse. A parser would need to
be right about `\\newcommand`, `siunitx` and verbatim to be trusted, and a scan
that is occasionally too strict costs one line in ALLOWED, while a parser that
is occasionally too lax costs the thing the test exists to prevent.
"""
import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
JOURNAL = REPO / "paper" / "journal"

# Files the generator writes. Their numbers ARE the provenance record.
# Files the generator writes, as paths relative to paper/journal. Their numbers
# ARE the provenance record. Paths, not directories: exempting all of tables/
# would exempt a hand-written table dropped in there, and nothing would notice.
GENERATED = {"results_generated.tex",
             "tables/probes_linear.tex",
             "tables/probes_mlp.tex",
             "tables/usecase_survival.tex",
             "tables/finetuning_wave1.tex",
             "tables/label_recovery.tex",
             "tables/random_control.tex",
             "tables/finetune.tex",
             "tables/finetune_accuracy.tex",
             "tables/anomaly.tex",
             "tables/mass.tex",
             "tables/realdata.tex",
             "tables/finetune_recipe.tex",
             "tables/appendix_levels.tex",
             "tables/appendix_vocabulary.tex",
             "tables/appendix_tasks.tex",
             "tables/anomaly_per_run.tex",
             # the MLST results (experiments/FIGS/mlst_results.py)
             "tables/mlst_probes.tex", "tables/mlst_probes_n.tex", "tables/mlst_pairs.tex",
             "tables/mlst_pair_auc.tex",       # PI 2026-11-23 (LEDGER DL-R #4): the pair AUCs behind the text's ratios
             "tables/mlst_sculpt_main.tex",    # PI 2026-11-23 (LEDGER CS-2b): the sculpting the text states, with its floor
             "tables/mlst_mass.tex", "tables/compute.tex",
             "tables/mlst_ft.tex", "tables/mlst_ft_rej.tex",
             "tables/mlst_mlp.tex", "tables/mlst_fill.tex", "tables/mlst_fill_main.tex", "tables/mlst_jc1_class_auc.tex", "tables/mlst_sculpt.tex",
             "tables/mlst_boot.tex", "tables/mlst_bench_top.tex", "tables/mlst_bench_qg.tex",
             "tables/mlst_jetclass.tex", "tables/mlst_xbx.tex",
             # Phase B (2026-11-02): the new paper's main and appendix tables
             "tables/mlst_balance.tex", "tables/mlst_bn.tex", "tables/mlst_per_class.tex",
             "tables/mlst_mass_detail.tex", "tables/mlst_per_run.tex", "tables/mlst_xbx_rej.tex",
             "tables/mlst_partrepro.tex", "tables/mlst_lrsweep.tex", "tables/mlst_inputs.tex",
             "tables/mlst_jetclass_all.tex", "tables/mlst_jetclass_nbkg.tex", "tables/mlst_jetclass_probe.tex",
             "tables/mlst_rand_prong.tex",
             # 2026-11-07: the coarse targets, the QCD heavy-flavor subclasses, the sculpting bootstrap
             "tables/mlst_coarse.tex", "tables/mlst_qcdhf.tex", "tables/mlst_sculpt_boot.tex",
             # 2026-11-12 (PI): every value of Figs. 2 and 3, the tables split out of JetClass and quark/gluon, and the
             # supplement's whole copies of the trimmed appendix tables
             "tables/mlst_summary.tex", "tables/mlst_jetclass_rej.tex", "tables/mlst_bench_qg_herwig.tex",
             "tables/mlst_probes_full.tex", "tables/mlst_pairs_full.tex", "tables/mlst_coarse_full.tex",
             "tables/mlst_qcdhf_full.tex", "tables/mlst_fill_full.tex",
             # 2026-11-12 (PI, the table fix): the comparison with published models and the other label sets' rows
             "tables/mlst_published.tex", "tables/mlst_labelsets.tex",
             # 2026-11-13 (PI, the final figures and tables): the AUC of the headline family, the mass-effect summary,
             # the supplement's whole training-size tables and the X->bs closest-class table
             "tables/mlst_summary_auc.tex", "tables/mlst_masseffect.tex", "tables/mlst_probes_n_full.tex",
             # 2026-11-25: tables mlst_results writes (PLACEHOLDERS, LONGTABLES) that this list lacked; generated, not hand-typed
             "tables/mlst_jc1_class_auc_full.tex", "tables/mlst_labelsets_full.tex", "tables/mlst_randparts.tex",
             "tables/mlst_sculpt_full.tex", "tables/mlst_sets.tex", "tables/mlst_summary_auc_full.tex",
             "tables/mlst_ft_full.tex", "tables/mlst_xbx_node.tex",
             # 2026-11-13, round 2: every point of the jet-pT figures and the JetClass confusion percentages. Round 3
             # (L18): the jet-pT values are data_release/jet_pt_bins.csv and mlst_pt_bins.tex is no longer written;
             # it stays listed while the old file is on disk (deleting it is the PI's), so the scan does not read it
             "tables/mlst_pt_bins.tex", "tables/mlst_jc1_conf.tex",
             # PI 2026-11-23 (LEDGER SP-9): the tested-differences table, and the data release's copies of the per-run
             # compute rows and of the MLP table with each random partition
             "tables/mlst_tests.tex", "tables/compute_full.tex", "tables/mlst_mlp_full.tex",
             # the review books (experiments/FIGS/make_results_book.py writes them): the gallery's figures with
             # its captions and the generated tables above, for review; not the manuscript, which main.tex inputs
             "results_book.tex", "results_supplement.tex", "results_book_all.tex"}

# Directories of paper/journal that hold no compiled manuscript: draft 89, kept as a source of facts
# only (PI, 2026-11-02), is never compiled, so its typed numbers are not the paper's.
# v2/tables/ holds only what the build writes.
NOT_COMPILED = ("archive/", "v2/tables/")

# Numbers allowed in prose, each with the reason it is not a result.
# A number earns a line here only if it cannot change when a job finishes.
ALLOWED = {
    "0": "LaTeX lengths and counters",
    "1": "LaTeX lengths, counters, \\linewidth fractions, and the 1 of a definition "
         "(1-AUC, x/(1+x), +-1 standard deviation)",
    "2": "column counts in table preambles; the seed labels of the two mass-regression runs (seeds 1 and 2, fixed by design)",
    "5": "column counts in table preambles",
    "10": "font sizes and \\pt lengths",
    "11": "font sizes",
    "12": "font sizes",
    "95": "the confidence level, fixed by docs/STATISTICS.md, not measured",
    "50": "the signal efficiency of the standard working point R50 (ParT, the landscape paper)",
    "30": "the signal efficiency of the standard working point R30 (ParT, the landscape paper)",
    "90": "the signal efficiency of the working point Rej90 of the class pairs (PI 2026-12-01, LEDGER 37 1.3)",
    "68": "the area inside sigma_eff, its definition, fixed by the PRESPEC S7 amendment",
    "15.9": "a quantile level in the definition of the ATLAS resolution, (q84.1 - q15.9)/(2 q50) "
            "(ATL-PHYS-PUB-2024-015), fixed by the definition, not measured",
    "84.1": "a quantile level in the definition of the ATLAS resolution (as 15.9)",
    "10000": "TeX's infinite penalty for widows and clubs in the preamble (checkpoint.tex), a layout setting",
    "5.5": "the version of the AI tool named in the AI disclosure statement of the Acknowledgments (IOP policy; RW-C 3), "
           "not a result",
}

# The phrases of the paper that state a setting of the method, each with the place that fixes it. Only the whole phrase passes.
SETTINGS = {
    # the networks and their training: experiments/MTX/{ParT_sophon_arch_gen,gen_match,mpm_cfm}.py
    r"with 128 components": "the width of the particle tokens", r"a vector of 128": "the class token of the matching branch",
    r"three hidden layers of 512 units": "the head of the matching branch", r"Its output of 64 numbers": "the encoder of the generated particles",
    r"one hidden layer of 256 units": "its head", r"have 512 components": "both heads", r"at most 20 are used for each": "the generated particles of a jet",
    r"$\tau=0.07$": "the matching loss", r"$w=0.4$": "the matching loss", r"$\beta=0.5$": "the matching loss",
    r"\frac17": "the seven continuous features of a masked particle",
    r"2{,}048 jets": "the batch of Sophon++ (arXiv 2612.37540, App. B 1)", r"was trained for 160 epochs on four GPUs": "the same",
    r"dropout rate of 0.1": "the particle-attention blocks", r"is described by 24 features": "the input of the encoder of the generator-level particles",
    r"a weight decay of $10^{-4}$, and a batch size of 4{,}096": "the network that predicts the jet mass (experiments/EVAL/mass_resolution.py)",
    r"initial learning rate of $5\times10^{-4}$ and a weight decay of 0.01": "training from scratch on the resonances (arXiv 2405.12972, App. B 3)",
    # the tests: experiments/XBS/bb_angle.py
    r"hidden layers of 256, 512, and 256 units": "the readout of the opening angle",
    r"simulated with Pythia~8.3~": "version of the generator (arXiv 2405.12972, App. A)", r"generated with Pythia~8.3 alone": "the same", r"for 20 epochs with a batch size of 1{,}024": "the same",
    r"learning rate of $10^{-3}$": "the same", r"$0.1,0.2,\dots,0.9$": "the borders of its ten intervals",
    r"(\eta_1,\phi_1)$ and $(\eta_2,\phi_2)": "the indices of the two bottom quarks",
    # the criterion for a significant difference between two models, 1 and 2
    r"two models, denoted by 1 and 2,": "the indices of the two models", r">3\,s_\Delta": "the criterion", r"s_1^2+s_2^2+s_{\mathrm{test}}^2": "its squares",
    # the samples
    r"between 200 and 2{,}500~GeV": "the momenta of the JetClass-II jets", r"the jet radius of 0.8": "the jet radius of both datasets",
    r"5{,}000 test jets of each type": "the test jets of one of the 188 classes (experiments/FT/roc_points.py)",
    r"between 80\% and 99\%": "the range of bottom efficiencies in which the curves are compared (v2_readouts.big_range)",
    r"10{,}000": "a training size", r"100{,}000": "a training size", r"1{,}000 means that one in a thousand": "the example that explains a rejection",
    r"in the ratio 4:1:1": "the files of JetClass-II for training, validation and testing",
}

# Contexts whose digits are never claims about data.
STRIP = [
    (re.compile(r"(?<!\\)%.*$", re.M), ""),                 # comments
    (re.compile(r"\\(?:label|ref|eqref|cite[a-z]*|input|include|usepackage"
                r"|documentclass|bibliographystyle|bibliography|url|href"
                r"|includegraphics|maybefigure|paperfig|setfigfile|definecolor|newcommand|renewcommand|def)\s*"
                r"(?:\[[^\]]*\])?\s*(?:\{[^{}]*\})+", re.S), " "),
    # a column spec may nest one level of braces: l p{0.45\linewidth}
    (re.compile(r"\\begin\{(?:tabular|array)\}\{(?:[^{}]|\{[^{}]*\})*\}"), " "),
    (re.compile(r"\\[a-zA-Z]+\s*\{[^{}]*\}\s*=\s*[-0-9.]+\s*(?:pt|em|ex|cm|mm|in)"), " "),
    (re.compile(r"-?[0-9.]+\s*(?:pt|em|ex|cm|mm|in|bp|sp)\b"), " "),  # lengths
    (re.compile(r"\[[0-9.]+\\(?:linewidth|textwidth)\]"), " "),   # a figure's printed width, [0.8\linewidth]
    (re.compile(r"\\fontsize\{[\d.]+\}\{[\d.]+\}"), " "),
    (re.compile(r"\\multicolumn\{\d+\}"), " "),                     # a table's column count
    (re.compile(r"\bCIFAR-\d+\b"), " "),                    # dataset names (CIFAR-10, CIFAR-100)
    (re.compile(r"\bGPT-\d\b"), " "),                       # model names (GPT-3)
    (re.compile(r"(?<![\d.])1,\s*\\[lc]?dots\b"), " "),         # index ranges, 1,\dots,N
    # grant numbers in the Acknowledgments (NSF awards of the NRP), identifiers, not results
    (re.compile(r"\bawards?\s+\d{7}(?:,?\s+(?:and\s+)?\d{7})*"), " "),
]

NUMBER = re.compile(r"(?<![A-Za-z\\])-?\d[\d,]*(?:\.\d+)?")

# Macros that hold a ratio of seed means with no error: kept in the generated
# file, never quoted. Every ratio the text quotes is a \Paired... macro, the
# paired geometric mean with its 95 % interval (Sec. 3.5).
RATIO_OF_MEANS = re.compile(r"\\(\w*OmaRatio\w*|Rand(?:Sem)?CostFactor\w*|VcbFactor\w*)")


# Drawings: their digits are TikZ coordinates and lengths, not numbers about data; every count
# they print is a generated macro.
DRAWINGS = {"fig_design.tex", "fig_f1.tex"}   # TikZ coordinates are not results


def manuscript_files() -> list[pathlib.Path]:
    if not JOURNAL.is_dir():
        return []
    return sorted(p for p in JOURNAL.rglob("*.tex")
                  if p.relative_to(JOURNAL).as_posix() not in GENERATED | DRAWINGS
                  and not p.relative_to(JOURNAL).as_posix().startswith(NOT_COMPILED))


def prose_of(path: pathlib.Path) -> str:
    text = path.read_text()
    for phrase in sorted(SETTINGS, key=len, reverse=True):
        text = text.replace(phrase, " ")
    for pattern, repl in STRIP:
        text = pattern.sub(repl, text)
    return text


def test_the_generated_macros_exist_at_all():
    """If this fails, run experiments/FIGS/make_tables.py -- the rest of this
    file would otherwise pass vacuously."""
    gen = JOURNAL / "results_generated.tex"
    assert gen.is_file(), "no results_generated.tex; the table generator has not run"
    assert gen.read_text().count("newcommand") > 100


@pytest.mark.parametrize("path", manuscript_files() or [None])
def test_no_hand_typed_number_in_the_manuscript(path):
    if path is None:
        pytest.skip("no hand-written manuscript yet; the guard binds when there is one")
    bad = []
    prose = prose_of(path)
    for line_no, line in enumerate(prose.splitlines(), 1):
        for m in NUMBER.finditer(line):
            if m.group().lstrip("-") in ALLOWED:
                continue
            bad.append(f"{path.relative_to(REPO)}:{line_no}: {m.group()!r} in {line.strip()[:90]!r}")
    assert not bad, (
        "numbers in the manuscript that the table generator did not produce:\n  "
        + "\n  ".join(bad)
        + "\n\nUse a macro from paper/journal/results_generated.tex, or add the literal to ALLOWED in this "
          "file with the reason it cannot change.")


@pytest.mark.parametrize("path", manuscript_files() or [None])
def test_no_ratio_of_means_is_quoted(path):
    """A ratio of seed means carries no error and is not the point the paired
    interval belongs to; the text quotes the paired ratio instead."""
    if path is None:
        pytest.skip("no hand-written manuscript yet")
    used = sorted(set(RATIO_OF_MEANS.findall(prose_of(path))))
    assert not used, f"{path.relative_to(REPO)} quotes ratios of means: {used}; use \\Paired..."


@pytest.mark.parametrize("path", manuscript_files() or [None])
def test_every_macro_the_manuscript_uses_is_one_the_generator_defines(path):
    """The other half of the same guarantee. A macro that is not defined would
    fail at LaTeX time anyway, but a macro that is defined SOMEWHERE ELSE --
    by hand, in the preamble -- would silently reintroduce a typed number."""
    if path is None:
        pytest.skip("no hand-written manuscript yet")
    gen = (JOURNAL / "results_generated.tex").read_text()
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", gen))
    local = set(re.findall(r"\\(?:new|renew|provide)command\{?\\([A-Za-z]+)\}?",
                           path.read_text()))
    used = set(re.findall(r"\\([A-Za-z]+)", prose_of(path)))
    result_like = {m for m in used
                   if m.startswith(("Probe", "Test", "Recovery", "Bench", "Anomaly",
                                    "Mass", "Aoj", "Survival", "Leg",
                                    "Acc", "Mde", "Pair", "SignAgree", "Tost",
                                    "Trend", "Use", "Vocab", "Design", "Rand", "Ft", "Lit", "Vcb",
                                    "Mlst", "Lp", "Fill", "Sculpt", "Compute"))}
    # NOT "- local": a result macro defined by hand in this file is precisely the
    # hazard named above, so a local definition aggravates it, never excuses it.
    undefined = sorted((result_like - defined) | (result_like & local))
    assert not undefined, (
        f"{path.relative_to(REPO)} uses result macros the generator does not "
        f"define: {undefined}. Regenerate, or correct the name.")


def test_every_setting_is_still_in_the_paper():
    """A phrase that has left the paper leaves the list."""
    text = "".join(p.read_text() for p in manuscript_files())
    assert not [x for x in SETTINGS if x not in text]


def test_the_guard_would_catch_a_typed_number(tmp_path):
    """A guard nobody has seen fail is a guard nobody should trust."""
    f = tmp_path / "fake.tex"
    f.write_text("The rejection reaches 1320 at the headline point.\n")
    found = [m.group() for line in prose_of(f).splitlines()
             for m in NUMBER.finditer(line) if m.group().lstrip("-") not in ALLOWED]
    assert found == ["1320"]



def test_the_guard_does_not_fire_on_a_macro_or_a_comment(tmp_path):
    f = tmp_path / "fake.tex"
    f.write_text("Rejection reaches \\ProbeRejBvcResonantLinearOneeighteight{} here.\n"
                 "% a comment mentioning 1320 must not trip it\n"
                 "\\includegraphics[width=0.8\\linewidth]{figures/probe_ladder_granularity.pdf}\n"
                 "\\cite{Qu2024Sophon}\n")
    found = [m.group() for line in prose_of(f).splitlines()
             for m in NUMBER.finditer(line) if m.group().lstrip("-") not in ALLOWED]
    assert found == [], found


def test_the_archived_draft_is_not_scanned_and_everything_else_is():
    """draft 89 under archive/ is a source of facts, not compiled; a hand-written file anywhere else,
    tables/ included, is scanned (only the exact generated paths are exempt)."""
    rels = {p.relative_to(JOURNAL).as_posix() for p in manuscript_files()}
    assert not any(r.startswith("archive/") for r in rels)
    assert not rels & GENERATED
    on_disk = {p.relative_to(JOURNAL).as_posix() for p in JOURNAL.rglob("*.tex")} if JOURNAL.is_dir() else set()
    assert rels == {r for r in on_disk if r not in GENERATED | DRAWINGS and not r.startswith(NOT_COMPILED)}


def test_every_table_the_generator_writes_is_listed_as_generated():
    """GENERATED in sync with mlst_results.build's outputs: every table name the module can write."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mlst_results_gen", REPO / "experiments/FIGS/mlst_results.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    names = {f"tables/{n}.tex" for _, n, _, _ in m.PLACEHOLDERS} | {f"tables/{n}.tex" for _, n in m.LONGTABLES}
    assert names <= GENERATED, sorted(names - GENERATED)
