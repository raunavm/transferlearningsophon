"""The manuscript may not contain a number the generator did not produce.

docs/PLAN.md block G and the project plan both promise this: "The table
generator is the only writer of manuscript numbers; a test fails if the
manuscript contains a number it did not produce." Without it, the provenance
chain stops at `results_generated.tex` -- every macro in that file carries its
source file, the path inside it and a sha256, and then a person types "about
1300" into a sentence and none of that machinery is load-bearing any more.

The rule enforced here: every numeric literal in hand-written manuscript prose,
digits or a number word ("five", "a quarter"), is either (a) a `\\ProbeFoo`-style
macro from the generator, or (b) listed in ALLOWED (digits) or ALLOWED_WORDS
(phrases) below with a reason. Generated files are exempt because they ARE the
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
NOT_COMPILED = ("archive/",)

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
    "340": "the frozen-feature GPU-hours of Appendix B, from a read-only audit of the job records "
           "(docs/ops/probe_gpuh_1214.txt, 14 Dec 2026), not a build quantity (user 14 Dec plan, step 2)",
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
    (re.compile(r"\bCIFAR-\d+\b"), " "),                    # dataset names (CIFAR-10, CIFAR-100)
    (re.compile(r"\bGPT-\d\b"), " "),                       # model names (GPT-3)
    (re.compile(r"(?<![\d.])1,\s*\\[lc]?dots\b"), " "),         # index ranges, 1,\dots,N
]

NUMBER = re.compile(r"(?<![A-Za-z\\])-?\d[\d,]*(?:\.\d+)?")

# A count spelled out is as much a typed number as its digits: "pretrained five
# times" goes stale exactly like "pretrained 5 times" when a row has two runs.
# The generator emits the word forms the prose needs (\ProbeNSeedsWord,
# \RandNDraws, ...). Macro names spell digits too (\VocabSizeLonesixtwo), but
# inside one word, so the word boundaries never match there.
# Relaxed 2026-10-31 (PI's brief, "macros only for computed results; ordinary words for counts
# and structure: three seeds, two runs, the four levels"): the words one to twelve are prose
# for counts of runs, levels and the like, which the design fixes. Larger number words and
# fractions still read as results and must come from the generator.
NUMBER_WORD = re.compile(
    r"\b(?:thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|hundreds?|"
    r"thousands?|quarters?|half|halves|dozens?)\b", re.I)

# Number words that are structure, not a count of anything run or measured, each
# with the reason it cannot change. Matched as PHRASES and removed before the
# scan, so the allowance never extends to the bare word.
ALLOWED_WORDS = [
    # the PI's words of 2026-11-26 (pi_prose_1126.tex, LEDGER 34) for ratios and round sizes; each is checked by the
    # build (mlst_v2_tables.pi_prose_1126 and mass_macros), which stops when one no longer holds
    (r"\bhalf-filled\b", "a marker style in the caption of Fig. 3 (figures agent, 2026-11-26), not a number"),
    (r"\ba\s+hundred\s+times\s+more\s+jets\b", "pretraining jets against the 10^6 fine-tuning jets, PI ledger 36 A3.8"),
    (r"\babout\s+three\s+quarters\b", "share of the frozen gap fine-tuning recovers (build check, ledger 35)"),
    (r"\bfourfold\b", "1 - AUC of X->bb vs cc, 17 against 188 classes (build check)"),
    (r"\bmore\s+than\s+a\s+third\b", "share of the pretraining gain the coarsest labels give up (build check)"),
    (r"\ba\s+quarter\s+on\s+JetClass\b|\bby\s+about\s+a\s+quarter\b",
     "JetClass share of the pretraining gain and mass-resolution gain (build check)"),
    (r"\b(?:about|at\s+most)\s+half\s+a\s+point\b", "fine-tuned cost of the mass regression (build check)"),
    (r"\bten\s+percentage\s+points\b", "the frozen 188 - 17 loss rounded, the Conclusion"),
    (r"\bloses\s+only\s+about\s+one\b", "the random groupings' frozen loss rounded, the Conclusion"),
    (r"\ba\s+million\s+labeled\s+jets\b", "the fine-tuning set of 10^6 jets in words, the Discussion"),
    (r"\babout\s+a\s+hundred\s+background\s+jets\b", "the passing background count rounded, Results 4.5"),
    (r"\babout\s+half\s+a\s+percentage\s+point\b",
     "the PI's wording for the fine-tuned cost of the mass regression (2026-11-25, LEDGER 30.4)"),
    (r"\bhundreds\s+of\s+fine\s+classes\b",
     "the PI's abstract (2026-11-24, LEDGER RW-9): the order of magnitude of published label sets, not a result"),
    (r"\bfactors\s+of\s+about\s+three\b",
     "the PI's methods sentence (2026-11-21): the spacing of the learning-rate grid, a description of the search"),
    (r"\b(?:one|two|three|four)-(?=[^.;]{0,40}?prong)",
     "prong counts name decay topologies (two-prong, three- and four-prong)"),
    (r"\b(?:two|three|four)-quark\b",
     "parton counts name decay topologies (the four-quark decays X->YY->QQQQ)"),
    (r"\binto\s+four\s+quarks\s+or\s+gluons\b",
     "names the decay topology of the left-out family, X->YY->QQQQ with gluons included "
     "(the appendix's 'four-prong: four quarks or gluons' group)"),
    (r"\btwo-by-two\b", "the name of the vocabulary-by-mass-output design"),
    (r"\bleave-one-family-out\b", "the name of the method"),
    (r"\bone-versus-rest\b", "the definition of the macro AUC"),
    (r"\bhalf precision\b", "the name of a floating-point format"),
    (r"\bmax SIC of one\b",
     "an identity: with no discrimination eps_S = eps_B, so eps_S/sqrt(eps_B) <= 1"),
    (r"\bhalf the smallest interval\b", "the definition of sigma_eff"),
    (r"\bthe\s+half-width\s+of\s+the\s+central\b", "the definition of the mass resolution sigma_r (methods 3.3)"),
    (r"\btens to hundreds of millions of simulated jets\b",
     "the order of magnitude of the cited models' pretraining sets (JetClass, JetClass-II), a fixed fact of the literature"),
]


def without_allowed_words(text: str) -> str:
    """The prose with every ALLOWED_WORDS phrase blanked; applied to the whole text,
    since a phrase can break across lines, and keeping every newline."""
    for pattern, _ in ALLOWED_WORDS:
        text = re.sub(pattern, " ", text, flags=re.I)
    return text


def number_words(line: str) -> list[str]:
    return [m.group() for m in NUMBER_WORD.finditer(line)]


# Macros that hold a ratio of seed means with no error: kept in the generated
# file, never quoted. Every ratio the text quotes is a \Paired... macro, the
# paired geometric mean with its 95 % interval (Sec. 3.5).
RATIO_OF_MEANS = re.compile(r"\\(\w*OmaRatio\w*|Rand(?:Sem)?CostFactor\w*|VcbFactor\w*)")


# Drawings: their digits are TikZ coordinates and lengths, not numbers about data; every count
# they print is a generated macro.
DRAWINGS = {"fig_design.tex", "fig_f1.tex"}   # TikZ coordinates are not results
# The checkpoint's outline page (PI 2026-11-24, LEDGER RW-10): a plan whose digits are section numbers, paragraph
# numbers and word budgets; its results are macros like every other file's
PLANS = {"v2/outline.tex",
         # the PI's prose as received (LEDGER 29): the source the sections are installed from, never compiled into the paper
         "v2/pi_prose_1125.tex",
         # the PI's prose of 2026-11-26 (LEDGER 34), the same role
         "v2/pi_prose_1126.tex",
         # the figures agent's caption sheet for the PI's look at the five figures (2026-11-25): a review page, never
         # compiled into the paper; its captions reach the paper through the sections, which are checked
         "v2/figures_sheet.tex"}


def manuscript_files() -> list[pathlib.Path]:
    if not JOURNAL.is_dir():
        return []
    return sorted(p for p in JOURNAL.rglob("*.tex")
                  if p.relative_to(JOURNAL).as_posix() not in GENERATED | DRAWINGS | PLANS
                  and not p.relative_to(JOURNAL).as_posix().startswith(NOT_COMPILED))


def prose_of(path: pathlib.Path) -> str:
    text = path.read_text()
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
    for line_no, (line, words) in enumerate(zip(prose.splitlines(),
                                                without_allowed_words(prose).splitlines()), 1):
        for m in NUMBER.finditer(line):
            if m.group().lstrip("-") in ALLOWED:
                continue
            bad.append(f"{path.relative_to(REPO)}:{line_no}: {m.group()!r} in {line.strip()[:90]!r}")
        for w in number_words(words):
            bad.append(f"{path.relative_to(REPO)}:{line_no}: {w!r} in {line.strip()[:90]!r}")
    assert not bad, (
        "numbers in the manuscript that the table generator did not produce:\n  "
        + "\n  ".join(bad)
        + "\n\nUse a macro from paper/journal/results_generated.tex (word forms exist for "
          "the counts the prose spells out), or add the literal to ALLOWED, or the "
          "phrase to ALLOWED_WORDS, in this file with the reason it cannot change.")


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


def test_the_guard_would_catch_a_typed_number(tmp_path):
    """A guard nobody has seen fail is a guard nobody should trust."""
    f = tmp_path / "fake.tex"
    f.write_text("The rejection reaches 1320 at the headline point.\n")
    found = [m.group() for line in prose_of(f).splitlines()
             for m in NUMBER.finditer(line) if m.group().lstrip("-") not in ALLOWED]
    assert found == ["1320"]


def test_the_guard_would_catch_a_spelled_out_count(tmp_path):
    """Large number words and fractions are numbers; small counts are prose (2026-10-31)."""
    f = tmp_path / "fake.tex"
    f.write_text("Each vocabulary is pretrained five times and saw a quarter of the jets.\n"
                 "The two-prong and three- and four-prong decays, a two-by-two design.\n"
                 "Of the twenty pairs, half of them, \\ProbeNSeedsWord{} runs, two runs.\n")
    found = [w for line in without_allowed_words(prose_of(f)).splitlines()
             for w in number_words(line)]
    assert found == ["quarter", "twenty", "half"], found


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
    assert rels == {r for r in on_disk if r not in GENERATED | DRAWINGS | PLANS and not r.startswith(NOT_COMPILED)}


def test_every_table_the_generator_writes_is_listed_as_generated():
    """GENERATED in sync with mlst_results.build's outputs: every table name the module can write."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mlst_results_gen", REPO / "experiments/FIGS/mlst_results.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    names = {f"tables/{n}.tex" for _, n, _, _ in m.PLACEHOLDERS} | {f"tables/{n}.tex" for _, n in m.LONGTABLES}
    assert names <= GENERATED, sorted(names - GENERATED)
