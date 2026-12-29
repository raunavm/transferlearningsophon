"""Ledger 37, 1.1 (PI 2026-12-01): every error bar and band of the paper's figures is the mean +- one SD over runs
(ddof 1) from one function, v2_main.mean_sd, and from nothing else. A check of the figure module's source: a drawing
call that takes an error bar or a band (errorbar, fill_between, fill_betweenx, axhspan, axvspan) appears only in the
drawing helpers _bar, _band and _hband, and its error or band arguments are built from mean_sd's results in that
helper; no other spread (std, var, hypot, percentiles, ...) is computed outside mean_sd; and no gallery function that
draws its own bars or bands is called. The checker is itself tested on violating sources, so it is shown to fail.

One named exception, TEST_BARS (user 2026-12-13 ~00:25, DECISIONS_LEDGER item 1b; HANDOFF ERRBARS 15 Dec): the mass
comparisons are quoted with the combined SD the build's test uses, not a spread over runs, in Fig. E2 (Table E2's rows,
massdiff_rows) and in Fig. E3's lower panels (mass_tests: v2_sizes.test, Table E2's bootstrap at 10^6). Those two
calls only, and only with bar or band arguments built from those values: E2's errorbar from massdiff_rows' records,
E3's band (fill_between, RWGFIGS: rule i, no markers) from _test_band's tests argument, which every call fills with
mass_tests(...). Their values are checked against Table E2
and a recomputed test in tests/test_v2_main_figures.py."""
import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULES = (ROOT / "experiments/FIGS/figstyle/v2_main.py", ROOT / "experiments/FIGS/fig1_design.py")

BAR_CALLS = {"errorbar": ("xerr", "yerr"), "fill_between": (1, 2, "y1", "y2"), "fill_betweenx": (1, 2, "x1", "x2"),
             "axhspan": (0, 1, "ymin", "ymax"), "axvspan": (0, 1, "xmin", "xmax")}
BAR_FUNCS = {"_bar", "_band", "_hband"}
SOURCE = "mean_sd"
NOT_UNCERTAINTY = {("draw_figB1_validation", "axvspan"),      # Fig. B1: the last ten epochs shaded, not an uncertainty
                   ("draw_figE2_massdiff", "axvspan")}       # Fig. E2: the axis's linear region shaded, not an uncertainty
# (function, call): where its bar arguments must come from, a function called or a parameter (see the docstring)
TEST_BARS = {("draw_figE2_massdiff", "errorbar"): "massdiff_rows", ("_test_band", "fill_between"): "tests"}
TEST_FEED = ("_test_band", 1, "tests", "mass_tests")          # its tests argument (position, name) is mass_tests(...)
NOT_SPREAD = {("build", "hypot")}                  # Fig. 1's jet sketches: a track's normal, geometry
SPREAD = {"std", "nanstd", "var", "nanvar", "hypot", "percentile", "nanpercentile", "quantile", "nanquantile", "ptp",
          "sem", "_spread", "_sd", "_boot_mean", "rejection_rel_error", "_rel_error"}
GALLERY = {"C", "G", "PC", "PH", "R", "L", "M"}
# the gallery's functions the figures may call: data and axis formatting only, none draws a bar or a band
ALLOWED = {"C.Absent", "C.P._xr", "C.P.xbx_curves", "G._hv_values", "G._probe_value", "G._ft_value",
           "G._scratch_value", "G._tuned", "M._load", "M._pooled", "M._rate_builder", "M.V4.roc_series", "PC._handles",
           "PC._look",
           "PC._mean", "PH._xbx_runs", "PH._xbx_series", "R._family", "R._models", "R._ratio_axis", "R._roc_axes", "R._y_range"}


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id] + parts[::-1])
    return None


def _names(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _calls(node, name: str) -> bool:
    return any(isinstance(n, ast.Call) and (_dotted(n.func) or "").split(".")[-1] == name for n in ast.walk(node))


def _targets(t) -> set:
    return {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}


def _carried(node, src: str) -> set:
    """The names a value is made of: an index does not carry the value, float() and a tuple carry their parts, a call
    of src stands for src's result, "<src>"; any other call carries every name in it (its function's too)."""
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Subscript):
        return _carried(node.value, src)
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):     # [f(src[k]) for k in src]: values, indexed by keys
        local = set().union(*(_targets(g.target) for g in node.generators))
        elt = _carried(node.elt, src)
        if elt & local:                                        # the loop's own names (keys) as values: not src's
            return elt
        return elt | set().union(*(_carried(g.iter, src) for g in node.generators))
    if isinstance(node, ast.Call):
        f = (_dotted(node.func) or "").split(".")[-1]
        if f == src:
            return {"<src>"}
        if f == "float":
            return set().union(*(_carried(a, src) for a in node.args))
        return _names(node)
    return set().union(set(), *(_carried(c, src) for c in ast.iter_child_nodes(node)))


def _test_bar_names(scope, src: str) -> set:
    """TEST_BARS: the names in scope that hold src's values (a call of src, or the parameter src) and nothing else."""
    tainted = {"<src>"} | {a.arg for a in getattr(getattr(scope, "args", None), "args", []) if a.arg == src}
    def made_of(v):
        c = _carried(v, src)
        return bool(c) and c <= tainted
    for n in sorted((n for n in ast.walk(scope) if isinstance(n, (ast.Assign, ast.For))),
                    key=lambda n: (n.lineno, n.col_offset)):
        pairs = [(n.target, n.iter)] if isinstance(n, ast.For) else [(t, n.value) for t in n.targets]
        for t, v in pairs:
            if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) and len(t.elts) == len(v.elts):
                pairs += list(zip(t.elts, v.elts))
            elif made_of(v):
                tainted |= _targets(t)
    return tainted


def violations(src: str, where: str = "<source>") -> list:
    """Every breach of the rule in a module's source, as text; [] when there is none."""
    tree = ast.parse(src)
    out = []
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    scopes = [(f.name, f) for f in funcs] + [("<module>", ast.Module(body=[n for n in tree.body if n not in funcs],
                                                                      type_ignores=[]))]
    for fname, scope in scopes:
        tainted = set()                              # names that hold mean_sd's results or what is made of them only
        assigns = sorted((n for n in ast.walk(scope) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign))),
                         key=lambda n: (n.lineno, n.col_offset))
        for a in assigns:
            value = a.value
            if value is None:
                continue
            used = _names(value) - {"np"}
            if _calls(value, SOURCE) or (used and used <= tainted):
                for t in (a.targets if isinstance(a, ast.Assign) else [a.target]):
                    tainted |= _targets(t)
        for call in (n for n in ast.walk(scope) if isinstance(n, ast.Call)):
            dotted = _dotted(call.func) or ""
            name = dotted.split(".")[-1] if dotted else (call.func.attr if isinstance(call.func, ast.Attribute) else "")
            line = f"{where}:{call.lineno} {fname}"
            if name in SPREAD and fname != SOURCE and (fname, name) not in NOT_SPREAD:
                out.append(f"{line}: a spread computed outside {SOURCE} ({dotted or name})")
            if dotted.split(".")[0] in GALLERY and dotted not in ALLOWED:
                out.append(f"{line}: a gallery function that may draw its own bars ({dotted})")
            feed, k, kw, by = TEST_FEED
            if name == feed:
                arg = call.args[k] if k < len(call.args) else next((a.value for a in call.keywords if a.arg == kw), None)
                if not (isinstance(arg, ast.Call) and (_dotted(arg.func) or "").split(".")[-1] == by):
                    out.append(f"{line}: {feed} is not given {by}(...)")
            if name not in BAR_CALLS or (fname, name) in NOT_UNCERTAINTY:
                continue
            if (fname, name) in TEST_BARS:
                ok = _test_bar_names(scope, TEST_BARS[(fname, name)])
                for arg in [kw_.value for kw_ in call.keywords if kw_.arg in BAR_CALLS[name]] or [None]:
                    c = _carried(arg, TEST_BARS[(fname, name)]) if arg is not None else set()
                    if not c or not c <= ok:
                        what = ast.unparse(arg) if arg is not None else "nothing"
                        out.append(f"{line}: {name} takes {what!r}, not built from {TEST_BARS[(fname, name)]}")
                continue
            if fname not in BAR_FUNCS:
                out.append(f"{line}: {name} outside the drawing helpers {sorted(BAR_FUNCS)}")
                continue
            args = [call.args[k] for k in BAR_CALLS[name] if isinstance(k, int) and k < len(call.args)]
            args += [kw.value for kw in call.keywords if kw.arg in BAR_CALLS[name]]
            if not args:
                out.append(f"{line}: {name} without its error or band arguments")
            for arg in args:
                if isinstance(arg, ast.Constant) and arg.value is None:
                    continue
                used = _names(arg) - {"np"}
                if not used or not used <= tainted:
                    out.append(f"{line}: {name} takes {ast.unparse(arg)!r}, not built from {SOURCE}")
    return out


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_every_bar_and_band_of_the_figures_comes_from_mean_sd(path):
    assert violations(path.read_text(), path.name) == []


GOOD = '''
def mean_sd(runs):
    return np.mean(runs), np.std(runs, ddof=1)

def _band(ax, x, runs_at, colour):
    st = np.array([mean_sd(r) for r in runs_at])
    m, s = st[:, 0], st[:, 1]
    ax.fill_between(x, m - s, m + s, color=colour)

def _bar(ax, x, y, colour):
    ym, ys = mean_sd(y)
    ax.errorbar(x, ym, yerr=ys, xerr=None, color=colour)
'''
BAD = {
    "a bar outside the helpers": "def draw(ax):\n    ax.errorbar(1, 2, yerr=0.3)\n",
    "a band outside the helpers": "def draw(ax, x, lo, hi):\n    ax.fill_between(x, lo, hi)\n",
    "a min-max bar in a helper": ("def _bar(ax, v):\n    m, s = mean_sd(v)\n    e = max(v) - min(v)\n"
                                  "    ax.errorbar(m, m, yerr=e)\n"),
    "a constant bar in a helper": "def _bar(ax, v):\n    m, s = mean_sd(v)\n    ax.errorbar(m, m, yerr=0.1)\n",
    "a band from a parameter": "def _band(ax, x, m, s):\n    ax.fill_between(x, m - s, m + s)\n",
    "a spread outside mean_sd": "def draw(ax, v):\n    s = np.std(v)\n",
    "a combined spread": "def draw(ax, a, b):\n    s = np.hypot(a, b)\n",
    "a gallery band": "def draw(ax, s):\n    L.scan(ax, s)\n",
    "a gallery bootstrap": "def draw(get, row):\n    b = PC._boot_mean('jc2', 0, row)\n",
    "a scratch band from elsewhere": "def draw(ax, lo, hi):\n    ax.axhspan(lo, hi)\n",
    "an E2 bar not from Table E2": "def draw_figE2_massdiff(ax):\n    ax.errorbar(1, 2, xerr=0.3)\n",
    "an E2 bar from a spread": ("def draw_figE2_massdiff(ax):\n    for r in massdiff_rows():\n"
                               "        ax.errorbar(1, 2, xerr=max(float(r['rel_sd_pct']), 1))\n"),
    "an E2 bar from runs": ("def draw_figE2_massdiff(ax, v):\n    recs = massdiff_rows()\n    sd = v[0]\n"
                            "    ax.errorbar(1, 2, xerr=sd)\n"),
    "an E3 band not from its tests": ("def _test_band(rx, tests, net, j):\n    lo = [tests[n][0] for n in tests]\n"
                                      "    rx.fill_between([1], y1=lo, y2=[2 * j])\n"),
    "an E3 band from a loop name": ("def _test_band(rx, tests, net, j):\n    hi = [n for n in tests]\n"
                                    "    rx.fill_between([1], y1=hi, y2=hi)\n"),
    "E3 tests not from mass_tests": ("def _test_band(rx, tests, net):\n    lo = [tests[n][0] for n in tests]\n"
                                     "    rx.fill_between([1], y1=lo, y2=lo)\n\ndef draw(rx, t):\n"
                                     "    _test_band(rx, t, 'L162')\n"),
}


def test_the_check_passes_a_clean_source():
    assert violations(GOOD) == []


@pytest.mark.parametrize("what", sorted(BAD))
def test_the_check_fails_on_a_violation(what):
    assert violations(GOOD + BAD[what])


def test_the_check_fails_on_the_figure_module_with_one_bar_added():
    src = MODULES[0].read_text()
    bad = src.replace("def draw_fig2(path: pathlib.Path) -> None:",
                      "def draw_fig2(path: pathlib.Path) -> None:\n    plt.gca().errorbar(0, 0, yerr=1.0)", 1)
    assert bad != src and violations(bad)
    bad = src.replace("ax.errorbar(xm, ym, xerr=xs, yerr=ys,", "ax.errorbar(xm, ym, xerr=xs, yerr=2 * BAR,", 1)
    assert bad != src and violations(bad)
    for old, new in (("xerr=sd, fmt", "xerr=2 * sd + BAR, fmt"), ("y1=lo, y2=hi", "y1=lo, y2=VS.SIGMA"),
                     ("_test_band(rx, mass_tests(", "_test_band(rx, dict(")):
        bad = src.replace(old, new, 1)
        assert bad != src and violations(bad), old


def test_mean_sd_is_the_mean_and_sd_over_runs_and_refuses_one_run():
    import sys
    sys.path[:0] = [str(ROOT / "experiments/FIGS/figstyle"), str(ROOT / "experiments/FIGS")]
    import numpy as np
    import v2_main as V
    m, s = V.mean_sd([1.0, 2.0, 4.0])
    assert m == pytest.approx(7 / 3) and s == pytest.approx(float(np.std([1.0, 2.0, 4.0], ddof=1)))
    with pytest.raises(ValueError):
        V.mean_sd([1.0])
