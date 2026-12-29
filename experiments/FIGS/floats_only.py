"""Write paper/journal/v2/floats.tex: the paper's figures and tables with their captions and nothing else (PI 2026-12-10).

Same preamble as checkpoint.tex; every float of the sections in their order; figure, table, section and citation numbers
are read from checkpoint.aux, so they print as in the paper. Run after checkpoint.tex is compiled with -k.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xbx_data as XD  # noqa: E402

V2 = Path(__file__).resolve().parents[2] / "paper/journal/v2"


# (a caption, the same with a note): on the sheet only, never in the figure or the paper (user 29 Dec)
SHEET_NOTE = (r"{\FigFiveCaption}", r"{\FigFiveCaption\ \textcolor{red}{The resonance numbers in (a) to (d) are to be replaced "
              r"when the running study is complete.}}")


def group(s: str, i: int, o: str = "{", c: str = "}") -> int:
    """Index just past the balanced group that opens at s[i]; an escaped character never counts."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        depth += (s[j] == o) - (s[j] == c)
        j += 1
        if depth == 0:
            return j
    raise ValueError(f"unbalanced group at {i}")


def expand(name: str) -> str:
    """A section file with the section files it inputs (\\input{name}, no folder) in place, recursively (RW-T: one
    file per subsection); tables/ inputs stay as they are."""
    return re.sub(r"\\input\{(\w+)\}", lambda m: expand(m.group(1)), (V2 / f"{name}.tex").read_text())


def floats(name: str, appendix: bool) -> list[str]:
    s = expand(name)
    pat = re.compile(r"\\input\{tables/[^}]+\}|\\begin\{table\}|\\vfig\b|\\section\{")
    out, i = [], 0
    while m := pat.search(s, i):
        k, t = m.start(), m.group()
        if t.startswith(r"\input"):
            j = m.end()
        elif t == r"\begin{table}":
            j = s.index(r"\end{table}", k) + len(r"\end{table}")
        elif t == r"\vfig":
            j = m.end()
            if s[j] == "[":
                j = group(s, j, "[", "]")
            for _ in range(3):                       # name, caption, label
                j = group(s, s.index("{", j))
        else:                                        # an appendix heading keeps A, B, ... numbering
            j = group(s, m.end() - 1)
            if not appendix:
                i = j
                continue
        out.append(s[k:j])
        i = j
    # an appendix heading only steps the section, so floats stay numbered A1, B1, ... and no page holds a heading alone
    return [x + "\n\\FloatBarrier\n" if not x.startswith(r"\section") else "\\refstepcounter{section}\n" for x in out]


def main() -> None:
    cp = (V2 / "checkpoint.tex").read_text()
    pre, body = cp.split(r"\begin{document}", 1)
    main_in = re.findall(r"\\input\{(\w+)\}", body.split(r"\appendix", 1)[0])
    app_setup = body.split(r"\appendix", 1)[1].split(r"\input{appendix}", 1)[0]
    doc = [pre,
           "\\makeatletter\\let\\@writefile\\@gobbletwo\\providecommand\\hyper@newdestlabel[2]{}"
           "\\InputIfFileExists{checkpoint.aux}{}{}\\makeatother\n",
           "\\begin{document}\n\\makeatletter\\let\\label\\@gobble\\makeatother\n"]
    for n in main_in:
        if n != "abstract":
            doc += floats(n, False)
    doc += ["\\clearpage\n\\appendix\n", app_setup]
    doc += floats("appendix", True)
    doc.append("\\end{document}\n")
    if not XD.new(Path(__file__).resolve().parent / "data/v2"):
        doc = [x.replace(*SHEET_NOTE) for x in doc]
    (V2 / "floats.tex").write_text("".join(doc))


if __name__ == "__main__":
    main()
