"""The IOP version of the paper: one flat LaTeX source in the journal's class (paper/journal/iop/iopjournal.cls), zipped,
unpacked in an empty folder and compiled there, so the zip is known to compile on its own.

Runs in the render job after the paper's tables and figures are built (build_render_job.py --checkpoint):

    python3 scripts/build_iop.py --tectonic /workspace/tectonic/tectonic --out <folder>

writes <folder>/iop_source.zip (manuscript.tex, the macros it uses, the cited references, the figures, the class) and
<folder>/iop.pdf. The text is paper/journal/v2/*.tex as it stands, without comments and with every \\input in place."""
from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile

REPO = pathlib.Path(__file__).resolve().parents[1]
V2, IOP = REPO / "paper/journal/v2", REPO / "paper/journal/iop"
MACROS = ("results_generated", "numbers")       # tables/<name>.tex, the macros of the build
CLASS = r"""\documentclass[11pt]{iopjournal}
% Single-column preprint. Suppress the publisher's example volume, dates and byline.
\usepackage[a4paper,textwidth=153mm,top=26mm,bottom=26mm,headheight=15pt,headsep=7mm,footskip=12mm]{geometry}
\setlength{\voffset}{0pt}
\setlength{\oddsidemargin}{\dimexpr(210mm-\textwidth)/2-1in\relax}
\setlength{\evensidemargin}{\oddsidemargin}
\setlength{\topmargin}{\dimexpr26mm-1in-\headheight-\headsep\relax}
\fancyhfoffset[L]{0pt}
\fancyhf{}
\fancyhead[L]{\small\textit{@TITLE@}}
\fancyhead[R]{\small Preprint}
\fancyfoot[C]{\thepage}
\renewcommand{\articletype}[1]{\noindent{\small\sffamily\MakeUppercase{#1}}\par\medskip}
\hypersetup{hidelinks,pdftitle={@TITLE@}}
\usepackage{flafter}
"""
CAPTION = r"""% Table bodies declare the appropriate size locally.
\let\tabular\oldtabular
\makeatletter
\long\def\@makecaption#1#2{\vskip\abovecaptionskip
  {\small\raggedright\noindent\textbf{#1.} #2\par}\vskip\belowcaptionskip}
\setlength{\LTcapwidth}{\linewidth}
\def\LT@makecaption#1#2#3{\LT@mcol\LT@cols c{\hbox to\z@{\hss\parbox[t]\LTcapwidth{%
  \small\raggedright\noindent#1{\textbf{#2.} }#3\par\vskip\belowcaptionskip}\hss}}}
\makeatother"""
BODY = r"""\input{tables/results_generated}
\input{tables/numbers}
\input{captions}
\NewDocumentCommand{\vfig}{O{\linewidth} m}{%
  \def\vfigbody{\includegraphics[width=#1]{#2.pdf}}\vfigtail}
\NewDocumentCommand{\vfigtail}{m m}{\begin{figure}[!htbp]\centering\vfigbody\caption{#1}\label{#2}\end{figure}}

\begin{document}
\thispagestyle{plain}
\articletype{Paper}
\title{@TITLE@}
@AUTHORS@
\medskip
\noindent\keywords{@KEYWORDS@}
\begin{abstract}
\input{abstract}
\end{abstract}

"""
AUTHORS = r"% Insert the approved \author, \affil and \email commands here."


def once(s: str, a: str, b: str) -> str:
    if s.count(a) != 1:
        raise SystemExit(f"FATAL: build_iop: {s.count(a)} times in the source, not once: {a!r}")
    return s.replace(a, b)


def clean(tex: str) -> str:
    """Without comments and runs of empty lines."""
    lines = [re.sub(r"(?<!\\)\s+%.*$", "", x.rstrip()) for x in tex.splitlines() if not x.strip().startswith("%")]
    return re.sub("\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def defined() -> set:
    return {m for f in MACROS for m in re.findall(r"\\newcommand\{\\(\w+)\}", (V2 / f"tables/{f}.tex").read_text())}


def case_text(tex: str) -> str:
    """Every \\sslcase{<key>}{\\<case macro>} (ssl_cases.tex) replaced by the sentence of the build's case."""
    def sentence(m):
        case = re.search(rf"\\newcommand\{{\\{m[2]}\}}\{{(\w+)\}}", (V2 / "tables/numbers.tex").read_text())[1]
        return re.search(rf"(?ms)^\\newcommand\{{\\Ssl{m[1]}{case}\}}\{{(.*?)\}}$(?=\n\\newcommand|\n%|\s*\Z)",
                         (V2 / "ssl_cases.tex").read_text())[1]
    while (new := re.sub(r"\\sslcase\{(\w+)\}\{\\(\w+)\}", sentence, tex)) != tex:      # a sentence can hold another
        tex = new
    return tex


def branches(tex: str, macros: set) -> str:
    """Every \\ifdefined\\X ... \\else ... \\fi replaced by the branch that is printed. TeX skips the space or line end after
    each of the three words; a line end that belongs to an empty line stays."""
    gap = r"(?![A-Za-z])(?:[ \t]*\n(?!\n)|[ \t]*)"
    return re.sub(rf"\\ifdefined\\(\w+){gap}(.*?)(?:\\else{gap}(.*?))?\\fi{gap}",
                  lambda m: m[2] if m[1] in macros else m[3] or "", tex, flags=re.S)


def title(macros: set) -> str:
    """The title checkpoint.tex prints, on one line."""
    return re.search(r"\\title\{(.*?)\}\n", branches((V2 / "checkpoint.tex").read_text(), macros))[1].replace(r"\\", " ")


def inline(tex: str, macros: set) -> str:
    """Every \\input replaced by its file, every conditional part by its printed branch (branches)."""
    tex = case_text(branches(tex, macros))

    def put(m):
        key = m[1]
        if key.removeprefix("tables/") in MACROS:
            return rf"\input{{{key.split('/')[1]}}}"
        t = (V2 / f"{key}.tex").read_text()
        if key == "endmatter":
            t = once(t, "\\section*{Data availability statement}\n", "\\data{\n")
            t = once(t, "\\section*{Acknowledgments}\n", "}\n\n\\ack{\n").rstrip() + "\n}\n"
        t = inline(clean(t), macros).strip()
        return t if key == "abstract" else "\n" + t + "\n"
    return re.sub(r"\\input\{([^}]+)\}", put, tex)


def manuscript(macros: set) -> str:
    s = (V2 / "checkpoint.tex").read_text()
    s = CLASS + s[s.index(r"\usepackage{amsmath"):]
    for p in (r"\usepackage[hidelinks]{hyperref}", r"\usepackage{graphicx}", r"\usepackage{xcolor}"):
        s = once(s, p, "")
    s = once(s, r"\usepackage[font=small,labelsep=period]{caption}", CAPTION)
    words = re.search(r"\\textit\{Keywords\}: (.*?)\n\\end\{abstract\}", s, re.S)[1]
    head, tail = s[:s.index("% A result whose input")], s[s.index(r"\input{intro}"):]
    s = head + "\n" + BODY.replace("@KEYWORDS@", " ".join(words.split())) + once(tail, "../refs", "refs")
    s = clean(inline(once(s, "\\clearpage\n\\appendix", "\\appendix"), macros)).replace("@AUTHORS@", AUTHORS)
    s = s.replace("@TITLE@", title(macros))
    # IOP's page: the floats of the results drift across subsections (the barriers suit the draft's page only)
    i, j = s.index(r"\section{Results}"), s.index(r"\section{Discussion}")
    return s[:i] + re.sub(r"(?m)^\\FloatBarrier\n", "", s[i:j]) + s[j:]


def used_macros(tex: str) -> dict:
    """{file: its \\newcommand lines that the text uses, directly or through another macro}."""
    defs = {f: {m[1]: m[0] for m in re.finditer(r"^\\newcommand\{\\(\w+)\}.*$", clean((V2 / f"tables/{f}.tex").read_text()), re.M)}
            for f in MACROS}
    active, seen = set(re.findall(r"\\([a-zA-Z]+)", tex)), set()
    while active != seen:
        seen = set(active)
        active |= {w for g in defs.values() for k, v in g.items() if k in seen for w in re.findall(r"\\([a-zA-Z]+)", v)}
    return {f: "\n".join(v for k, v in g.items() if k in active) + "\n" for f, g in defs.items()}


def cited(tex: str) -> str:
    keys = {k.strip() for seq in re.findall(r"\\cite(?:\[[^]]+\])?\{([^}]+)\}", tex) for k in seq.split(",")}
    refs = {m[1]: m[0].strip() for m in re.finditer(r"(?ms)^@\w+\{([^,\n]+),.*?^}\s*$", (V2.parent / "refs.bib").read_text())}
    if keys - set(refs):
        raise SystemExit(f"FATAL: build_iop: no reference {sorted(keys - set(refs))}")
    return "\n\n".join(t for k, t in refs.items() if k in keys) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tectonic", default="tectonic")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tex = manuscript(defined())
    files = {"manuscript.tex": tex.encode(), "refs.bib": cited(tex).encode(),
             **{f"{f}.tex": t.encode() for f, t in used_macros(tex).items()},
             **{f: (IOP / f).read_bytes() for f in ("iopjournal.cls", "orcid.pdf")},
             **{f"{f}.pdf": (V2 / f"figures/{f}.pdf").read_bytes() for f in sorted(set(re.findall(r"\\vfig\{(\w+)\}", tex)))}}
    with zipfile.ZipFile(a.out / "iop_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f, b in files.items():
            z.writestr(f, b)
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(a.out / "iop_source.zip") as z:
            z.extractall(d)
        done = subprocess.run([a.tectonic, "-X", "compile", "manuscript.tex"], cwd=d, capture_output=True, text=True)
        (a.out / "iop_tectonic.txt").write_text(done.stdout + done.stderr)
        if done.returncode:
            raise SystemExit("FATAL: build_iop: the zipped source does not compile (iop_tectonic.txt)")
        shutil.copyfile(pathlib.Path(d) / "manuscript.pdf", a.out / "iop.pdf")
    print(f"IOP: {len(files)} files in the source zip, compiled from it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
