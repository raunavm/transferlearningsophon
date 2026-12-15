"""Write paper/journal/v2/installment.tex (user 2026-12-15, RW-T 8): the first installment of the rewrite, built with the
paper. Same preamble as checkpoint.tex, numbers read from checkpoint.aux as floats_only.py does; the page of section
headings with their claims (installment_outline.tex), the abstract, the introduction, sections 4.1-4.3 and both
versions of figure 2. Run after checkpoint.tex is compiled with -k."""
import re
from pathlib import Path

V2 = Path(__file__).resolve().parents[2] / "paper/journal/v2"
PARTS = ("intro", "results_classes", "results_heavyflavor", "results_random")
OLD_FIG2 = (r"\vfig{fig2_accuracy}{Figure 2 as before the rewrite, for comparison: accuracy on JetClass-II (a, c) and "
            r"JetClass (b, d), with a linear probe on the frozen features (a, b) or after fine-tuning on \FtSizeESix{} "
            r"jets (c, d).}{fig:accuracyold}")


def main() -> None:
    pre, body = (V2 / "checkpoint.tex").read_text().split(r"\begin{document}", 1)
    doc = [pre,
           "\\makeatletter\\let\\@writefile\\@gobbletwo\\providecommand\\hyper@newdestlabel[2]{}"
           "\\InputIfFileExists{checkpoint.aux}{}{}\\makeatother\n",
           "\\begin{document}\n\\makeatletter\\let\\label\\@gobble\\makeatother\n",
           # the first typeset page of this document is lost from the PDF (two builds: the outline lost its first
           # page, the rest complete); an empty page takes that place
           "\\thispagestyle{empty}\\null\\newpage\n",
           "\\begin{center}\\Large First installment of the rewrite\\end{center}\n",
           "\\input{installment_outline}\n\\clearpage\n",
           "\\begin{abstract}\n\\noindent\\input{abstract}\n\\end{abstract}\n"]
    for p in PARTS:
        if p == "results_classes":
            # numbered as in the paper: section 4, and figure 2 and table 2 the first floats of 4.1
            doc.append("\\setcounter{section}{3}\\section{Results}\n\\setcounter{figure}{1}\\setcounter{table}{1}\n")
        doc.append(f"\\input{{{p}}}\n\\FloatBarrier\n")
    doc += ["\\clearpage\n\\renewcommand{\\thefigure}{2, earlier version}\n", OLD_FIG2, "\n\\end{document}\n"]
    (V2 / "installment.tex").write_text("".join(doc))


if __name__ == "__main__":
    main()
