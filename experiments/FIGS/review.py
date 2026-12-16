"""Write paper/journal/v2/review.tex (user 2026-12-16, RW-D stage 1): the review extract of the MLST rebuild, built with
the paper. Same preamble as checkpoint.tex; its own labels and references, so that every reference resolves inside it.
Order (the user's): definitions, figure 1 and table 1 (section 3.2), sections 4.1 and 4.2 with figures 2 and 3, then
figures 4 and 5 with their captions, then the tables the two sections cite (numbered S1-S4)."""
from pathlib import Path

V2 = Path(__file__).resolve().parents[2] / "paper/journal/v2"
FIG45 = (r"\vfig{fig4_finetune}{\FigFourCaption}{fig:finetune}" "\n"
         r"\vfig{fig5_transfer}{\FigFiveCaption}{fig:transfer}" "\n")
SUPPORT = (("S1", "tab_eone"), ("S2", "tab_mlpgap"), ("S3", "tab_flavrej"), ("S4", "tab_rejninety"))


def main() -> None:
    pre, _ = (V2 / "checkpoint.tex").read_text().split(r"\begin{document}", 1)
    doc = [pre, "\\input{review_captions}\n",
           # floats stand where they are introduced, as in the paper's appendix (here, page by page, nothing forced)
           "\\RenewDocumentCommand{\\vfigtail}{m m}{\\begin{figure}[!htbp]\\centering\\vfigbody\\caption{#1}"
           "\\label{#2}\\end{figure}}\n"
           "\\let\\RevOrigTable\\table \\let\\RevOrigEndTable\\endtable\n"
           "\\renewenvironment{table}[1][]{\\RevOrigTable[!htbp]}{\\RevOrigEndTable}\n"
           "\\renewcommand{\\topfraction}{0.9}\\renewcommand{\\bottomfraction}{0.8}"
           "\\renewcommand{\\textfraction}{0.07}\\renewcommand{\\floatpagefraction}{0.75}\n",
           "\\begin{document}\n",
           "\\begin{center}{\\Large Label granularity in supervised pretraining for jet tagging}\\\\[4pt]"
           "{\\large Review extract, stage 1: figures 1--5, table 1, sections 3.2, 4.1 and 4.2}\\end{center}\n",
           "\\input{review_notes}\n\\clearpage\n",
           "\\setcounter{section}{2}\\section{Methods}\\setcounter{subsection}{1}\n\\input{methods_labels}\n",
           "\\section{Results}\n\\input{results_accuracy}\n\\input{results_channels}\n\\FloatBarrier\n",
           "\\clearpage\n", FIG45, "\\FloatBarrier\n\\clearpage\n",
           "\\section*{Tables cited in sections 4.1 and 4.2}\n"]
    for num, f in SUPPORT:
        doc.append(f"\\renewcommand{{\\thetable}}{{{num}}}\\input{{{f}}}\n")
    doc.append("\\end{document}\n")
    (V2 / "review.tex").write_text("".join(doc))


if __name__ == "__main__":
    main()
