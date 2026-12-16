#!/usr/bin/env python3
"""lmroman10-*.otf (CFF outlines) -> lmroman10tt-*.ttf (quadratic TrueType outlines), family "LM Roman 10 TT".

matplotlib embeds a Type 42 font as TrueType (FontFile2) whatever its outlines, so the CFF-based Latin Modern OTF made
a malformed PDF font (poppler: "Mismatch between font type and embedded font file"); HANDOFF RWDFIGS, 16 Dec. The
figures need TrueType (no Type 3: tests/test_paper_figures_final.py). Converted with fontTools' cu2qu (max error 1
font unit of 1000); renamed, as the GUST Font License asks of a modified font. Run once:

    python3 experiments/FIGS/figstyle/fonts/make_lmroman_tt.py
"""
import pathlib

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

HERE = pathlib.Path(__file__).resolve().parent
FAMILY = "LM Roman 10 TT"


def convert(src: pathlib.Path, dst: pathlib.Path) -> None:
    font = TTFont(src)
    glyphs, order = font.getGlyphSet(), font.getGlyphOrder()
    glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
        glyf[name] = pen.glyph()
    del font["CFF "]
    font["glyf"], font["loca"] = glyf, newTable("loca")
    font["maxp"].tableVersion = 0x00010000
    for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(font["maxp"], k, 0)
    font["maxp"].maxZones = 1
    font["head"].glyphDataFormat = 0
    font["post"].formatType, font["post"].extraNames, font["post"].mapping = 2.0, [], {}
    font["post"].glyphOrder = order
    font.sfntVersion = "\x00\x01\x00\x00"
    style = font["name"].getDebugName(2)
    for rec in list(font["name"].names):
        if rec.nameID in (1, 3, 4, 6, 16):
            font["name"].removeNames(nameID=rec.nameID)
    font["name"].setName(FAMILY, 1, 3, 1, 0x409)
    font["name"].setName(f"{FAMILY} {style}", 4, 3, 1, 0x409)
    font["name"].setName(f"{FAMILY} {style}; converted from {src.name}", 3, 3, 1, 0x409)
    font["name"].setName(f"LMRoman10TT-{style.replace(' ', '')}", 6, 3, 1, 0x409)
    font.save(dst)


if __name__ == "__main__":
    for src in sorted(HERE.glob("lmroman10-*.otf")):
        dst = HERE / src.name.replace("lmroman10-", "lmroman10tt-").replace(".otf", ".ttf")
        convert(src, dst)
        print(f"{src.name} -> {dst.name}")
