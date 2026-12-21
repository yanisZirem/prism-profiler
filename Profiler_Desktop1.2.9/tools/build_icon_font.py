"""
Ajoute les icônes « style Profiler » (tools/icon_defs.py) à app/assets/profiler_icons.ttf.

    pip install fonttools skia-pathops
    python tools/build_icon_font.py

Idempotent : les glyphes U+E000-E0FF d'origine sont conservés, ceux de
U+E100 et plus sont recréés à chaque exécution. Écrit aussi
app/gui/profiler_icon_map.py (emoji -> caractère de la police) utilisé pour
migrer le code, et un aperçu tools/icon_preview.png si Pillow est installé.
"""
from pathlib import Path
import sys
import pathops
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import Glyph
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.svgLib.path import parse_path

ROOT = Path(__file__).resolve().parent.parent
FONT = ROOT / "app" / "assets" / "profiler_icons.ttf"
sys.path.insert(0, str(Path(__file__).parent))
from icon_defs import ICONS

FIRST = 0xE100
SCALE = 34.6            # unités de police par unité de grille 24x24
X0, Y0 = 85, 780        # origine (haut-gauche de la grille) en unités de police
STROKE = 1.75 * SCALE   # épaisseur de trait


def build_path(ops):
    result = pathops.Path()
    for kind, d in ops:
        p = pathops.Path()
        parse_path(d, TransformPen(p.getPen(), (SCALE, 0, 0, -SCALE, X0, Y0)))
        if kind == "s":
            p.stroke(STROKE, pathops.LineCap.ROUND_CAP, pathops.LineJoin.ROUND_JOIN, 4)
        p.convertConicsToQuads()
        result = pathops.op(result, p, pathops.PathOp.UNION)
    result.simplify(fix_winding=True, clockwise=True)
    return result


def main():
    font = TTFont(FONT)
    cmap_tables = [t for t in font["cmap"].tables if t.isUnicode()]
    glyf, hmtx = font["glyf"], font["hmtx"]
    order = [g for g in font.getGlyphOrder() if not g.startswith("pf_")]
    for t in cmap_tables:
        for cp in [c for c in t.cmap if c >= FIRST]:
            del t.cmap[cp]
    for g in [g for g in glyf.keys() if g.startswith("pf_")]:
        del glyf.glyphs[g]; hmtx.metrics.pop(g, None)

    mapping = {}
    for i, (name, (emojis, ops)) in enumerate(ICONS.items()):
        cp, gname = FIRST + i, f"pf_{name}"
        pen = TTGlyphPen(None)
        build_path(ops).draw(Cu2QuPen(pen, 1.0, reverse_direction=False))
        g = pen.glyph(); glyf.glyphs[gname] = g
        g.recalcBounds(glyf)
        hmtx.metrics[gname] = (1000, g.xMin)
        order.append(gname)
        for t in cmap_tables:
            t.cmap[cp] = gname
        for e in emojis.split():
            mapping[e] = chr(cp)
    font.setGlyphOrder(order)
    font["maxp"].numGlyphs = len(order)
    font.save(FONT)

    lines = ['"""Généré par tools/build_icon_font.py — ne pas éditer."""', "ICON_MAP = {"]
    lines += [f"    {k!r}: {v!r}," for k, v in mapping.items()] + ["}", ""]
    (ROOT / "app" / "gui" / "profiler_icon_map.py").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(ICONS)} icônes ajoutées (U+{FIRST:04X}-U+{FIRST+len(ICONS)-1:04X}), {len(mapping)} emojis mappés")

    try:
        from PIL import Image, ImageDraw, ImageFont
        f = ImageFont.truetype(str(FONT), 56)
        cols = 10; rows = (len(ICONS) + cols - 1) // cols
        im = Image.new("RGB", (cols * 96, rows * 96), "white"); d = ImageDraw.Draw(im)
        for i, name in enumerate(ICONS):
            d.text(((i % cols) * 96 + 16, (i // cols) * 96 + 8), chr(FIRST + i), font=f, fill="#1d4ed8")
            d.text(((i % cols) * 96 + 6, (i // cols) * 96 + 80), name[:14], fill="#475569")
        im.save(ROOT / "tools" / "icon_preview.png")
    except Exception as e:
        print("aperçu ignoré:", e)

if __name__ == "__main__":
    main()
