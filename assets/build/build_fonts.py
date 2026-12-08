"""Subset the two open fonts (SIL OFL 1.1, no reserved name) to assets/fonts/*.woff2. See assets/README.md.

Usage: build_fonts.py <folder with Handjet.ttf, Rubik.ttf, Handjet-OFL.txt, Rubik-OFL.txt> <assets folder>
"""

import io
import shutil
import sys
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

src, out = Path(sys.argv[1]), Path(sys.argv[2]) / "fonts"
CHARS = [*range(0x20, 0x7F), *range(0xA0, 0x180), *range(0x600, 0x700), 0x200C, 0x200D, 0x200E, 0x200F,
         0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026, 0x202F, 0x2032, 0x2212, 0x2265, 0x2264, 0x20AC]
AXES = {"Handjet": {"ELGR": 1, "ELSH": 2, "wght": (400, 800)}, "Rubik": {"wght": (400, 700)}}

for name, limits in AXES.items():
    font = instantiateVariableFont(TTFont(src / f"{name}.ttf"), limits)
    buf = io.BytesIO()
    font.save(buf)  # reload: the subsetter cannot use the instancer's lazily loaded tables
    font = TTFont(io.BytesIO(buf.getvalue()))
    opt = Options()
    opt.layout_features = ["*"]
    opt.flavor = "woff2"
    sub = Subsetter(opt)
    sub.populate(unicodes=CHARS)
    sub.subset(font)
    font.flavor = "woff2"
    font.save(out / f"{name.lower()}.woff2")
    shutil.copy(src / f"{name}-OFL.txt", out / f"{name.lower()}-OFL.txt")
    print(name, (out / f"{name.lower()}.woff2").stat().st_size // 1024, "kB")
