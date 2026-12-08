"""Build every Chehili asset from mark.txt, icons.txt, design-tokens.json and the fonts (see assets/README.md).

Usage: build_brand.py <assets folder>
"""

import io
import json
import sys
from pathlib import Path

import resvg_py
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from PIL import Image

A = Path(sys.argv[1])
B, TOK = A / "brand", json.loads((A / "design-tokens.json").read_text(encoding="utf-8"))
INK, YELLOW, WHITE = TOK["color"]["oak"]["900"], TOK["color"]["chemtou"]["500"], "#FFFFFF"
NS = 'xmlns="http://www.w3.org/2000/svg"'


# ---------------------------------------------------------------------------------------------- drawing
def bitmap_path(rows: list[str], x=0.0, y=0.0, u=1.0) -> str:
    """Path data of the '#' cells, one rectangle per horizontal run."""
    d = []
    for j, row in enumerate(rows):
        i = 0
        while i < len(row):
            k = i
            while k < len(row) and row[k] == "#":
                k += 1
            if k > i:
                d.append(f"M{x + i * u:g} {y + j * u:g}h{(k - i) * u:g}v{u:g}h{-(k - i) * u:g}z")
            i = max(k, i + 1)
    return "".join(d)


def load_font(name: str):
    f = TTFont(A / "fonts" / f"{name}.woff2")
    f.flavor = None
    buf = io.BytesIO()
    f.save(buf)
    return hb.Face(hb.Blob(buf.getvalue()))


FACES = {n: load_font(n) for n in ("handjet", "rubik")}


def text(s: str, x: float, y: float, size: float, fill: str, font="rubik", wght=400, anchor="start") -> str:
    """Text as outlines (no font needed by the viewer). x is the left edge, centre or right edge (anchor)."""
    face = FACES[font]
    f = hb.Font(face)
    f.set_variations({"wght": wght})
    buf = hb.Buffer()
    buf.add_str(s)
    buf.guess_segment_properties()
    hb.shape(f, buf)
    k, pen_x, d = size / face.upem, 0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions, strict=True):
        ox, oy = pen_x + pos.x_offset, pos.y_offset

        def p(a, b, ox=ox, oy=oy):
            return f"{(a + ox) * k:.2f} {-(b + oy) * k:.2f}"

        fn = hb.DrawFuncs()
        fn.set_move_to_func(lambda a, b, _: d.append("M" + p(a, b)))
        fn.set_line_to_func(lambda a, b, _: d.append("L" + p(a, b)))
        fn.set_quadratic_to_func(lambda a, b, c, e, _: d.append(f"Q{p(a, b)} {p(c, e)}"))
        fn.set_cubic_to_func(lambda a, b, c, e, g, h, _: d.append(f"C{p(a, b)} {p(c, e)} {p(g, h)}"))
        fn.set_close_path_func(lambda _: d.append("Z"))
        f.draw_glyph(info.codepoint, fn, None)
        pen_x += pos.x_advance
    width = pen_x * k
    x -= {"start": 0, "middle": width / 2, "end": width}[anchor]
    text.width = width
    return f'<path transform="translate({x:.2f} {y:.2f})" fill="{fill}" d="{"".join(d)}"/>'


def svg(w, h, body, label="Chehili", extra="") -> str:
    return f'<svg {NS} viewBox="0 0 {w:g} {h:g}" role="img" aria-label="{label}"{extra}>{body}</svg>\n'


def png(markup: str, width: int, height: int) -> Image.Image:
    sized = markup.replace("<svg ", f'<svg width="{width}" height="{height}" ', 1)
    return Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=sized)))).convert("RGBA")


def save(path: Path, content: str) -> str:
    path.write_text(content, encoding="utf-8", newline="\n")
    return content


# ------------------------------------------------------------------------------------------------- logo
MARK = (A / "build" / "mark.txt").read_text().split()
CRISP = ' shape-rendering="crispEdges"'


def mark(x, y, size, ink=INK, ground=YELLOW) -> str:
    g = f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="{ground}"/>' if ground else ""
    return f'<g{CRISP}>{g}<path fill="{ink}" d="{bitmap_path(MARK, x, y, size / 16)}"/></g>'


tile = save(B / "logo-mark.svg", svg(16, 16, mark(0, 0, 16)))
save(B / "logo-mark-mono.svg", svg(16, 16, f'<path{CRISP} fill="currentColor" d="{bitmap_path(MARK)}"/>'))
save(B / "favicon.svg", tile)
for px in (128, 512):
    png(tile, px, px).save(B / f"logo-mark-{px}.png")
png(tile, 192, 192).save(B / "icon-192.png")
png(tile, 512, 512).save(B / "icon-512.png")
png(svg(24, 24, f'<rect width="24" height="24" fill="{YELLOW}"/>' + mark(4, 4, 16, ground=None)), 504, 504).resize(
    (512, 512), Image.NEAREST).save(B / "icon-maskable-512.png")
png(tile, 176, 176).resize((180, 180), Image.NEAREST).save(B / "apple-touch-icon.png")
png(tile, 48, 48).save(B / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])


def lockup(ink: str, latin=True, arabic=False) -> str:
    # with Arabic the text is smaller, so the dots under the final ya stay inside the frame
    body, x, size, base = mark(0, 0, 96), 120, *((76, 70) if arabic else (92, 80))
    if latin:
        body += text("Chehili", x, base, size, ink, "handjet", 650)
        x += text.width + 28
    if arabic:
        body += text("الشهيلي", x, base, size, ink, "handjet", 650)
        x += text.width + 28
    return svg(round(x - 20), 96, body)


for theme, ink in (("light", INK), ("dark", WHITE)):
    save(B / f"logo-lockup-{theme}.svg", lockup(ink))
    save(B / f"logo-lockup-ar-{theme}.svg", lockup(ink, latin=False, arabic=True))
    save(B / f"logo-lockup-bilingual-{theme}.svg", lockup(ink, arabic=True))
save(B / "site.webmanifest", json.dumps({
    "name": "Chehili", "short_name": "Chehili", "display": "standalone", "start_url": "/",
    "background_color": TOK["theme"]["light"]["canvas"], "theme_color": YELLOW,
    "icons": [{"src": "icon-192.png", "sizes": "192x192", "type": "image/png"},
              {"src": "icon-512.png", "sizes": "512x512", "type": "image/png"},
              {"src": "icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"}],
}, indent=2) + "\n")

# --------------------------------------------------------------------- banner, social card, plan picture
FOREST = json.loads((A / "build" / "forest_2km.json").read_text())["forest_share"]


def forest_map(x, y, u) -> str:
    """The forests of the five governorates, one square per 2 km block; the square grows with forest share."""
    land, trees = [], []
    for j, row in enumerate(FOREST):
        for i, v in enumerate(row):
            if v < 0:
                continue
            land.append(f"M{x + (i + .4) * u:.1f} {y + (j + .4) * u:.1f}h{u * .2:.1f}v{u * .2:.1f}h{-u * .2:.1f}z")
            if v >= 0.1:
                s = u * (1.04 if v >= 0.6 else 0.35 + 0.8 * v)  # dense forest closes into one shape
                o = (u - s) / 2
                trees.append(f"M{x + i * u + o:.1f} {y + j * u + o:.1f}h{s:.1f}v{s:.1f}h{-s:.1f}z")
    return f'<path fill="{INK}" opacity=".45" d="{"".join(land)}"/><path fill="{INK}" d="{"".join(trees)}"/>'


LINE = "Open wildfire modelling for northern Tunisia"


def poster(w, h, size, map_x, map_y, u, left, base) -> str:
    body = f'<rect width="{w}" height="{h}" fill="{YELLOW}"/>' + forest_map(map_x, map_y, u)
    body += mark(left - size * .12, base - size * 1.72, size * .95, ground=None)
    body += text("Chehili", left, base, size, INK, "handjet", 650)
    body += text("الشهيلي", left + text.width + size * .28, base, size, INK, "handjet", 650)
    return body + text(LINE, left, base + size * .68, size * .21, INK, "rubik", 500)


png(svg(1400, 400, poster(1400, 400, 136, 850, -30, 5.4, 70, 262)), 2800, 800).convert("RGB").save(
    B / "banner-github.png", optimize=True)
png(svg(1280, 640, poster(1280, 640, 118, 760, 10, 5.4, 80, 372)), 1280, 640).convert("RGB").save(
    B / "social-card.png", optimize=True)

STEPS = [("Where", "Monthly susceptibility", "250 m forest grid, satellite and", "weather data, three models", "Working"),
         ("How", "Fire spread", "Past fires seen by VIIRS,", "Rothermel physics, ForeFire", "In progress"),
         ("Fit", "Own engine", "JAX spread model fitted to", "observed Tunisian fires", "Research"),
         ("Use", "Platform", "Risk, detections and spread", "on one dated map", "Planned")]
body = f'<rect width="1400" height="330" fill="{TOK["color"]["oak"]["50"]}"/>'
for n, (big, title, l1, l2, state) in enumerate(STEPS):
    x = 60 + n * 325
    solid = n == 0
    body += f'<rect x="{x}" y="52" width="{305}" height="12" fill="{INK if solid else "none"}"/>'
    if not solid:  # wind streaks: shorter and sparser the further away the work is
        dash = {1: "48 10", 2: "24 18", 3: "10 24"}[n]
        body += f'<path d="M{x} 58h305" stroke="{INK}" stroke-width="12" stroke-dasharray="{dash}"/>'
    body += text(big, x, 142, 76, INK, "handjet", 650) + text(title, x, 190, 24, INK, "rubik", 600)
    body += text(l1, x, 224, 18, TOK["color"]["oak"]["700"]) + text(l2, x, 249, 18, TOK["color"]["oak"]["700"])
    body += text(state, x, 290, 18, TOK["color"]["tabarka"]["600"], "rubik", 600)
png(svg(1400, 330, body), 2800, 660).convert("RGB").save(B / "pipeline-roadmap.png", optimize=True)

# ---------------------------------------------------------------------------------- icons and map sprite
lines = (A / "build" / "icons.txt").read_text().split()
ICONS = {lines[i]: lines[i + 1:i + 13] for i in range(0, len(lines), 13)}
symbols = []
for name, rows in ICONS.items():
    d = bitmap_path(rows)
    save(A / "icons" / f"{name}.svg",
         f'<svg {NS} viewBox="0 0 12 12" width="24" height="24" fill="currentColor"{CRISP}><path d="{d}"/></svg>\n')
    symbols.append(f'<symbol id="{name}" viewBox="0 0 12 12"><path d="{d}"/></symbol>')
save(A / "icons" / "icons.svg", f'<svg {NS} fill="currentColor"{CRISP}>{"".join(symbols)}</svg>\n')

save(A / "ui" / "icons.js", "window.MARK = " + json.dumps(bitmap_path(MARK)) + ";\nwindow.ICONS = " + json.dumps(
    {n: bitmap_path(r) for n, r in ICONS.items()}) + ";\n")

MARKERS = ["place", "watchtower", "water", "firebreak", "satellite", "alert"]
for theme in ("light", "dark"):
    t = TOK["theme"][theme]
    cells = {n: f'<rect width="20" height="20" fill="{t["text"]}"/><rect x="1" y="1" width="18" height="18" '
                f'fill="{t["surface"]}"/><path fill="{t["text"]}" d="{bitmap_path(ICONS[n], 4, 4)}"/>' for n in MARKERS}
    # VIIRS detection: a hollow square when older than 24 h, so age never depends on colour alone
    cells["detection"] = f'<rect x="4" y="4" width="12" height="12" fill="{t["surface"]}"/>' \
                         f'<rect x="5" y="5" width="10" height="10" fill="{t["detection"]}"/>'
    cells["detection-old"] = f'<rect x="4" y="4" width="12" height="12" fill="{t["surface"]}"/>' \
                             f'<path d="M6 6h8v8h-8z" fill="none" stroke="{t["detection-old"]}" stroke-width="2"/>'
    # fill patterns: simulated area, and land without a value (never drawn as "low")
    cells["pattern-simulated"] = f'<path fill="{t["simulated"]}" d="' + "".join(
        f"M{i % 20} {j}h2v1h-2z" for j in range(20) for i in range((20 - j) % 5, 20, 5) if i % 20 <= 18) + '"/>'
    cells["pattern-no-data"] = f'<path fill="{t["text-soft"]}" d="' + "".join(
        f"M{i + (j // 5 % 2) * 5} {j}h1v1h-1z" for j in range(2, 20, 5) for i in range(2, 12, 10)) + \
        "".join(f"M{i} {j}h1v1h-1z" for j in (2, 12) for i in (12,)) + '"/>'
    for ratio in (1, 2):
        s, sheet, index = 20 * ratio, Image.new("RGBA", (20 * ratio * len(cells), 20 * ratio)), {}
        for k, (n, b) in enumerate(cells.items()):
            sheet.paste(png(svg(20, 20, f"<g{CRISP}>{b}</g>"), s, s), (k * s, 0))
            index[n] = {"x": k * s, "y": 0, "width": s, "height": s, "pixelRatio": ratio}
        stem = f"sprite-{theme}" + ("@2x" if ratio == 2 else "")
        sheet.save(A / "map" / f"{stem}.png", optimize=True)
        save(A / "map" / f"{stem}.json", json.dumps(index, indent=1) + "\n")

# ------------------------------------------------------------------------------------------- tokens.css
css = ["/* Generated by assets/build/build_brand.py from design-tokens.json. Do not edit. */",
       '@font-face{font-family:"Handjet";src:url("../fonts/handjet.woff2") format("woff2");font-weight:400 800;font-display:swap}',
       '@font-face{font-family:"Rubik";src:url("../fonts/rubik.woff2") format("woff2");font-weight:400 700;font-display:swap}']


def block(d, prefix=""):
    return "".join(f"  --{prefix}{k}: {v};\n" for k, v in d.items())


base = block(TOK["font"], "font-") + block(TOK["size"], "size-") + block(TOK["space"], "space-") + block(
    TOK["radius"], "radius-") + block(TOK["motion"], "motion-")
light, dark = block(TOK["theme"]["light"]), block(TOK["theme"]["dark"])
css += [f":root {{\n  color-scheme: light;\n{base}{light}}}",
        f"@media (prefers-color-scheme: dark) {{\n:root:not([data-theme=light]) {{\n  color-scheme: dark;\n{dark}}}\n}}",
        f":root[data-theme=dark] {{\n  color-scheme: dark;\n{dark}}}"]
save(A / "ui" / "tokens.css", "\n\n".join(css) + "\n")


# ------------------------------------------------------------------------------------- contrast check
def lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def contrast(a, b):
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + .05) / (lo + .05)


for theme, t in TOK["theme"].items():
    for fg, bg in [("text", "surface"), ("text", "canvas"), ("text-soft", "surface"), ("text-soft", "canvas"),
                   ("on-action", "action"), ("on-select", "select"), ("on-brand", "brand"), ("select", "surface"),
                   ("select", "sunken"), ("text-soft", "sunken")]:
        c = contrast(t[fg], t[bg])
        if c < 4.5:
            raise SystemExit(f"{theme}: {fg} on {bg} is {c:.2f}:1, needs 4.5:1")
print(f"built {len(ICONS)} icons; all text pairs pass 4.5:1")
