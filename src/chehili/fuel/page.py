"""The map-check page as one file that can be sent to somebody. Standard library only."""

from __future__ import annotations

import base64
import json
import random
import re
from pathlib import Path

FILES = {"ui/leaflet.css": "vendor/leaflet/leaflet.css", "ui/leaflet.js": "vendor/leaflet/leaflet.js",
         "ui/favicon.svg": "brand/favicon.svg", "ui/tokens.css": "ui/tokens.css", "ui/chehili.css": "ui/chehili.css",
         "ui/icons.js": "ui/icons.js", "map-check.js": "ui/map-check.js"}


def reorder(points: list, per_turn: int, seed: int) -> list:
    """Same points in a new order; every turn (one point per class) stays together, so any first part is balanced."""
    rng = random.Random(seed)
    turns = [points[i:i + per_turn] for i in range(0, len(points), per_turn)]
    rng.shuffle(turns)
    return [p for t in turns for p in rng.sample(t, len(t))]


def build(assets: Path, key: str, points: list) -> str:
    """HTML with styles, scripts, fonts and points inside. Only the satellite pictures come from the internet."""
    def uri(path: Path, kind: str) -> str:
        return f"data:{kind};base64," + base64.b64encode(path.read_bytes()).decode()

    def text(name: str) -> str:
        if name == "points.js":
            return f"const SAMPLE = {json.dumps({'id': key, 'points': points})};"
        return (assets / FILES[name]).read_text(encoding="utf-8")

    def style(m: re.Match) -> str:
        css = re.sub(r'url\("\.\./fonts/([\w.]+)"\)', lambda f: f'url("{uri(assets / "fonts" / f[1], "font/woff2")}")',
                     text(m[1]))
        return f"<style>\n{css}\n</style>"

    html = (assets / "ui" / "map-check.html").read_text(encoding="utf-8")
    html = re.sub(r'<link rel="stylesheet" href="([^"]+)">', style, html)
    html = re.sub(r'<script src="([^"]+)"></script>', lambda m: f"<script>\n{text(m[1])}\n</script>", html)
    return html.replace("ui/favicon.svg", uri(assets / FILES["ui/favicon.svg"], "image/svg+xml"))
