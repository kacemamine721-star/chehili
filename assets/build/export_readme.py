"""Real data for the README pictures, from the pipeline's files (run in the project image, after `burn-scars`
and `daily-danger`). Writes assets/build/readme_data.json; build_brand.py draws it.

Every number in the pictures comes from this file. Nothing is typed by hand.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from chehili import cli
from chehili.settings import load_config

# Sentinel-2 scars to draw, four different forests (effis_id)
SCARS = ["50923", "49801", "646806", "217484"]
SCAR_PX = 60  # metres per drawn pixel: the most frequent class of 3 x 3 Sentinel-2 pixels

out_dir, grid = cli.get_settings().outputs_dir, cli._grid()
mask, _, _ = cli._fire_and_hotspots()
st, names = cli._static()
aoi = st[names.index("aoi")] > 0.5


def blocks(a, k=8):
    h, w = (s // k * k for s in a.shape)
    return a[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))


forest = np.where(blocks(aoi.astype(float)) > 0.3, blocks(mask.astype(float)), -1).round(2).tolist()

# forest fires: VIIRS S-NPP events that start in a forest cell, May to October
ev = pd.read_parquet(cli._interim("events.parquet"))
ev = ev[(ev["cell_id"] >= 0) & ev["month"].between(5, 10)]
r, c = grid.rowcol_from_id(ev["cell_id"].to_numpy())
ev = ev[mask[r, c]].sort_values("n_hotspots")
r, c = grid.rowcol_from_id(ev["cell_id"].to_numpy())
fires = [[round(float(a), 2), round(float(b), 2), int(n)] for a, b, n in zip((c + .5) / 8, (r + .5) / 8, ev["n_hotspots"], strict=True)]

tab = pd.read_csv(out_dir / "tables" / "scars_s2.csv", dtype={"effis_id": str}).set_index("effis_id")
scars = []
for i in SCARS:
    with rasterio.open(cli._data("scars", "s2", f"{i}.tif")) as f:
        s = np.nan_to_num(f.read(2), nan=255)
    k = SCAR_PX // 20
    h, w = (n // k * k for n in s.shape)
    q = s[:h, :w].reshape(h // k, k, w // k, k)
    cls = np.stack([(q == v).sum((1, 3)) for v in range(5)]).argmax(0)
    y, x = np.nonzero(cls)
    cls = cls[y.min():y.max() + 1, x.min():x.max() + 1]
    t = tab.loc[i]
    scars.append({"id": i, "governorate": t["governorate"], "date": t["fire_date"], "ha": int(round(float(t["scar_ha"]), -1)),
                  "rows": ["".join(map(str, row)) for row in cls]})

d = json.loads((out_dir / "metrics" / "daily.json").read_text())
danger = {m: {s["scorer"]: [s["mean"], s["lo"], s["hi"]] for s in d["summary"]
              if s["metric"] == m and s["variant"] == "full"}
          for m in ("capture_top5", "when_auc")}
years = {int(k): int(v) for k, v in ev.groupby("year").size().items()}
blind = {}  # season days without any satellite data, per year (D-109)
for a, b in load_config("danger")["daily"]["blind_days"]:
    blind[str(a)[:4]] = blind.get(str(a)[:4], 0) + (pd.Timestamp(b) - pd.Timestamp(a)).days + 1
res = {"blind_days": blind, "forest_share": forest, "fires": fires, "fires_per_year": years, "scars": scars, "scar_px_m": SCAR_PX,
       "danger": danger, "danger_years": [min(map(int, d["fires_per_year"]["n_fire"])), max(map(int, d["fires_per_year"]["n_fire"]))],
       "danger_fires": sum(d["fires_per_year"]["n_fire"].values()), "governorates": len(cli._region()["boundaries"]["points"])}
Path("/app/assets/build/readme_data.json").write_text(json.dumps(res, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
print({k: (len(v) if hasattr(v, "__len__") else v) for k, v in res.items()}, years, [(s["governorate"], s["date"], s["ha"], len(s["rows"][0]), len(s["rows"])) for s in scars])
