"""Writes notebooks/project6.ipynb (run inside the container: python notebooks/_build_project6.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("""# Project 6 - Forest fire risk prediction in Northern Tunisia

Monthly forest-fire susceptibility for Jendouba, Beja, Le Kef, Siliana and Bizerte (250 m grid, EPSG:32632),
following Choi, Yun & Chae (2025, *Land* 14:1155). This notebook is a thin layer over the `tn_wildfire` package:
every number below is read from files the pipeline wrote (`outputs/metrics/*.json`, `outputs/tables/*.csv`).

**Environment** (Docker only):
```
docker compose build
docker compose --profile notebook up jupyter      # this notebook
docker compose run --rm tnw <command>             # pipeline steps
```
Pipeline: `static -> cube -> burned (modis, viirs) -> boundaries -> distances -> climatology -> firms -> events
-> samples -> train -> benchmark -> sensitivity -> maps -> figures -> export`."""),
    code("""RUN_PIPELINE = False   # True re-runs every step (needs Earth Engine credentials and a FIRMS MAP_KEY)

import json, subprocess
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
from tn_wildfire.settings import load_config, get_settings
from tn_wildfire.viz import tables as t

pd.set_option("display.max_columns", 30); pd.set_option("display.width", 200)
ROOT = Path("/app") if Path("/app/src/tn_wildfire").exists() else Path.cwd().parent
REP = get_settings().outputs_dir
VERSION = "p6-v1"

if RUN_PIPELINE:
    steps = [["static"], ["cube"], ["burned", "--product", "modis"], ["burned", "--product", "viirs"],
             ["boundaries"], ["distances"], ["climatology"], ["firms"], ["events"], ["samples"], ["train"],
             ["benchmark"], ["sensitivity"], ["maps"], ["figures", "--map-year", "2025"], ["figures", "--map-year", "2026"], ["export"]]
    for s in steps:
        print("tn-wildfire", *s); subprocess.run(["tn-wildfire", *s], check=True)"""),
    md("## 1. Configuration (single source of truth: `configs/*.yaml`)"),
    code("""print(json.dumps(load_config("region")["grid"], indent=1))
print(json.dumps(load_config("datasets")["labels"], indent=1))
print(json.dumps({k: load_config("model")[k] for k in ["seed", "split", "sampling", "screening"]}, indent=1))"""),
    code("""m = json.loads((REP / "metrics" / f"{VERSION}.json").read_text())
maps_m = json.loads((REP / "metrics" / f"{VERSION}_maps.json").read_text())
bench = pd.read_csv(REP / "tables" / f"{VERSION}_benchmark.csv")
preds = pd.read_csv(REP / "tables" / f"{VERSION}_test_predictions.csv")"""),
    md("## 2. Samples and correlation screening (training years only)"),
    code("""display(t.samples(m))
display(pd.DataFrame(m["screening_drops"]))
print("features kept:", m["features"])
display(Image(REP / "figures" / "fig1_study_area.png", width=650))
display(Image(REP / "figures" / "fig2_correlation.png", width=800))"""),
    md("## 3. Baseline vs tuned models (test 2024-2025) and reference baselines"),
    code("""display(t.model_comparison(m))
display(t.model_comparison(m, "test_tf1")[["model", "stage", "F1", "precision", "recall", "threshold"]].head(6))
display(t.tuned_params(m))
display(Image(REP / "figures" / "fig3_confusion.png", width=900))
display(Image(REP / "figures" / "fig4_roc.png", width=550))
display(Image(REP / "figures" / "fig_pr_curves.png", width=550))"""),
    md("### Is the score only the fire season? AUC within each month"),
    code("display(t.within_month_auc(preds))"),
    md("## 4. Predictor importance (permutation, 10 repeats, test set)"),
    code("""display(t.importance(m))
display(Image(REP / "figures" / "fig5_importance.png", width=1000))"""),
    md("## 5. Monthly model vs 4-year average model (question 4)"),
    code("display(t.static_vs_monthly(m))"),
    md("## 6. Extensions: held-out governorates, unseen 2026 season, model benchmark"),
    code("""display(t.spatial_block(m))
display(t.external(m))
display(bench)"""),
    md("### Sensitivity: non-fire buffer, sampling ratio, LST in or out (baseline models)"),
    code("""from tn_wildfire.models import sensitivity as sv
sens = json.loads((REP / "metrics" / f"{VERSION}_sensitivity.json").read_text())
for factor in ["buffer_m", "ratio", "lst"]:
    display(sv.table(sens, factor))
display(Image(REP / "figures" / "fig_sensitivity.png", width=900))"""),
    md("## 7. Risk maps and validation against burned area (MCD64A1 and VNP64A1)"),
    code("""print("class breaks (quintiles of forest cells, 2020-2023):", maps_m["breaks"])
display(t.burned_area(maps_m))
display(t.governorate_classes(maps_m, 2026, "rf"))
for y in [2025, 2026]:
    display(Image(REP / "figures" / f"fig6_maps_{y}.png", width=1000))
    display(Image(REP / "figures" / f"fig_classes_rf_{y}.png", width=650))"""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/project6.ipynb")
print("written notebooks/project6.ipynb")
