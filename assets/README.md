# Chehili assets

| Folder | Content |
|---|---|
| `brand/` | Mark, lockups (Latin, Arabic, bilingual; light and dark), favicon, app icons, web manifest, README banner and pictures (light and dark), social card, `tiles/` (icons on yellow, for pages we do not style) |
| `icons/` | 33 interface icons on a 12 x 12 grid, `currentColor`; `icons.svg` holds all of them as symbols |
| `map/` | MapLibre sprites (1x, 2x, light and dark): places, fire detections, patterns for simulated area and missing data |
| `fonts/` | Handjet (name, place names) and Rubik (interface), Latin and Arabic, SIL OFL 1.1 |
| `ui/` | `tokens.css` (generated), `chehili.css` (components), `kit.html` (overview), `replay.html` (a real 2026 fire) |
| `build/` | Sources and scripts |

`design-tokens.json`, `build/mark.txt` and `build/icons.txt` are the sources. Never edit a generated file.

```sh
sh assets/build/build.sh                                                          # logo, icons, sprites, tokens.css
docker compose run --rm --entrypoint python chehili assets/build/export_data.py 562345   # replay data
docker compose run --rm --entrypoint python chehili assets/build/export_readme.py          # banner map and README pictures
```

Run `build.sh` after `export_readme.py`. `export_data.py` takes the `effis_id` of a fire in `outputs/tables/progression_fires.csv`.
`build_fonts.py` subsets the two fonts from github.com/google/fonts (`ofl/handjet`, `ofl/rubik`).

## Rules

1. Orange and red mean fire. Only fire data uses them; buttons, errors and decoration never do.
2. Observed is solid, simulated is dashed. Land without a value is dotted, never drawn as low risk.
3. Every map layer shows its date.
4. Icons at 12, 24, 36 or 48 px; the mark at multiples of 16 px.
5. The Arabic name keeps the dots under its final ya: never crop the lockup.
