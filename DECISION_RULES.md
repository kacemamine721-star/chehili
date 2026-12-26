# Decision rules

This file is a short version of the project's decision log. The full log is private. It keeps only the entries behind a
public result. For each one it says which rule was fixed, what the answer was, and what had already been seen.

## Read this first
**Nobody outside the project can check that a rule was written before its result.** This holds for every entry dated up to
2026-12-25, because the log was private. The dates and the order below are the log's own record.

What is **planned** from now on (none of it has happened yet):
- a rule is committed, and pushed, **before** its run;
- the metrics file names that commit;
- the rules for the 2027 test are also deposited on Zenodo.

How to read the years:
- **2024 and 2025 are not blind years.** Their results were used to make decisions.
- **2026 was scored once** for the daily danger and once for the fire spread. It is now used.

Links point to files that hold the numbers. No result number is typed here. Limits written in the rules are given. A file
holds the **latest** run of its command, so it may differ from what an older entry first saw.

The words **wrong wind cap** mark spread results affected by an error in our code (see D-097).

## Danger
### D-020, 2026-12-08: forward-chaining validation
**Rule.** Each year from 2016 to 2025 is predicted by models screened, tuned and fitted on earlier years only. Intervals
resample whole years. The reference is the density of past fires (5 km, fixed before the run) times the share of the month. A
model must beat it to be worth its inputs. 2026 is not used.

**Seen before.** Not recorded.

**Answer.** First run, on five governorates: the three models beat the month-only and weather-only references on average.
None beat past-fire density. That first output is not among the current files.

**Changed since.**
- Past-fire density became a predictor.
- The study zone grew to ten governorates. Vegetation predictors that looked ahead were corrected.
- On ten governorates, the random forest and XGBoost were ahead of fire history within a month. For the share of fires in the
  top 10 % of the area, only the random forest was clearly ahead. See [forward.csv](outputs/tables/forward.csv) and
  [forward_years.csv](outputs/tables/forward_years.csv).
- Those monthly scores used maps later than the fires (D-096). The files now hold the models without them: the random forest
  is still the only one clearly ahead for the top 10 %, by a small margin.

### D-023, 2026-12-08: goal and first bar
**Rule.** The goal is an open data set and an honest baseline, not a high score. A model is kept only if it beats fire
history and the Fire Weather Index (FWI) in forward chaining. Otherwise the simple reference is used. Negative results are
published.

**Seen before.** Not recorded.

**Answer.** This is a principle. It has no result file of its own.

**Changed since.** D-091 raised the bar.

### D-027, 2026-12-08: daily danger on 1 km blocks
**Rule.** Forward chaining 2016-2025, all forest block-days from May to October, with the weather of the day itself. This is
an upper bound of a real forecast. Model parameters were fixed before the first run and not tuned. The log records no written
pass limit for this entry.

**Seen before.** Not recorded.

**Answer.** XGBoost with fire history beats climatology (history times month) and FWI, overall and for the top block-days.
For choosing **which day**, it does not beat plain FWI. See [daily.csv](outputs/tables/daily.csv),
[daily_years.csv](outputs/tables/daily_years.csv) and [daily.json](outputs/metrics/daily.json).

**Changed since.**
- Vegetation layers that looked ahead were corrected. The overall ranking did not change.
- D-096 removed two late maps. The files above now hold the model without them. The first scores are in the git history.
- For "which day", the model is now below FWI and below the simple combined models.
- Expected fire counts differ from observed ones by year. The score is a relative danger, not a probability.

### D-048, 2026-12-09: the MODIS Terra layers are not needed
**Rule.** Written before the run. Remove the Terra layers and compare. They are not needed if the 95 % interval of (without
minus with) includes 0 or lies above it, on the top 10 % capture (monthly) and top 5 % capture (daily).

**Seen before.** Not recorded.

**Answer.** Rule met for the monthly random forest and XGBoost and for the daily XGBoost. The monthly XGBoost loses a little
on secondary scores. No replacement layer was built. See [forward.csv](outputs/tables/forward.csv) and
[daily.csv](outputs/tables/daily.csv) (rows `no_satellite_vegetation`).

**Changed since.**
- Data set 0.1 keeps its scores. The models will run without these layers when 2027 is scored.
- The rows are now from the rerun of D-096.

### D-049, 2026-12-09: model benchmark for the daily danger
**Rule.** Written before the run. Same protocol as D-027, fixed parameters. Other models replace XGBoost only if the 95 %
interval of (candidate minus XGBoost) on the top 5 % capture is entirely above 0. A sequence model (LSTM or GRU) is tried
only if adding longer weather memory to XGBoost helps.

**Seen before.** Not recorded.

**Answer.** XGBoost stays. No candidate passes. Longer weather memory and the day of the week add nothing that passes, so no
sequence model was tried. See [daily_benchmark.csv](outputs/tables/daily_benchmark.csv) and
[daily_benchmark_years.csv](outputs/tables/daily_benchmark_years.csv).

**Changed since.** This benchmark used the two late maps of D-096. The log records no rerun of it.

### D-079, 2026-12-12: daily probability, and the 2026 test
**Rule.** Written before any run.
- Calibration: Platt scaling fitted on earlier test years only. It replaces the raw score only if the 95 % interval of
  (calibrated minus raw) log loss is entirely below 0.
- 2026, once, models trained on 2013-2025: XGBoost "holds" if its top 5 % capture is above climatology and above FWI, with
  both intervals above 0. FWI is "still best at the day" if no model's interval above FWI is above 0.
- Nothing is changed after seeing 2026.

**Seen before.** The forward-chaining scores of D-027 and D-049, and that expected fire counts missed by year.

**Answer.**
- Calibration: rule not met. The output stays a relative danger. See
  [daily_calibration.csv](outputs/tables/daily_calibration.csv),
  [daily_calibration_bins.csv](outputs/tables/daily_calibration_bins.csv) and
  [daily_calibration_years.csv](outputs/tables/daily_calibration_years.csv).
- 2026: XGBoost does **not** hold by the rule. It is above FWI but not clearly above climatology. FWI is still not beaten at
  choosing the day. See [daily_external.json](outputs/metrics/daily_external.json),
  [daily_external.csv](outputs/tables/daily_external.csv) and
  [daily_external_intervals.csv](outputs/tables/daily_external_intervals.csv).

**Changed since.**
- A fault in the calibration solver was fixed on forward years, before any 2026 score was written or read.
- The 2026 scores belong to the model **with** the late maps of D-096. 2026 is not scored again.
- The calibration files above were rewritten for the model without the maps. The verdict is the same.

### D-091, 2026-12-25: the bar includes simple combined models
**Rule.** A model is kept only if it beats fire history, FWI **and** the simple models that combine them, with the 95 %
interval of the difference above 0 (top 5 % capture daily, top 10 % monthly).

**Seen before.** The daily results were seen first, so this is no test for the daily model. A combined monthly reference was
believed to be new and unseen.

**Answer.** That premise was wrong. The "new" monthly reference was the existing one under a new name, and its result was
already published. **The monthly comparison is not a new test.** The bar stays. At that time the daily XGBoost and the
monthly random forest passed it; the monthly XGBoost and neural network did not. See
[forward.csv](outputs/tables/forward.csv).

**Changed since.** D-096: run again without the late maps. The same models pass, the random forest by a small margin.

### D-092, 2026-12-25: three checks of the daily baseline
**Rule.** Written before the runs, on 2016-2025. 2026 is not opened.
- Uncertainty: the lead over the additive model is robust if its 95 % intervals are above 0 when resampling weeks and when
  resampling 25 km squares.
- Place: with Kasserine left out of training, XGBoost "travels" if its lead there has an interval above 0.
- FWI: its percentile (rank against earlier years at the same weather cell) replaces raw FWI as reference if the interval of
  (percentile minus raw) is above 0.

**Seen before.** Not recorded.

**Answer.**
- The lead is **fragile**: it holds when weeks are resampled, not when 25 km squares are. See
  [daily_week_block_intervals.csv](outputs/tables/daily_week_block_intervals.csv).
- Transfer to Kasserine is **not shown**. See [daily_kasserine.csv](outputs/tables/daily_kasserine.csv).
- The FWI percentile replaces raw FWI as the weather reference. See
  [daily_fwi_percentile.csv](outputs/tables/daily_fwi_percentile.csv).

**Changed since.**
- The three checks were first run on the model with the late maps (D-096), where the lead passed over places by a small
  margin. The answers and files above are from the second run, without the maps.
- The percentile is now one of the pipeline's references (rows `fwi_pct` of [daily.csv](outputs/tables/daily.csv)).

### D-096, 2026-12-25: no map later than the fires
**Rule.** The daily model used a 2020 population map and 2026 roads for test years from 2016 on. This was a mistake, and the
published models of version 0.1 used them. Both maps leave the models, whatever the score. The daily XGBoost is kept only if
it still passes the bar of D-091.

**Seen before.** The average loss without both maps. Its interval against the simple models had not been seen.

**Answer.** The daily XGBoost and the monthly random forest still pass without them, the forest by a small margin. The
monthly XGBoost and neural network do not. All simple references kept exactly the same scores. See
[daily_no_late_maps.csv](outputs/tables/daily_no_late_maps.csv) and [forward.csv](outputs/tables/forward.csv). Two weaknesses of the
daily model remain: it is below the simple models for
choosing the day, and its lead over fire history for the place alone is not shown.

**Changed since.** The same day, the rule was extended to the monthly models, before any new monthly score.

### D-099, 2026-12-25: the daily models with a real forecast
**Rule.** Seasons 2024 and 2025. The weather of the scored day comes from an archived forecast of one or two days before; everything
older is observed. The control must give back the published scores. Two questions: how much is lost, and does XGBoost still beat fire
history on the top 5 % capture (interval over weeks above 0)?

**Seen before.** The scores of both years with the observed weather.

**Answer.** With the forecast of one day before, no loss is shown for any model, but few fires make the intervals wide, so a loss of
several points is not excluded. That XGBoost beats fire history on the top 5 % is not shown on these two years, with the forecast or with
the observed weather. The forecast wind is stronger than the one the models learned from, so danger levels would need a correction.
Table: `outputs/tables/daily_forecast.csv`.

### D-101, 2026-12-25: one candidate, the mean of two models
**Rule.** One candidate only: the mean of the logits of XGBoost and the additive model, equal weights, nothing tuned. It replaces
XGBoost only if it passes the bar of D-091, if its lead over the additive model holds when weeks and when 25 km squares are
resampled, and if it is not worse than the additive model at choosing the day.

**Seen before.** Every score of both models on these years, never a mean of the two.

**Answer.** All three hold, so `blend` is the daily model. To be confirmed on 2027. See [daily.csv](outputs/tables/daily.csv).

**Changed since.** D-106: the lead over the additive model comes mostly from one governorate, Bizerte. Outside it, a lead is
**not shown**. See [daily_by_governorate.csv](outputs/tables/daily_by_governorate.csv). D-109: run again without the blind days.

### D-105, 2026-12-25: a longer fire history from MODIS
**Rule.** Fires seen by MODIS in 2003-2011 are added to the fire history. Kept only if the top 5 % capture improves with an interval above 0.

**Answer.** Not kept. MODIS saw few forest fires here before 2012.

### D-106, 2026-12-25: a drought layer leaves the monthly models
**Rule.** The normal of the drought index `spi3` is taken over 1991-2020, so it holds years later than some test years. It is no longer
a predictor, whatever the scores become. The daily models never used it.

**Seen before.** The monthly scores with it.

**Answer.** Without it the random forest still passes the bar, by a small margin; XGBoost and the neural network still do not. The simple
references did not change. See [forward.csv](outputs/tables/forward.csv).

### D-109, 2026-12-25: days when the satellite was blind
**Rule.** Suomi-NPP gave no data at all in some periods, and the tables called these days "no fire". A blind period is a run of 4 days or
more, May to October, without any detection, industry included. Rows without fire on these days leave the daily models; the other rows
stay the same, so the scores of the years before the first blind period must not change. The days stay out whatever the scores become.
2026 is not scored again.

**Seen before.** The daily scores with these days.

**Answer.** The control passed. The models that passed the bar still pass it. The list of the periods is in
[danger.yaml](configs/danger.yaml) (`blind_days`), the scores in [daily.csv](outputs/tables/daily.csv).

## Data set
### D-102, 2026-12-25: against the official fire statistics
**Rule.** Fires and burnt area by governorate and year, against the official table of the forest service. They agree in ranking if the
Spearman correlation is at least 0.7.

**Answer.** The area agrees, the number of fires does not: satellites see a small part of the fires that foresters count, and that part
changes from year to year. See [official_statistics.csv](outputs/tables/official_statistics.csv).

### D-103, 2026-12-25: burn scars against a Copernicus emergency map
**Rule.** Fires of July 2026 mapped by other people. Our scar is supported if its overlap (Dice) is at least 0.8 and not below that of EFFIS.

**Answer.** Supported, **after a correction made once the scores were seen**: two fires touch and had to be compared as one. One event only.

### D-104, 2026-12-25: live fuel moisture measured in Tunisia
**Rule.** Our main moisture scenario is supported if the median of the measured shrubs is nearer to it than to the two others.

**Answer.** Supported in the north-west in summer. August is drier. Nothing for Kasserine, almost nothing for Aleppo pine.

### D-107, 2026-12-25: is our Fire Weather Index right?
**Rule.** Written before the download. Our index against the official Copernicus one (GEFF, ERA5), May to October 2012-2025, for each
weather cell that serves a forest block and its nearest official cell. Ours is supported if the rank correlation over the days has a
median of at least 0.9 over the cells and no cell below 0.8. The mean difference is reported, not judged. 2026 is not opened.

**Answer.** Supported. As a reference score the official index does the same as ours. Both use the same family of weather data, so this
is not a check against weather stations. Table: `outputs/tables/official_fwi.csv`.

### D-108, 2026-12-25: does the fire list miss fires?
**Rule.** Sentinel-3 fire pixels of 2020-2025 in the forest mask, grouped at 2 km and 2 days. The list misses few fires if the interval of
the share it holds (a detection within 2 km and 1 day) is above 90 %, and misses some if it is below.

**Answer.** It misses some. Most of what it misses is weak and seen in one pass; another VIIRS satellite does not see most of it either.
The blind periods of D-109 were found by looking for the reason.

### D-110, 2026-12-25: are the fires seen only by Sentinel-3 real?
**Rule.** Newly burnt ground on Sentinel-2, 30 days after against 30 days before, against random forest places on the same dates. Some are
real if the interval of the share with a trace is above the 5 % of the random places. Groups near another fire are left out. Whatever the
answer, nothing from Sentinel-3 enters the fire list, the labels or the history.

**Seen before.** D-108.

**Answer.** Some are real. Most are not settled: no trace is not a false alarm. They are published apart, in
[sentinel3_only.csv](outputs/tables/sentinel3_only.csv).

### D-111, 2026-12-25: can a complex model beat the daily model?
**Rule.** Written before any of the models was built. Seven entrants, one version each, against `blend` on the same rows, 2016-2025, each
year predicted from earlier years: TabICLv2 (a pretrained table model), a GRU on the last 30 days, the same GRU pretrained on
Mediterranean fires, `blend` with satellite embeddings of the year before (2019-2025), a small U-Net on daily maps, and two fair controls (XGBoost with
the same 30 days, the simple model with a smooth map). Settings are chosen on 2015 only. On the share of fires in the top 5 %:
- **Better:** the 99.3 % interval (seven entrants) is above 0 when years, weeks and 25 km squares are resampled, and it is not worse at
  choosing the day.
- **Worse:** the 95 % interval is below 0 in all three. **As good as:** it stays within 3 points in all three. **Otherwise: not settled.**
- No second version, no new entrant after the scores, all results published. 2026 is not opened.

**Seen before.** Every score of the earlier models on these years.

**Answer.** None is better, so `blend` stays. The simple model with a map is worse than `blend`; the six others are not settled. The test
cannot exclude a gain of several points, so it does not prove that simple models are better. TabICLv2 is the nearest; most of its lead
comes from 2022. Tables: `outputs/tables/daily_complex_models.csv`, `daily_complex_models_years.csv`, `daily_complex_models_seeds.csv`.

## Fire spread and engine
### D-063, 2026-12-10: a fuel model per pixel in ForeFire
**Rule.** Written before the run. Calibration fires only, with land cover of the year before each fire. The fuel map beats
one fuel everywhere only if its median overlap with the final outline is higher **and** it is higher in more than half of the
fires. Nothing is tuned.

**Seen before.** The one-fuel reference run, which made fires far too large.

**Answer.** The fuel map beat one fuel by the rule. Both were still far too large. See
[forefire.json](outputs/metrics/forefire.json) and [forefire_fuels.csv](outputs/tables/forefire_fuels.csv).

**Changed since.**
- "The fuel map is close in the first hours" is **withdrawn**. A fire that does not spread at all did better.
- An audit found fronts that stopped for ever after damp hours, and late scores limited by the simulation box.
- After fixing this (D-067), the verdict against one fuel is only partly supported.
- The later arrival-time and speed measures (D-073) favour the fuel map again.

### D-067, 2026-12-11: no frozen fronts, and fairer scoring
**Rule.** Written before the run; two points were corrected after approval and still before the run.
- On burnable land the no-wind rate is never under 2 m per hour.
- One value per fire and time band. Growth is also scored without the start area. "No spread" is a reference.
- Fuels are compared only where at most one fire in ten reaches the box edge.
- The 2026 test fires are refused unless asked by an explicit option.
- The change is kept whatever the scores say.

**Seen before.** The D-063 results and the audit that found the frozen fronts.

**Answer.** Fronts no longer freeze. ForeFire did not beat "no spread" in any time band. From 9 hours on the simulated area
was far too large. See [forefire_bands.csv](outputs/tables/forefire_bands.csv).

### D-069 to D-071, 2026-12-11: three input changes
Each rule was written before its run, to be kept whatever the score. Before each, the earlier results were known. Files:
[forefire.json](outputs/metrics/forefire.json), [forefire_bands.csv](outputs/tables/forefire_bands.csv).

- **D-069**, wind factor per fuel model: the wind factor was not the cause of the overspread.
- **D-070**, fields as stubble from 1 July: a real part of the overspread, not the main one.
- **D-071**, simulation box margin from 3 km to 10 km: the true size of the late error appeared.

### D-072, 2026-12-11: one rate factor, fitted leaving years out
**Mark: these runs had the wrong wind cap and were run again (D-097), 2026 excepted. The files now hold the corrected runs.**

**Rule.** Written before the code. One factor on every spread rate, from a grid fixed before the runs. It is fitted on burnt
area, on other years' tier A fires, and judged by overlap on the held-out year.
- One number is enough if the median area ratio is within 0.8 to 1.25 in every comparable time band.
- ForeFire beats "no spread" if its overlap is higher in more than half of the fires in each comparable band.
- Tier A and tier B are never pooled.

**Seen before.** The overspread of D-071, and that the error seemed to grow with time.

**Answer.** One number was not enough on tier A, by a small margin; it was enough on tier B. It did not beat "no spread" on
either tier. See [forefire_calibration.json](outputs/metrics/forefire_calibration.json),
[forefire_calibration.csv](outputs/tables/forefire_calibration.csv) and
[forefire_calibration_gate.csv](outputs/tables/forefire_calibration_gate.csv).

**Changed since.** D-097: the claim that the whole spread rate scales with the factor was false. The answers are the same on the corrected runs.

### D-073, 2026-12-11: arrival time and rate of spread
**Mark (scores at the fitted factor): these runs had the wrong wind cap and were run again (D-097), 2026 excepted.**

**Rule.** Written before the code ran on any fire. Arrival time agreement as published by Filippi and others (2014), an
arrival error in hours, and a forward rate of spread error (share within 35 %, after Cruz and Alexander, 2013). The speed
measure is crude, so it is reported and decides nothing.

**Seen before.** The D-071 overspread.

**Answer.** The fuel map also beats one fuel on these measures. Against "no spread" the answer depends on the measure; the
overlap rule of D-072 stays the one used. With the fitted factor the head of the fire was much too slow. See
[forefire_gate.csv](outputs/tables/forefire_gate.csv), [forefire_arrival.csv](outputs/tables/forefire_arrival.csv) and
[forefire_calibration_gate.csv](outputs/tables/forefire_calibration_gate.csv).

### D-075, 2026-12-12: area against the burn scar
**Mark (held-out factor rows): these runs had the wrong wind cap and were run again (D-097), 2026 excepted.**

**Rule.** Written before the code. Compare the area at the last pass with the Sentinel-2 burn scar. Flagged scars are kept
apart. The scar is not independent of the outline.

**Seen before.** The results against the outline, including D-072.

**Answer.** With factor 1, runs were many times too large, and "no spread" overlapped better in most fires. With the fitted
factor the median area was close to the scar. See [forefire_scar.csv](outputs/tables/forefire_scar.csv) and
[forefire_scar_summary.csv](outputs/tables/forefire_scar_summary.csv).

### D-080, 2026-12-12: which wind has the right direction
**Rule.** Written before any result; the station coverage condition was relaxed, also before any result. A wind is "direction
usable" if its median angle to the fire's axis is under 45 degrees **and** it beats ERA5-Land. A separate run turns the wind
along the observed axis, only to test the engine.

**Seen before.** A diagnostic that had found the ERA5-Land wind direction to be the main cause.

**Answer.** No wind tested was usable. With the wind along the axis, the fire shapes became elongated, but runs at factor 1
stayed many times too large. The table of wind candidates is not published. For the axis run, see
[forefire_axiswind.json](outputs/metrics/forefire_axiswind.json),
[forefire_axiswind_passes.csv](outputs/tables/forefire_axiswind_passes.csv) and
[forefire_axiswind_gate.csv](outputs/tables/forefire_axiswind_gate.csv).

**Changed since.**
- "Engine cleared" is **withdrawn**. The run imposes the direction, so it does not validate the engine.
- A hint that the problem was in night hours was not supported by a later check.
- D-086 corrects the wording: the winds are imprecise, not "false".
- D-093 found that ForeFire's shape in a steady wind does not match its own speed law.

### D-083, 2026-12-12: an ensemble over wind directions
**Mark: these runs had the wrong wind cap and were run again (D-097), 2026 excepted. The files now hold the corrected runs.**

**Rule.** Written before any code. Twelve wind directions per fire, weighted by the other years' fires, read as a burn
probability. Questions: does it beat "no spread", a growing circle, and the single run (lower Brier score in more than half
of the fires, every comparable band)? Is it reliable (calibration error at most 0.1, a convention)?

**Seen before.** That no wind had a usable direction, and the single-run results.

**Answer.** It does not pass. It does not beat "no spread" in every band and is not reliable in the early bands. It beats the
circle and the single run. See [forefire_ensemble.json](outputs/metrics/forefire_ensemble.json),
[forefire_ensemble_scores.csv](outputs/tables/forefire_ensemble_scores.csv) and
[forefire_ensemble_reliability.csv](outputs/tables/forefire_ensemble_reliability.csv).

**Changed since.** A follow-up found that the early unreliability cannot be separated from the pixel size of the satellite.
"The runs grow too much in every direction at first" is a lead, not a finding.

### D-084, 2026-12-13: scores at the size of a satellite pixel
**Mark: these runs had the wrong wind cap and were run again (D-097), 2026 excepted. The files now hold the corrected runs.**

**Rule.** Written before the code. Score on 375 m blocks as well as on 75 m points. The 2026 test reports both, with the
block scale as the main one.

**Seen before.** The D-083 results.

**Answer.** It beats "no spread" more clearly from 9 hours on, still not at the first pass, and is still not reliable. See
[forefire_ensemble_pixel.json](outputs/metrics/forefire_ensemble_pixel.json) and
[forefire_ensemble_pixel_scores.csv](outputs/tables/forefire_ensemble_pixel_scores.csv).

**Changed since.** D-097: on the corrected runs it no longer beats the circle in every band (a tie at the first pass).

### D-085, 2026-12-13: the 2026 test fires, run once
**Mark: with the wrong wind cap; 2026 will not be run again.** The factor 1 runs are not affected.

**Rule.** Written before any code read a 2026 fire. Everything frozen as in calibration. The measures and questions of D-072,
D-073, D-075, D-083 and D-084. The test is complete when the measures are written and the report says where ForeFire fails.
The one-fuel reference was dropped, said in advance. Nothing is tuned afterwards.

**Seen before.** The calibration results of D-083 and D-084.

**Answer.** The test was completed, and ForeFire **did not pass its own skill rules on 2026**. By the overlap rule, the
single run did not beat "no spread". The ensemble was not reliable. The single run ended too small against the outline and
the scar. See [forefire_gate2026.json](outputs/metrics/forefire_gate2026.json),
[forefire_gate2026_pixel.json](outputs/metrics/forefire_gate2026_pixel.json),
[forefire_gate2026_single_gate.csv](outputs/tables/forefire_gate2026_single_gate.csv) and
[forefire_gate2026_where.csv](outputs/tables/forefire_gate2026_where.csv).

**Changed since.**
- During the run, before any score was read, a case with no whole weather hour between two passes was fixed.
- D-097: the conclusion that the fitted speed is not stable across years rests on runs with the wrong cap. On the corrected runs up to 2025, leaving out 2021 moves the factor by one grid step.

### D-086, 2026-12-13: is the wind direction really wrong?
**Rule.** Written before any result. The wind is right while the fire grows if the median angle between each growth step and
the wind of the same hours is under 45 degrees. Also check the code's direction convention and the fire axis. Two more tests
(fuel and slope; viewing angle) were added before their own results, after earlier parts were read.

**Seen before.** The wind results of D-080.

**Answer.** The code convention is right and the axis is fair, but no wind passes. The winds are better than chance and too
imprecise for a single run. Fuel and slope do not explain the growth. Part of the observed growth comes from the satellite's
viewing angle. The numbers are not in `outputs/`.

**Changed since.** The convention test had read runs with the wrong wind cap. Repeated on the corrected runs: same answer.

### D-088, 2026-12-25: growth made by the viewing angle
**Rule.** Written before any result, calibration fires only. The rate factor is robust if it moves at most one grid step when
edge-of-view effects are removed. The tier A list is robust if at least 80 % of fires keep four growth steps. The angle adds
growth if the difference between wide and similar views has a 95 % interval above 0.

**Seen before.** The viewing effect found in D-086.

**Answer.** The factor was robust, the tier A list was not, and the angle does add growth. The tier letter says how a fire
was seen, not only how it grew. The numbers are not in `outputs/`.

**Changed since.** The factor question had read runs with the wrong wind cap. Repeated on the corrected runs: still robust.

### D-090, 2026-12-25: three tests on saved files
**Mark: these runs had the wrong wind cap and were run again (D-097), 2026 excepted. The files now hold the corrected runs.**

**Rule.** Written before any run, fires up to 2025.
- Is there strong wind in the calibration fires, and if not, why?
- ForeFire beats a simple ellipse only if the single run and the ensemble both do, with a 95 % interval above 0. A second
  ellipse, with a speed fitted on other years, was added before any ellipse was computed.
- The ensemble's range is good if the real area falls inside its 10-90 % range in 70 to 90 % of fires. Below 50 %, no
  probability is shown.

**Seen before.** That ERA5-Land never reaches strong wind in these fires, that arrival times fit poorly, and the overlap of
ForeFire and of "no spread". No ellipse or ensemble area had been seen.

**Answer.** By the rule, ForeFire does not beat the ellipse. The range test says stop. So there is no click-to-simulate and
no spread probability for the public. ERA5-Land is too weak in strong wind (narrowly, by the rule), and the strong wind case is not covered by any
score. See [forefire_ellipse_area.json](outputs/metrics/forefire_ellipse_area.json),
[forefire_ellipse.csv](outputs/tables/forefire_ellipse.csv) and
[forefire_area_range.csv](outputs/tables/forefire_area_range.csv).

### D-093, 2026-12-25: criteria for an own engine, and one engine test
**Rule.** Written before any answer. Test: ForeFire on flat ground, one fuel, constant wind. Its numerics are sound if the
area is within 0.95 to 1.05 of the exact shape of its own speed law, and changes by under 5 % at half the step. An own engine
is started only if all four hold: failures come from the engine; no open engine does the job; it could be shown better on
unused fires before the end of the 2027 season; it does not delay data set 0.2.

**Seen before.** Not recorded.

**Answer.** Numerics **not sound**. Without wind the area is exact. In stronger wind the fire is far too wide. The cause is
not proven. Strong wind runs of this setup should not be trusted. See
[forefire_exact_shape.csv](outputs/tables/forefire_exact_shape.csv). Lighter winds were added after the answer, and only
reported: [forefire_exact_shape_light_wind.csv](outputs/tables/forefire_exact_shape_light_wind.csv).

**Changed since.** The sentence "past verdicts stand" is **withdrawn**. It holds for factor 1 runs only.

### D-095, 2026-12-25: no own engine now
**Rule.** The four criteria of D-093.

**Seen before.** The engine test of D-093.

**Answer.** Not now. It could hardly be shown better in time, and it would delay data set 0.2. It is not shown that the
failures come from the engine. The question reopens if a strong-wind fire is well observed, if a use needs thousands of runs,
or if an exact front beats the corrected ForeFire on unseen fires.

### D-097, 2026-12-25: the rate factor was applied wrongly
**Rule.** Written before the rerun. Our code applied the factor in a way that also lowered ForeFire's wind cap. So with a
factor below 1, spread stopped rising with the wind too early. The fix scales time instead. One rerun only, same factor grid
and questions, fires up to 2025. 2026 is not run again. Factor 1 runs must give the same areas as before. If the fitted
factor is the smallest of the grid, it counts as "not found". No further run on these fires; the next test is on 2027 fires.

**Seen before.** All the earlier results with the wrong cap.

**Answer.** The factor 1 runs are identical, and the main answers do not change on the corrected runs. One factor is not enough on
tier A. ForeFire does not beat "no spread" in every band, its probabilities are not reliable, it is not shown to beat an ellipse with a
fitted speed, and the real area is outside its range in most fires. What changed: the factor now depends slightly on the years used, and
at the block scale the ensemble only ties with the circle at the first pass, so it no longer beats it. The files of D-072, D-073, D-075,
D-083, D-084 and D-090 hold the corrected runs. The 2026 scores of D-085 keep the mark. Not affected: D-080, D-093 and other factor 1 runs.
