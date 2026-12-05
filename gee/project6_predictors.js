/**
 * tn-wildfire - Project 6 predictors (Earth Engine Code Editor version).
 *
 * Same definitions as src/tn_wildfire/data/gee.py (the Python package is the reference implementation;
 * keep both in sync). Exports, on the fixed analysis grid (EPSG:32632, 250 m, configs/region.yaml):
 *   - static_250m   : aoi, gov_id, terrain, WorldCover fractions, forest_frac, lc_major, pop_log
 *   - cube_YYYY_MM  : 15 monthly predictors of one calendar month (used for samples of the NEXT month)
 *
 * Dataset IDs checked against the Earth Engine catalog on 2026-12-05.
 */

// ---------------------------------------------------------------- grid and study area
var CRS = 'EPSG:32632';
var CELL = 250, X0 = 424000, Y0 = 4155000, W = 760, H = 916;
var TRANSFORM = [CELL, 0, X0, 0, -CELL, Y0];
var GRID = ee.Geometry.Rectangle([X0, Y0 - H * CELL, X0 + W * CELL, Y0], ee.Projection(CRS), false);

// governorates chosen by a point inside each (names vary in spelling)
var POINTS = [
  ['Jendouba', [8.753, 36.678]], ['Beja', [9.204, 36.746]], ['Le Kef', [8.725, 36.037]],
  ['Siliana', [9.358, 35.972]], ['Bizerte', [9.639, 37.037]]
];
var adm1 = ee.FeatureCollection('WM/geoLab/geoBoundaries/600/ADM1').filter(ee.Filter.eq('shapeGroup', 'TUN'));
var govs = ee.FeatureCollection(POINTS.map(function (p, i) {
  return ee.Feature(adm1.filterBounds(ee.Geometry.Point(p[1])).first()).set({gov_id: i + 1, gov_name: p[0]});
}));

function agg(img, reducer) {
  return img.reduceResolution({reducer: reducer, maxPixels: 1024}).reproject({crs: CRS, crsTransform: TRANSFORM});
}

// ---------------------------------------------------------------- static predictors
var aoi = ee.Image(0).paint(govs, 1).rename('aoi');
var govId = ee.Image(0).paint(govs, 'gov_id').rename('gov_id');
var dem = ee.Image('USGS/SRTMGL1_003').select('elevation');
var terrain = ee.Terrain.products(dem);
var asp = terrain.select('aspect').multiply(Math.PI / 180);
var elev = agg(dem.toFloat(), ee.Reducer.mean());
var tpi = elev.subtract(elev.focalMean({radius: 1000, kernelType: 'circle', units: 'meters'}))
  .reproject({crs: CRS, crsTransform: TRANSFORM});
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
var classes = {frac_tree: 10, frac_shrub: 20, frac_grass: 30, frac_crop: 40, frac_built: 50};
var fr = {};
Object.keys(classes).forEach(function (k) { fr[k] = agg(wc.eq(classes[k]).toFloat(), ee.Reducer.mean()).rename(k); });
var popCol = ee.ImageCollection('WorldPop/GP/100m/R2025A/v1/pop')
  .filter(ee.Filter.eq('country', 'TUN')).filter(ee.Filter.eq('year', 2020)).select('population');
var popProj = popCol.first().projection();
// R2025A is settlement-constrained: masked land pixels are 0 people (D-005)
var pop = popCol.mosaic().unmask(0).updateMask(wc.neq(80).reproject(popProj)).setDefaultProjection(popProj);

var staticImg = ee.Image.cat([
  aoi, govId, elev.rename('elevation'),
  agg(terrain.select('slope'), ee.Reducer.mean()).rename('slope'),
  agg(asp.cos(), ee.Reducer.mean()).rename('northness'),
  agg(asp.sin(), ee.Reducer.mean()).rename('eastness'),
  tpi.rename('tpi'),
  fr.frac_tree, fr.frac_shrub, fr.frac_grass, fr.frac_crop, fr.frac_built,
  fr.frac_tree.add(fr.frac_shrub).rename('forest_frac'),
  agg(wc, ee.Reducer.mode()).rename('lc_major'),
  agg(pop.multiply(100), ee.Reducer.mean()).add(1).log().rename('pop_log')
]).toFloat();

// ---------------------------------------------------------------- monthly predictors
function fillGaps(img) {
  var proj = img.projection();
  var filled = img.focalMean({radius: 3, kernelType: 'square', units: 'pixels', iterations: 2});
  return img.unmask(filled.reproject(proj)).setDefaultProjection(proj);
}
function es(tC) { return tC.multiply(17.625).divide(tC.add(243.04)).exp().multiply(6.1094); } // Magnus, hPa

function monthly(year, month) {
  var start = ee.Date.fromYMD(year, month, 1), end = start.advance(1, 'month');

  var era = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR').filterDate(start, end);
  var d = era.map(function (img) {
    var t = img.select('temperature_2m').subtract(273.15);
    var tmax = img.select('temperature_2m_max').subtract(273.15);
    var e = es(img.select('dewpoint_temperature_2m').subtract(273.15));
    return ee.Image.cat([
      t.rename('t2m'), tmax.rename('t2m_max'),
      e.divide(es(t)).multiply(100).min(100).rename('rh'),
      es(t).subtract(e).divide(10).rename('vpd'),
      es(tmax).subtract(e).divide(10).gt(4).rename('hotdry_days'),
      img.select('u_component_of_wind_10m').hypot(img.select('v_component_of_wind_10m')).rename('wind'),
      img.select('volumetric_soil_water_layer_1').rename('swvl1'),
      img.select('surface_solar_radiation_downwards_sum').divide(1e6).rename('ssrd')
    ]);
  });
  var eraM = fillGaps(ee.Image.cat([
    d.select(['t2m', 't2m_max', 'rh', 'vpd', 'wind', 'swvl1', 'ssrd']).mean(),
    d.select('hotdry_days').sum()
  ]).setDefaultProjection(era.first().projection()));

  var ch = ee.ImageCollection('UCSB-CHC/CHIRPS/V3/DAILY_RNL').select('precipitation');
  function sum3(y) {
    var e3 = ee.Date.fromYMD(y, month, 1).advance(1, 'month');
    return ch.filterDate(e3.advance(-3, 'month'), e3).sum();
  }
  var clim = ee.ImageCollection(ee.List.sequence(1991, 2020).map(function (y) { return sum3(y); }));
  var spi3 = sum3(year).subtract(clim.mean()).divide(clim.reduce(ee.Reducer.stdDev()).max(1e-3));
  var chM = fillGaps(ee.Image.cat([
    ch.filterDate(start, end).sum().rename('precip'), spi3.rename('spi3'),
    ch.filterDate(ee.Date.fromYMD(year - 1, 10, 1), ee.Date.fromYMD(year, 4, 1)).sum().rename('rain_wet')
  ]).setDefaultProjection(ch.first().projection()));

  var lstC = ee.ImageCollection('MODIS/061/MOD11A1').filterDate(start, end);
  var lst = fillGaps(lstC.map(function (img) {
    return img.select('LST_Day_1km').updateMask(img.select('QC_Day').bitwiseAnd(3).lte(1))
      .multiply(0.02).subtract(273.15);
  }).mean().rename('lst_day').setDefaultProjection(lstC.first().projection()));

  var viAll = ee.ImageCollection('MODIS/061/MOD13Q1');
  function viOk(img) {
    var nir = img.select('sur_refl_b02').toFloat(), swir2 = img.select('sur_refl_b07').toFloat();
    return ee.Image.cat([img.select('NDVI').multiply(1e-4).rename('ndvi'),
      nir.subtract(swir2).divide(nir.add(swir2)).rename('nbr')]).updateMask(img.select('SummaryQA').lte(1));
  }
  var vi = viAll.filterDate(start, end).map(viOk).mean();
  var ndviClim = viAll.filter(ee.Filter.calendarRange(2003, 2019, 'year'))
    .filter(ee.Filter.calendarRange(month, month, 'month')).map(viOk).select('ndvi').mean();
  var viM = fillGaps(ee.Image.cat([vi.select('ndvi'), vi.select('ndvi').subtract(ndviClim).rename('ndvi_anom'),
    vi.select('nbr')]).setDefaultProjection(viAll.first().projection()));

  return ee.Image.cat([eraM, chM, lst, viM]).select([
    't2m', 't2m_max', 'rh', 'vpd', 'hotdry_days', 'wind', 'swvl1', 'ssrd',
    'precip', 'spi3', 'rain_wet', 'lst_day', 'ndvi', 'ndvi_anom', 'nbr'
  ]).toFloat();
}

// ---------------------------------------------------------------- display and export
var forest = staticImg.select('forest_frac').gte(0.5).and(staticImg.select('aoi'));
Map.centerObject(govs, 8);
Map.addLayer(forest.selfMask(), {palette: ['2e7d32']}, 'Forest cells (tree + shrub >= 50 %)');
Map.addLayer(monthly(2022, 7).select('vpd'), {min: 1, max: 3, palette: ['ffffcc', 'fd8d3c', '800026']},
  'VPD July 2022 (kPa)', false);
Map.addLayer(ee.Image().paint(govs, 0, 2), {palette: ['000000']}, 'Governorates');

function exportImage(img, name) {
  Export.image.toDrive({image: img.unmask(-9999), description: name, folder: 'tn_wildfire', crs: CRS,
    crsTransform: TRANSFORM, region: GRID, maxPixels: 1e9, fileFormat: 'GeoTIFF'});
}
exportImage(staticImg, 'static_250m');
// one task per month; samples of month m use the stack of month m-1 (fire season May-Oct -> April-September)
[2020, 2021, 2022, 2023, 2024, 2025, 2026].forEach(function (y) {
  [4, 5, 6, 7, 8, 9].forEach(function (m) {
    exportImage(monthly(y, m), 'cube_' + y + '_' + (m < 10 ? '0' : '') + m);
  });
});
