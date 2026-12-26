"""Maps later than the fires are never predictors (rule 3, D-096)."""

from chehili.danger import daily
from chehili.features.extract import LATE_MAPS, predictor_columns


def test_late_maps_are_refused_by_every_model():
    cols = predictor_columns(["slope", "pop_log", "aoi"], ["ndvi", "spi3"], ["dist_road_m", "dist_crop_m"])
    assert cols == ["slope", "dist_crop_m", "ndvi"]
    assert not LATE_MAPS & {*daily.STATIC, *daily.WEATHER, *daily.MONTHLY, *daily.WINDOWS}
