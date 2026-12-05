"""The fixed analysis grid (EPSG:32632, 250 m) and conversions between cells, map and lon/lat coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import Transformer


@dataclass(frozen=True)
class Grid:
    """North-up raster grid. (x0, y0) is the upper-left corner in metres of `crs`; rows go south."""

    crs: str
    cell: float
    x0: float
    y0: float
    width: int
    height: int

    @classmethod
    def from_config(cls, cfg: dict) -> Grid:
        g = cfg["grid"]
        return cls(
            g["crs"], float(g["cell"]), float(g["x0"]), float(g["y0"]), int(g["width"]), int(g["height"])
        )

    # --- georeferencing -------------------------------------------------------------------------------
    @property
    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.x0, self.y0, self.cell, self.cell)

    @property
    def crs_transform(self) -> list[float]:
        """Earth Engine `crsTransform` (xScale, xShear, xTranslation, yShear, yScale, yTranslation)."""
        return [self.cell, 0.0, self.x0, 0.0, -self.cell, self.y0]

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) in metres."""
        return self.x0, self.y0 - self.height * self.cell, self.x0 + self.width * self.cell, self.y0

    # --- cells ----------------------------------------------------------------------------------------
    def rowcol(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row/col of map coordinates (metres). Points outside the grid get -1."""
        col = np.floor((np.asarray(x, float) - self.x0) / self.cell).astype(int)
        row = np.floor((self.y0 - np.asarray(y, float)) / self.cell).astype(int)
        out = (row < 0) | (row >= self.height) | (col < 0) | (col >= self.width)
        row[out] = -1
        col[out] = -1
        return row, col

    def cell_id(self, row: np.ndarray, col: np.ndarray) -> np.ndarray:
        row, col = np.asarray(row), np.asarray(col)
        return np.where((row >= 0) & (col >= 0), row * self.width + col, -1)

    def rowcol_from_id(self, cell_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cell_id = np.asarray(cell_id)
        return cell_id // self.width, cell_id % self.width

    def center_xy(self, row: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.x0 + (np.asarray(col) + 0.5) * self.cell
        y = self.y0 - (np.asarray(row) + 0.5) * self.cell
        return x, y

    # --- lon/lat --------------------------------------------------------------------------------------
    def to_xy(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        return t.transform(np.asarray(lon, float), np.asarray(lat, float))

    def to_lonlat(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        return t.transform(np.asarray(x, float), np.asarray(y, float))

    def lonlat_bbox(self, margin_deg: float = 0.0) -> tuple[float, float, float, float]:
        xmin, ymin, xmax, ymax = self.bounds
        xs = np.array([xmin, xmax, xmin, xmax])
        ys = np.array([ymin, ymin, ymax, ymax])
        lon, lat = self.to_lonlat(xs, ys)
        return (
            float(lon.min() - margin_deg),
            float(lat.min() - margin_deg),
            float(lon.max() + margin_deg),
            float(lat.max() + margin_deg),
        )


# --- raster IO on the grid ----------------------------------------------------------------------------
def write_raster(
    path: Path,
    grid: Grid,
    data: np.ndarray,
    band_names: list[str] | None = None,
    nodata: float | None = np.nan,
    cog: bool = True,
) -> Path:
    """Write a (bands, rows, cols) or (rows, cols) array on `grid` as a (Cloud Optimized) GeoTIFF."""
    import rasterio

    arr = data[None] if data.ndim == 2 else data
    if arr.shape[1:] != grid.shape:
        raise ValueError(f"array shape {arr.shape[1:]} does not match grid {grid.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "COG" if cog else "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": arr.shape[0],
        "dtype": arr.dtype.name,
        "crs": grid.crs,
        "transform": grid.transform,
        "compress": "deflate",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        if band_names:
            dst.descriptions = tuple(band_names)
    return path


def read_raster(path: Path, grid: Grid) -> tuple[np.ndarray, list[str]]:
    """Read a raster and check it sits exactly on `grid`; return (bands, rows, cols) float32 and band names."""
    import rasterio

    with rasterio.open(path) as src:
        if src.crs.to_string() != grid.crs or src.shape != grid.shape:
            raise ValueError(f"{path} is not on the analysis grid ({src.crs}, {src.shape})")
        if not np.allclose(tuple(src.transform)[:6], tuple(grid.transform)[:6], atol=1e-6):
            raise ValueError(f"{path} transform {src.transform} differs from grid {grid.transform}")
        arr = src.read(out_dtype="float32", masked=True).filled(np.nan)
        names = [d or f"b{i + 1}" for i, d in enumerate(src.descriptions)]
    return arr, names
