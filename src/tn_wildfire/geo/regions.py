"""Study-area polygons (governorates) as clean polygonal geometries."""

from __future__ import annotations

from pathlib import Path


def polygonal(geom):
    """Keep only the polygon parts of a geometry (Earth Engine may return GeometryCollections for coastal units,
    whose outline cannot be drawn)."""
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        parts = []
        for g in geom.geoms:
            if isinstance(g, Polygon):
                parts.append(g)
            elif isinstance(g, MultiPolygon):
                parts.extend(g.geoms)
        if not parts:
            raise ValueError("geometry has no polygon part")
        return MultiPolygon(parts)
    raise TypeError(f"unexpected geometry type {geom.geom_type}")


def load_governorates(path: Path):
    """GeoDataFrame of the governorates (EPSG:4326) with polygonal geometries, sorted by gov_id."""
    import geopandas as gpd

    g = gpd.read_file(path)
    g["geometry"] = g.geometry.apply(polygonal)
    return g.sort_values("gov_id").reset_index(drop=True)
