import argparse
import math
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box


def infer_spacing_deg(gdf: gpd.GeoDataFrame) -> float:
    """
    Infer grid spacing (degrees) from point coordinates by finding the smallest
    non-zero difference in lon/lat values.
    Assumes a regular grid and EPSG:4326.
    """
    xs = sorted(set([round(p.x, 12) for p in gdf.geometry]))
    ys = sorted(set([round(p.y, 12) for p in gdf.geometry]))

    def min_nonzero_diff(vals):
        diffs = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
        diffs = [d for d in diffs if d > 1e-12]
        return min(diffs) if diffs else None

    dx = min_nonzero_diff(xs)
    dy = min_nonzero_diff(ys)

    if dx is None or dy is None:
        raise ValueError("Could not infer spacing. Are there enough unique lon/lat values?")

    # In a perfect grid dx==dy; we’ll take the smaller to be safe.
    return float(min(dx, dy))


def points_to_square_polys(gdf_pts: gpd.GeoDataFrame, spacing_deg: float) -> gpd.GeoDataFrame:
    half = spacing_deg / 2.0

    # Build a square around each point
    polys = []
    for geom in gdf_pts.geometry:
        x, y = geom.x, geom.y
        polys.append(box(x - half, y - half, x + half, y + half))

    gdf_poly = gdf_pts.copy()
    gdf_poly["geometry"] = polys
    return gdf_poly


def classify_mm(val: float, breaks):
    # breaks like [0, 1, 5, 20, 9999]
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "NoData"
    for i in range(len(breaks) - 1):
        lo, hi = breaks[i], breaks[i + 1]
        if val >= lo and val < hi:
            return f"{lo}-{hi}"
    return f"{breaks[-2]}+"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input point shapefile")
    ap.add_argument("--out", dest="out", default="output/rainfall_polygons.shp", help="Output polygon shapefile")
    ap.add_argument("--spacing", type=float, default=0.0, help="Grid spacing in degrees (0 = infer from points)")
    ap.add_argument("--dissolve-day", type=int, default=0, help="If set (1..N), dissolve by class for that day field")
    ap.add_argument("--breaks", default="0,1,5,20,9999", help="Comma breaks for classification (for dissolve)")
    args = ap.parse_args()

    in_path = Path(args.inp)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gdf_pts = gpd.read_file(in_path)
    if gdf_pts.empty:
        raise SystemExit("Input has no features")

    # Prefer EPSG:4326 points (lon/lat). If not, you can reproject here.
    if gdf_pts.crs is None:
        raise SystemExit("Input CRS is undefined. Expected EPSG:4326.")
    # If it's not 4326, you can uncomment:
    # gdf_pts = gdf_pts.to_crs("EPSG:4326")

    spacing = args.spacing if args.spacing > 0 else infer_spacing_deg(gdf_pts)
    print(f"Using spacing_deg = {spacing}")

    gdf_poly = points_to_square_polys(gdf_pts, spacing)

    # Write polygon grid layer
    gdf_poly.to_file(out_path, engine="pyogrio")
    print(f"Wrote polygon grid: {out_path.resolve()}")

    # Optional: dissolve by rainfall class for a given day
    if args.dissolve_day:
        d = args.dissolve_day
        field = f"d{d}_mm"
        if field not in gdf_poly.columns:
            raise SystemExit(f"Field '{field}' not found in input. Available: {list(gdf_poly.columns)}")

        breaks = [float(x.strip()) for x in args.breaks.split(",")]
        class_field = f"d{d}_cls"  # <=10 chars? this is 6-7 chars, OK.
        gdf_poly[class_field] = gdf_poly[field].apply(lambda v: classify_mm(v, breaks))

        # Dissolve contiguous polygons per class (merges all polygons of same class)
        gdf_diss = gdf_poly.dissolve(by=class_field, as_index=False)

        diss_path = out_path.with_name(out_path.stem + f"_d{d}_diss.shp")
        gdf_diss.to_file(diss_path, engine="pyogrio")
        print(f"Wrote dissolved polygons: {diss_path.resolve()}")


if __name__ == "__main__":
    main()
