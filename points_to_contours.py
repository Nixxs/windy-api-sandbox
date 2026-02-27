import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
from scipy.interpolate import griddata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon


def parse_levels(level_str):
    vals = sorted(set(float(x.strip()) for x in level_str.split(",") if x.strip()))
    if len(vals) < 2:
        raise ValueError("At least two contour levels required")
    return vals


def interpolate_surface(gdf, value_field, upsample=3):
    xs = np.array([geom.x for geom in gdf.geometry])
    ys = np.array([geom.y for geom in gdf.geometry])
    zs = np.array(gdf[value_field], dtype=float)

    mask = ~np.isnan(zs)
    xs, ys, zs = xs[mask], ys[mask], zs[mask]

    xi = np.linspace(xs.min(), xs.max(), len(np.unique(xs)) * upsample)
    yi = np.linspace(ys.min(), ys.max(), len(np.unique(ys)) * upsample)

    XI, YI = np.meshgrid(xi, yi)

    ZI = griddata(
        (xs, ys),
        zs,
        (XI, YI),
        method="linear"
    )

    ZI = np.nan_to_num(ZI, nan=0.0)

    return xi, yi, ZI


def contourf_to_polygons(xi, yi, ZI, levels):
    """
    Uses matplotlib contourf and extracts polygon geometries safely.
    """
    fig, ax = plt.subplots()

    cf = ax.contourf(xi, yi, ZI, levels=levels)

    features = []

    for i in range(len(cf.levels) - 1):
        lo = cf.levels[i]
        hi = cf.levels[i + 1]

        for seg in cf.allsegs[i]:
            if len(seg) < 3:
                continue

            poly = Polygon(seg)
            if not poly.is_valid:
                poly = poly.buffer(0)

            if not poly.is_empty:
                features.append((poly, lo, hi))

    plt.close(fig)

    return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_path", required=True)
    parser.add_argument("--day", type=int, default=1)
    parser.add_argument("--levels", default="0,1,5,10,20,50,100")
    parser.add_argument("--upsample", type=int, default=3)
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    gdf = gpd.read_file(input_path)

    value_field = f"d{args.day}_mm"
    if value_field not in gdf.columns:
        raise SystemExit(f"Field {value_field} not found")

    levels = parse_levels(args.levels)

    xi, yi, ZI = interpolate_surface(gdf, value_field, args.upsample)

    features = contourf_to_polygons(xi, yi, ZI, levels)

    if not features:
        raise SystemExit("No contour polygons generated.")

    rows = []
    for geom, lo, hi in features:
        rows.append({
            "geometry": geom,
            "day": args.day,
            "lo_mm": lo,
            "hi_mm": hi,
            "cls": f"{int(lo)}_{int(hi)}"
        })

    gdf_out = gpd.GeoDataFrame(rows, crs=gdf.crs)

    gdf_out.to_file(output_path, engine="pyogrio")

    print(f"✔ Wrote contour polygons: {output_path.resolve()}")
    print(f"Field used: {value_field}")
    print(f"Levels: {levels}")
    print(f"Upsample: {args.upsample}x")


if __name__ == "__main__":
    main()
