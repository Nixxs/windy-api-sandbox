import os
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import geopandas as gpd
from shapely.geometry import Point
from dotenv import load_dotenv

WINDY_URL = "https://api.windy.com/api/point-forecast/v2"


def ms_to_iso_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_grid_points(min_lon, min_lat, max_lon, max_lat, spacing_deg):
    if spacing_deg <= 0:
        raise ValueError("GRID_SPACING_DEG must be > 0")

    lon = min_lon
    while lon <= max_lon + 1e-12:
        lat = min_lat
        while lat <= max_lat + 1e-12:
            yield (lon, lat)
            lat += spacing_deg
        lon += spacing_deg


def windy_point_forecast(lat: float, lon: float, key: str, model: str = "gfs", timeout: int = 20) -> dict:
    payload = {
        "lat": lat,
        "lon": lon,
        "model": model,
        "parameters": ["precip"],
        "levels": ["surface"],
        "key": key,
    }
    r = requests.post(WINDY_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def aggregate_daily_totals_mm(resp: dict, days: int, day_hours: int = 24) -> dict:
    """
    Produces totals for Day1..DayN where:
      Day1 window = ts[0] -> ts[0] + day_hours
      Day2 window = ts[0] + day_hours -> +2*day_hours
      ...
    Windy precip values are meters over past 3h at each timestamp. Convert to mm and sum.
    """
    ts = resp.get("ts")
    vals_m = resp.get("past3hprecip-surface")
    units = (resp.get("units") or {}).get("past3hprecip-surface")

    if not isinstance(ts, list) or not isinstance(vals_m, list) or len(ts) != len(vals_m):
        raise ValueError("Unexpected Windy response: missing ts or precip array mismatch")

    if units != "m":
        raise ValueError(f"Unexpected units '{units}'. Expected 'm' for past3hprecip-surface")

    if days <= 0:
        raise ValueError("DAYS must be > 0")

    anchor_ms = int(ts[0])
    window_ms = int(day_hours * 3600 * 1000)

    out = {
        "anchor_utc": ms_to_iso_utc(anchor_ms),
        "horizon_utc": ms_to_iso_utc(int(ts[-1])),
    }

    # Pre-convert to mm once
    ts_mm = [(int(t), float(v) * 1000.0) for t, v in zip(ts, vals_m)]

    for d in range(1, days + 1):
        start_ms = anchor_ms + (d - 1) * window_ms
        end_ms = start_ms + window_ms

        total_mm = 0.0

        # include values where timestamp is within (start, end]
        for t_ms, mm in ts_mm:
            if t_ms <= start_ms:
                continue
            if t_ms > end_ms:
                break
            total_mm += mm

        # Shapefile-safe field names (<=10 chars)
        out[f"d{d}_mm"] = total_mm
        # Optional: start time per day (string)
        out[f"d{d}_sutc"] = ms_to_iso_utc(start_ms)

    return out


def main():
    load_dotenv()

    key = os.getenv("WINDY_POINT_FORECAST_KEY", "").strip()
    if not key:
        raise SystemExit("Missing WINDY_POINT_FORECAST_KEY in .env")

    model = os.getenv("WINDY_MODEL", "gfs").strip() or "gfs"
    spacing_deg = float(os.getenv("GRID_SPACING_DEG", "0.02"))
    days = int(os.getenv("DAYS", "5"))
    day_hours = int(os.getenv("AGG_HOURS", "24"))  # keep 24 unless you want “days” to be 12h etc.

    # Example bbox (Perth-ish). Replace with your AOI.
    # minLon, minLat, maxLon, maxLat
    min_lon, min_lat, max_lon, max_lat = (115.75, -32.05, 115.95, -31.85)

    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    features = []
    warnings_seen = set()

    points = list(build_grid_points(min_lon, min_lat, max_lon, max_lat, spacing_deg))
    total_points = len(points)
    print(f"Grid points: {total_points} (spacing={spacing_deg}°) | model={model} | days={days} | day_hours={day_hours}")

    for idx, (lon, lat) in enumerate(points, start=1):
        row = {
            "geometry": Point(lon, lat),
            "lon": lon,
            "lat": lat,
            "model": model,
        }

        try:
            resp = windy_point_forecast(lat=lat, lon=lon, key=key, model=model)
            if resp.get("warning"):
                warnings_seen.add(resp["warning"])

            agg = aggregate_daily_totals_mm(resp, days=days, day_hours=day_hours)

            # a couple of useful metadata fields
            row["anch_utc"] = agg["anchor_utc"]   # <=10 chars field name
            row["hor_utc"] = agg["horizon_utc"]

            # add d1_mm..dN_mm (and d1_sutc..)
            for k, v in agg.items():
                if k in ("anchor_utc", "horizon_utc"):
                    continue
                row[k] = v

        except Exception as e:
            row["error"] = str(e)[:240]
            # still include day fields so schema stays consistent
            for d in range(1, days + 1):
                row[f"d{d}_mm"] = math.nan
                row[f"d{d}_sutc"] = ""

        features.append(row)

        if idx % 10 == 0 or idx == total_points:
            print(f"  processed {idx}/{total_points}")

    if warnings_seen:
        print("\nWindy warnings:")
        for w in warnings_seen:
            print(f"  - {w}")

    gdf = gpd.GeoDataFrame(features, crs="EPSG:4326")

    out_path = out_dir / "rainfall_forecast_points.shp"
    # Use pyogrio engine to avoid Fiona/GDAL build pain where possible
    gdf.to_file(out_path, engine="pyogrio")

    print(f"\nWrote: {out_path.resolve()}")
    print("Style by d1_mm..d5_mm etc (graduated).")


if __name__ == "__main__":
    main()
