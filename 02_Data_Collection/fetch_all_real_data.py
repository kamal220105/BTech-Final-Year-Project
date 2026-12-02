"""
Milestone 2 Complete Real-Data Downloader (Run in Antigravity / local laptop)
-----------------------------------------------------------------------------
Fetches 1 full year (8,760 hours, 2025 non-leap year) of 100% REAL hourly data
from Open-Meteo (free, no API key required) for both Indian offshore sites:
  1. Historical Weather API (ERA5): wind_speed_100m -> scaled to 90m (alpha=0.14)
  2. Marine API: sea_level_height_msl (tides), ocean_current_velocity,
                 ocean_current_direction, and sea_surface_temperature (SST)

Saves clean, aligned 8,760-row CSVs:
  - gujarat_resource_hourly_REAL.csv
  - tamilnadu_resource_hourly_REAL.csv

Prints full coverage diagnostics (null counts, units, min/mean/max) and NEVER
fabricates missing values.

Usage:
    python fetch_all_real_data.py
(Uses Python standard library — no pandas installation required.)
"""

import csv
from datetime import datetime
import json
import os
import urllib.request

YEAR = 2025  # Complete 365-day (8,760-hour) non-leap year with full Marine + ERA5 coverage
START_DATE = f"{YEAR}-01-01"
END_DATE = f"{YEAR}-12-31"
ALPHA_OFFSHORE = 0.14
SCALE_100_TO_90 = (90.0 / 100.0) ** ALPHA_OFFSHORE

SITES = [
    {
        "name": "Gujarat (Pipavav / Gulf of Khambhat)",
        "out_csv": "gujarat_resource_hourly_REAL.csv",
        "lat": 20.6917,
        "lon": 71.5472,
        "deep_temp_C": None,  # Shallow gulf (10-20 m); no OTEC
    },
    {
        "name": "Tamil Nadu (Offshore Tuticorin / Gulf of Mannar)",
        "out_csv": "tamilnadu_resource_hourly_REAL.csv",
        "lat": 8.7500,
        "lon": 78.5500,
        "deep_temp_C": 7.0,   # NIOT 1,000 m cold-water intake design temperature
    },
]


def fetch_json(url: str) -> dict:
    try:
        import requests
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()
        return resp.json()
    except ImportError:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            return json.loads(resp.read().decode("utf-8"))


def safe_round(val, ndigits: int):
    return round(val, ndigits) if val is not None else None


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fieldnames = [
        "timestamp_ist",
        "hour_of_year",
        "month",
        "wind_speed_100m_ms",
        "wind_speed_90m_ms",
        "tide_height_m",
        "tidal_velocity_ms",
        "current_direction_deg",
        "sst_C",
        "deep_temp_C",
        "delta_T_C",
    ]

    for site in SITES:
        lat, lon = site["lat"], site["lon"]
        print(f"\n=== Fetching {site['name']} ({lat}, {lon}) for {YEAR} ===")

        # 1. Real ERA5 Hourly Wind Speed (100 m)
        wind_url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={lat}&longitude={lon}"
            f"&start_date={START_DATE}&end_date={END_DATE}"
            "&hourly=wind_speed_100m"
            "&wind_speed_unit=ms"
            "&timezone=Asia%2FKolkata"
        )
        wind_json = fetch_json(wind_url)
        wind_units = wind_json.get("hourly_units", {})
        raw_wind_100m = wind_json["hourly"]["wind_speed_100m"]
        raw_times = wind_json["hourly"]["time"]

        is_wind_kmh = wind_units.get("wind_speed_100m") == "km/h"
        wind_100m = [
            (w / 3.6 if (w is not None and is_wind_kmh) else w)
            for w in raw_wind_100m
        ]
        wind_90m = [
            safe_round(w * SCALE_100_TO_90, 3) if w is not None else None
            for w in wind_100m
        ]

        # 2. Real Marine API: Sea Level Height (MSL), Ocean Current Velocity & Direction, SST
        marine_url = (
            "https://marine-api.open-meteo.com/v1/marine"
            f"?latitude={lat}&longitude={lon}"
            f"&start_date={START_DATE}&end_date={END_DATE}"
            "&hourly=sea_level_height_msl,ocean_current_velocity,ocean_current_direction,sea_surface_temperature"
            "&timezone=Asia%2FKolkata"
        )
        marine_json = fetch_json(marine_url)
        m_units = marine_json.get("hourly_units", {})
        m_hourly = marine_json["hourly"]
        print("Marine API units returned:", m_units)

        n = len(raw_times)
        tide_h = m_hourly.get("sea_level_height_msl") or [None] * n
        raw_curr_v = m_hourly.get("ocean_current_velocity") or [None] * n
        curr_dir = m_hourly.get("ocean_current_direction") or [None] * n
        sst = m_hourly.get("sea_surface_temperature") or [None] * n

        is_curr_kmh = m_units.get("ocean_current_velocity") == "km/h"
        curr_v = [
            safe_round(v / 3.6 if (v is not None and is_curr_kmh) else v, 4)
            for v in raw_curr_v
        ]

        deep_temp = site["deep_temp_C"]
        rows = []
        for idx in range(n):
            dt = datetime.fromisoformat(raw_times[idx])
            s_val = sst[idx]
            d_t = (
                round(s_val - deep_temp, 2)
                if (deep_temp is not None and s_val is not None)
                else None
            )
            rows.append({
                "timestamp_ist": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "hour_of_year": idx + 1,
                "month": dt.month,
                "wind_speed_100m_ms": safe_round(wind_100m[idx], 3),
                "wind_speed_90m_ms": wind_90m[idx],
                "tide_height_m": safe_round(tide_h[idx], 3),
                "tidal_velocity_ms": curr_v[idx],
                "current_direction_deg": safe_round(curr_dir[idx], 1),
                "sst_C": safe_round(s_val, 2),
                "deep_temp_C": deep_temp,
                "delta_T_C": d_t,
            })

        out_path = os.path.join(script_dir, site["out_csv"])
        with open(out_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: ("" if v is None else v) for k, v in r.items()})

        print(f"Saved {site['out_csv']} ({len(rows)} rows)")
        for col in ["wind_speed_90m_ms", "tide_height_m", "tidal_velocity_ms", "sst_C", "delta_T_C"]:
            vals = [r[col] for r in rows if r[col] is not None]
            if vals:
                print(
                    f"  {col:20s}: non-null={len(vals):4d}/{n} | "
                    f"min={min(vals):.3f}, mean={sum(vals)/len(vals):.3f}, max={max(vals):.3f}"
                )
            else:
                print(f"  {col:20s}: ALL NULL (not applicable or unavailable from API)")


if __name__ == "__main__":
    main()
