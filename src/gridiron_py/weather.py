"""Canonical NFL stadium metadata (coordinates, elevation, roof, timezone) and Open-Meteo kickoff forecasts.

Follows ``sportweather`` conventions:
- Automatic roof zeroing for ``dome`` / ``closed`` stadiums (wind = 0, cold = 0, precip = 0).
- Exact stadium elevation in meters (notably Denver Empower Field at 1,609 m) and timezone offset
  for cross-country travel / body-clock features.
- Live Open-Meteo hourly forecast lookup for upcoming outdoor NFL fixtures (with graceful offline fallback).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
from typing import Any

import numpy as np
import pandas as pd
import requests


@dataclass(frozen=True)
class NFLVenue:
    team: str
    stadium: str
    lat: float
    lon: float
    elevation_m: float
    roof_type: str  # "outdoors", "retractable", "dome"
    tz_offset: float  # standard UTC offset in hours (ET=-5, CT=-6, MT=-7, PT=-8)


# Canonical 32 NFL home stadiums (plus historical aliases OAK/SD/STL/LA/WAS)
NFL_VENUES: dict[str, NFLVenue] = {
    "ARI": NFLVenue("ARI", "State Farm Stadium", 33.5276, -112.2626, 330.0, "retractable", -7.0),
    "ATL": NFLVenue("ATL", "Mercedes-Benz Stadium", 33.7554, -84.4008, 305.0, "retractable", -5.0),
    "BAL": NFLVenue("BAL", "M&T Bank Stadium", 39.2780, -76.6227, 10.0, "outdoors", -5.0),
    "BUF": NFLVenue("BUF", "Highmark Stadium", 42.7738, -78.7870, 260.0, "outdoors", -5.0),
    "CAR": NFLVenue("CAR", "Bank of America Stadium", 35.2258, -80.8528, 225.0, "outdoors", -5.0),
    "CHI": NFLVenue("CHI", "Soldier Field", 41.8623, -87.6167, 180.0, "outdoors", -6.0),
    "CIN": NFLVenue("CIN", "Paycor Stadium", 39.0955, -84.5161, 150.0, "outdoors", -5.0),
    "CLE": NFLVenue("CLE", "Huntington Bank Field", 41.5061, -81.6995, 180.0, "outdoors", -5.0),
    "DAL": NFLVenue("DAL", "AT&T Stadium", 32.7473, -97.0945, 185.0, "retractable", -6.0),
    "DEN": NFLVenue("DEN", "Empower Field at Mile High", 39.7439, -105.0201, 1609.0, "outdoors", -7.0),
    "DET": NFLVenue("DET", "Ford Field", 42.3400, -83.0456, 185.0, "dome", -5.0),
    "GB": NFLVenue("GB", "Lambeau Field", 44.5013, -88.0622, 195.0, "outdoors", -6.0),
    "HOU": NFLVenue("HOU", "NRG Stadium", 29.6847, -95.4107, 15.0, "retractable", -6.0),
    "IND": NFLVenue("IND", "Lucas Oil Stadium", 39.7601, -86.1639, 215.0, "retractable", -5.0),
    "JAX": NFLVenue("JAX", "EverBank Stadium", 30.3239, -81.6373, 5.0, "outdoors", -5.0),
    "KC": NFLVenue("KC", "Arrowhead Stadium", 39.0489, -94.4839, 265.0, "outdoors", -6.0),
    "LA": NFLVenue("LA", "SoFi Stadium", 33.9535, -118.3390, 40.0, "dome", -8.0),
    "LAC": NFLVenue("LAC", "SoFi Stadium", 33.9535, -118.3390, 40.0, "dome", -8.0),
    "LV": NFLVenue("LV", "Allegiant Stadium", 36.0909, -115.1833, 665.0, "dome", -8.0),
    "MIA": NFLVenue("MIA", "Hard Rock Stadium", 25.9580, -80.2389, 4.0, "outdoors", -5.0),
    "MIN": NFLVenue("MIN", "U.S. Bank Stadium", 44.9736, -93.2575, 255.0, "dome", -6.0),
    "NE": NFLVenue("NE", "Gillette Stadium", 42.0909, -71.2643, 80.0, "outdoors", -5.0),
    "NO": NFLVenue("NO", "Caesars Superdome", 29.9511, -90.0812, 2.0, "dome", -6.0),
    "NYG": NFLVenue("NYG", "MetLife Stadium", 40.8128, -74.0742, 3.0, "outdoors", -5.0),
    "NYJ": NFLVenue("NYJ", "MetLife Stadium", 40.8128, -74.0742, 3.0, "outdoors", -5.0),
    "PHI": NFLVenue("PHI", "Lincoln Financial Field", 39.9008, -75.1675, 8.0, "outdoors", -5.0),
    "PIT": NFLVenue("PIT", "Acrisure Stadium", 40.4468, -80.0158, 225.0, "outdoors", -5.0),
    "SEA": NFLVenue("SEA", "Lumen Field", 47.5952, -122.3316, 6.0, "outdoors", -8.0),
    "SF": NFLVenue("SF", "Levi's Stadium", 37.4033, -121.9694, 15.0, "outdoors", -8.0),
    "TB": NFLVenue("TB", "Raymond James Stadium", 27.9759, -82.5033, 12.0, "outdoors", -5.0),
    "TEN": NFLVenue("TEN", "Nissan Stadium", 36.1665, -86.7713, 130.0, "outdoors", -6.0),
    "WAS": NFLVenue("WAS", "Northwest Stadium", 38.9076, -76.8645, 55.0, "outdoors", -5.0),
    # Historical team abbreviations in nflverse games.parquet
    "OAK": NFLVenue("OAK", "Oakland Coliseum", 37.7516, -122.2005, 5.0, "outdoors", -8.0),
    "SD": NFLVenue("SD", "Qualcomm Stadium", 32.7831, -117.1196, 15.0, "outdoors", -8.0),
    "STL": NFLVenue("STL", "Edward Jones Dome", 38.6328, -90.1885, 140.0, "dome", -6.0),
}


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles between two (lat, lon) coordinates."""
    r = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def travel_context(home_team: str, away_team: str, location: str = "Home") -> dict[str, float]:
    """Return away travel miles, timezone shift (signed hours), altitude_m, and neutral-site flag."""
    hv = NFL_VENUES.get(str(home_team))
    av = NFL_VENUES.get(str(away_team))
    is_neutral = 1.0 if str(location or "").lower() == "neutral" else 0.0
    if hv is None or av is None:
        return {"travel_miles": 0.0, "tz_shift_abs": 0.0, "away_east_to_west": 0.0, "altitude_km": 0.0, "is_neutral": is_neutral}
    miles = haversine_miles(av.lat, av.lon, hv.lat, hv.lon)
    tz_diff = hv.tz_offset - av.tz_offset  # negative if traveling east->west, positive if west->east
    return {
        "travel_miles": float(miles / 1000.0),  # scaled in thousands of miles
        "tz_shift_abs": float(abs(tz_diff)),
        "away_east_to_west": float(max(0.0, -tz_diff)),
        "altitude_km": float(hv.elevation_m / 1000.0) if is_neutral < 0.5 else 0.0,
        "is_neutral": is_neutral,
    }


def is_stadium_enclosed(roof_val: Any, home_team: str | None = None) -> bool:
    """True when the game is played under a dome or closed roof (zero wind/cold/precip)."""
    r = str(roof_val or "").strip().lower()
    if r in ("dome", "closed"):
        return True
    if r in ("outdoors", "open"):
        return False
    if home_team and str(home_team) in NFL_VENUES:
        return NFL_VENUES[str(home_team)].roof_type in ("dome", "retractable")
    return False


def fetch_openmeteo_kickoff_forecast(
    home_team: str,
    gameday: str,
    gametime_et: str = "13:00",
    *,
    timeout: int = 12,
) -> dict[str, float | str] | None:
    """Fetch live Open-Meteo hourly forecast (temp_f, wind_mph, precip_mm) near kickoff for outdoor stadiums."""
    v = NFL_VENUES.get(str(home_team))
    if v is None:
        return None
    if v.roof_type == "dome":
        return {"temp_f": 70.0, "wind_mph": 0.0, "precip_mm": 0.0, "source": "dome_fixed"}

    try:
        hour_et = int(str(gametime_et or "13:00").split(":")[0])
    except Exception:
        hour_et = 13
    # Convert ET kickoff hour to UTC (+5h standard in Nov-Jan)
    hour_utc = (hour_et + 5) % 24
    date_str = pd.Timestamp(gameday).strftime("%Y-%m-%d")

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": round(v.lat, 4),
        "longitude": round(v.lon, 4),
        "hourly": "temperature_2m,wind_speed_10m,precipitation",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "timezone": "UTC",
        "start_date": date_str,
        "end_date": date_str,
    }
    try:
        r = requests.get(url, params=params, timeout=timeout)
        if r.status_code != 200:
            return None
        payload = r.json()
        hourly = payload.get("hourly", {})
        temps = hourly.get("temperature_2m", [])
        winds = hourly.get("wind_speed_10m", [])
        precs = hourly.get("precipitation", [])
        if not temps or hour_utc >= len(temps):
            return None
        # Average over kickoff + next 2 hours (~3h game window)
        hi = min(len(temps), hour_utc + 3)
        t_val = float(np.nanmean(temps[hour_utc:hi]))
        w_val = float(np.nanmean(winds[hour_utc:hi]))
        p_val = float(np.nansum(precs[hour_utc:hi]))
        return {
            "temp_f": round(t_val, 1),
            "wind_mph": round(w_val, 1),
            "precip_mm": round(p_val, 2),
            "source": "open_meteo_forecast",
        }
    except Exception:
        return None


# Empirically fitted on 2021-2024 outdoor NFL games (n=638) matching Open-Meteo
# historical_forecast 10m wind/temp scale to nflverse stadium observations.
EMPIRICAL_WIND_SLOPE: float = 0.489
EMPIRICAL_WIND_INTERCEPT: float = 3.20
EMPIRICAL_WIND_RESID_SD: float = 2.94
EMPIRICAL_TEMP_SLOPE: float = 0.995
EMPIRICAL_TEMP_INTERCEPT: float = 0.47
EMPIRICAL_TEMP_RESID_SD: float = 3.83


def simulate_forecast_parity_weather(
    temp_f: np.ndarray,
    wind_mph: np.ndarray,
    *,
    lead_days: float = 1.5,
    seed: int = 42,
    add_noise: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Align pre-2021 nflverse stadium weather to 2021+ Open-Meteo forecast scale.

    Empirically calibrated on 2021-2024 outdoor NFL games (n=638) where Open-Meteo
    kickoff forecasts exhibit compressed wind scale (slope=0.489, intercept=3.20 mph,
    corr=0.649) and near-unity temperature mapping (slope=0.995, intercept=0.47 F,
    corr=0.977). Defaults to deterministic mean-preserving alignment (``add_noise=False``)
    to avoid attenuating pre-2021 wind regression slopes; set ``add_noise=True`` for
    stochastic forecast-error simulation scaled by ``sqrt(lead_days / 1.5)``.
    """
    w = np.asarray(wind_mph, dtype=np.float64)
    t = np.asarray(temp_f, dtype=np.float64)
    w_base = EMPIRICAL_WIND_SLOPE * w + EMPIRICAL_WIND_INTERCEPT
    t_base = EMPIRICAL_TEMP_SLOPE * t + EMPIRICAL_TEMP_INTERCEPT
    if add_noise:
        rng = np.random.default_rng(seed)
        l_scale = math.sqrt(max(0.1, float(lead_days)) / 1.5)
        w_base = w_base + rng.normal(0.0, EMPIRICAL_WIND_RESID_SD * l_scale, len(w))
        t_base = t_base + rng.normal(0.0, EMPIRICAL_TEMP_RESID_SD * l_scale, len(t))
    w_fc = np.where(np.isfinite(w), np.maximum(0.0, w_base), np.nan)
    t_fc = np.where(np.isfinite(t), t_base, np.nan)
    return t_fc, w_fc


def sync_nfl_historical_forecast_weather(
    games: pd.DataFrame,
    cache_dir: str | pathlib.Path = r"C:\dev\local_odds_cache\nfl",
    *,
    force: bool = False,
    timeout: int = 25,
) -> pd.DataFrame:
    """Fetch and cache Open-Meteo ``historical_forecast`` kickoff weather for NFL games (2021+).

    Queries ``historical-forecast-api.open-meteo.com/v1/forecast`` once per unique home stadium
    across its 2021+ game window (~25 HTTP calls total) and caches per-game kickoff + 2h mean
    ``fc_temp_f``, ``fc_wind_mph``, and ``fc_precip_mm`` to ``nfl_historical_forecast_weather.parquet``.
    Dome/closed games receive fixed indoor values (70 F, 0 mph, 0 mm).
    """
    cache_path = pathlib.Path(cache_dir) / "nfl_historical_forecast_weather.parquet"
    g = games[pd.to_numeric(games["season"], errors="coerce") >= 2021].copy()
    g["gameday_dt"] = pd.to_datetime(g["gameday"], errors="coerce")
    g = g[g["gameday_dt"].notna()].copy()
    today_cap = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)

    existing = pd.read_parquet(cache_path) if (cache_path.exists() and not force) else pd.DataFrame(
        columns=["game_id", "fc_temp_f", "fc_wind_mph", "fc_precip_mm", "fc_source"]
    )
    have_ids = set(existing["game_id"].astype(str)) if not existing.empty else set()
    need_past = g[g["gameday_dt"] <= today_cap].copy()
    missing = need_past[~need_past["game_id"].astype(str).isin(have_ids)].copy()
    if missing.empty and not existing.empty:
        return existing

    rows: list[dict[str, Any]] = []
    # Handle dome / closed games immediately without network calls
    open_rows = []
    for r in missing.itertuples(index=False):
        ht = str(r.home_team)
        enclosed = is_stadium_enclosed(getattr(r, "roof", None), ht)
        if enclosed:
            rows.append({
                "game_id": str(r.game_id),
                "fc_temp_f": 70.0,
                "fc_wind_mph": 0.0,
                "fc_precip_mm": 0.0,
                "fc_source": "dome_fixed",
            })
        elif ht in NFL_VENUES:
            open_rows.append(r)

    if open_rows:
        import time
        odf = pd.DataFrame(open_rows)
        # Group by stadium coordinates to share NYG/NYJ (MetLife) and LA/LAC (SoFi)
        odf["lat_r"] = odf["home_team"].map(lambda t: round(NFL_VENUES[str(t)].lat, 4))
        odf["lon_r"] = odf["home_team"].map(lambda t: round(NFL_VENUES[str(t)].lon, 4))
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
        for (lat_r, lon_r), grp in odf.groupby(["lat_r", "lon_r"]):
            s_min = max(pd.Timestamp("2021-09-01"), grp["gameday_dt"].min() - pd.Timedelta(days=1))
            s_max = min(today_cap, grp["gameday_dt"].max() + pd.Timedelta(days=1))
            resp = None
            for attempt in range(3):
                try:
                    resp = requests.get(
                        url,
                        params={
                            "latitude": lat_r,
                            "longitude": lon_r,
                            "hourly": "temperature_2m,wind_speed_10m,precipitation",
                            "temperature_unit": "fahrenheit",
                            "wind_speed_unit": "mph",
                            "timezone": "UTC",
                            "start_date": s_min.strftime("%Y-%m-%d"),
                            "end_date": s_max.strftime("%Y-%m-%d"),
                        },
                        timeout=timeout,
                    )
                    if resp.status_code == 200:
                        break
                    time.sleep(1.0 * (attempt + 1))
                except Exception:
                    time.sleep(1.0 * (attempt + 1))
            if resp is None or resp.status_code != 200:
                continue
            time.sleep(0.15)
            hourly = resp.json().get("hourly", {})
            ts = hourly.get("time", [])
            temps = hourly.get("temperature_2m", [])
            winds = hourly.get("wind_speed_10m", [])
            precs = hourly.get("precipitation", [])
            t_idx = {t_str: i for i, t_str in enumerate(ts)}

            for r in grp.itertuples(index=False):
                gt = str(getattr(r, "gametime", "13:00") or "13:00")
                try:
                    hour_et = int(gt.split(":")[0])
                except Exception:
                    hour_et = 13
                dt_utc = r.gameday_dt + pd.Timedelta(hours=hour_et + 5)
                key = dt_utc.strftime("%Y-%m-%dT%H:00")
                idx = t_idx.get(key)
                if idx is None:
                    continue
                hi = min(len(temps), idx + 3)
                t_sl = [x for x in temps[idx:hi] if x is not None]
                w_sl = [x for x in winds[idx:hi] if x is not None]
                p_sl = [x for x in precs[idx:hi] if x is not None]
                if not t_sl or not w_sl:
                    continue
                rows.append({
                    "game_id": str(r.game_id),
                    "fc_temp_f": round(float(np.mean(t_sl)), 1),
                    "fc_wind_mph": round(float(np.mean(w_sl)), 1),
                    "fc_precip_mm": round(float(np.sum(p_sl)), 2) if p_sl else 0.0,
                    "fc_source": "open_meteo_historical_forecast",
                })

    new_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["game_id", "fc_temp_f", "fc_wind_mph", "fc_precip_mm", "fc_source"]
    )
    out = pd.concat([existing, new_df], ignore_index=True).drop_duplicates("game_id", keep="last")
    if not out.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    return out
