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
