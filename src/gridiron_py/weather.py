"""Canonical NFL stadium metadata and Open-Meteo kickoff forecasts powered by native Python `sportweather` v0.2.0.

Delegates all active stadium coordinates, elevations, roof types, timezones, and cached Open-Meteo
kickoff/historical-forecast fetches to `sportweather` (`import sportweather as sw`), sharing the
single per-venue-year Parquet cache across R & Python. Retains only the 3 retired pre-2020 venues
(`OAK`, `SD`, `STL`) needed for legacy `nflverse` games.parquet travel/altitude rows.
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import math
import pathlib
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import sportweather as sw


@dataclass(frozen=True)
class NFLVenue:
    team: str
    stadium: str
    lat: float
    lon: float
    elevation_m: float
    roof_type: str  # "outdoors", "retractable", "dome"
    tz_offset: float  # standard UTC offset in hours (ET=-5, CT=-6, MT=-7, PT=-8)
    timezone: str = "America/New_York"


# Active 32 NFL team codes mapped to canonical stadium names in sportweather/inst/extdata/venues.csv
_TEAM_STADIUM_NAMES: dict[str, str] = {
    "ARI": "State Farm Stadium",
    "ATL": "Mercedes-Benz Stadium",
    "BAL": "M&T Bank Stadium",
    "BUF": "Highmark Stadium",
    "CAR": "Bank of America Stadium",
    "CHI": "Soldier Field",
    "CIN": "Paycor Stadium",
    "CLE": "Huntington Bank Field",
    "DAL": "AT&T Stadium",
    "DEN": "Empower Field at Mile High",
    "DET": "Ford Field",
    "GB": "Lambeau Field",
    "HOU": "NRG Stadium",
    "IND": "Lucas Oil Stadium",
    "JAX": "EverBank Stadium",
    "KC": "Arrowhead Stadium",
    "LA": "SoFi Stadium",
    "LAC": "SoFi Stadium",
    "LV": "Allegiant Stadium",
    "MIA": "Hard Rock Stadium",
    "MIN": "U.S. Bank Stadium",
    "NE": "Gillette Stadium",
    "NO": "Caesars Superdome",
    "NYG": "MetLife Stadium",
    "NYJ": "MetLife Stadium",
    "PHI": "Lincoln Financial Field",
    "PIT": "Acrisure Stadium",
    "SEA": "Lumen Field",
    "SF": "Levi's Stadium",
    "TB": "Raymond James Stadium",
    "TEN": "Nissan Stadium",
    "WAS": "Northwest Stadium",
}

# Retired pre-2020 venues present in historical nflverse games.parquet
_HISTORICAL_NFL_VENUES: dict[str, NFLVenue] = {
    "OAK": NFLVenue("OAK", "Oakland Coliseum", 37.7516, -122.2005, 5.0, "outdoors", -8.0, "America/Los_Angeles"),
    "SD": NFLVenue("SD", "Qualcomm Stadium", 32.7831, -117.1196, 15.0, "outdoors", -8.0, "America/Los_Angeles"),
    "STL": NFLVenue("STL", "Edward Jones Dome", 38.6328, -90.1885, 140.0, "dome", -6.0, "America/Chicago"),
}

_SW_TO_NFL_ROOF = {"open": "outdoors", "indoor": "dome", "retractable": "retractable"}


def _std_tz_offset_hours(tz_name: str) -> float:
    """Standard (winter, Jan 15) UTC offset in hours for an IANA timezone."""
    try:
        off = dt.datetime(2025, 1, 15, 12, 0, tzinfo=ZoneInfo(tz_name)).utcoffset()
        return float(off.total_seconds() / 3600.0) if off is not None else -5.0
    except Exception:
        return -5.0


def _build_nfl_venues() -> dict[str, NFLVenue]:
    teams = list(_TEAM_STADIUM_NAMES.keys())
    lu = sw.lookup_venue([_TEAM_STADIUM_NAMES[t] for t in teams], sport="nfl")
    out: dict[str, NFLVenue] = {}
    for team, row in zip(teams, lu.itertuples(index=False)):
        tz = str(row.timezone) if pd.notna(row.timezone) else "America/New_York"
        sw_roof = str(row.roof_type).lower() if pd.notna(row.roof_type) else "open"
        out[team] = NFLVenue(
            team=team,
            stadium=str(row.venue) if pd.notna(row.venue) else _TEAM_STADIUM_NAMES[team],
            lat=float(row.lat),
            lon=float(row.lon),
            elevation_m=float(row.elevation_m),
            roof_type=_SW_TO_NFL_ROOF.get(sw_roof, "outdoors"),
            tz_offset=_std_tz_offset_hours(tz),
            timezone=tz,
        )
    out.update(_HISTORICAL_NFL_VENUES)
    return out


# Canonical 32 active NFL stadiums (loaded from sportweather) + 3 historical aliases (OAK/SD/STL)
NFL_VENUES: dict[str, NFLVenue] = _build_nfl_venues()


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
    if r in ("dome", "closed", "indoor"):
        return True
    if r in ("outdoors", "open"):
        return False
    if home_team and str(home_team) in NFL_VENUES:
        return NFL_VENUES[str(home_team)].roof_type in ("dome", "retractable")
    return False


def _c_to_f(temp_c: float) -> float:
    return temp_c * 9.0 / 5.0 + 32.0


def _kmh_to_mph(kmh: float) -> float:
    return kmh * 0.621371192


def fetch_openmeteo_kickoff_forecast(
    home_team: str,
    gameday: str,
    gametime_et: str = "13:00",
    *,
    timeout: int = 12,
) -> dict[str, float | str] | None:
    """Fetch live Open-Meteo hourly kickoff forecast via shared `sportweather.fetch_kickoff_window()`."""
    _ = timeout  # sportweather manages retry/timeout internally
    v = NFL_VENUES.get(str(home_team))
    if v is None:
        return None
    if v.roof_type == "dome":
        return {"temp_f": 70.0, "wind_mph": 0.0, "precip_mm": 0.0, "source": "dome_fixed"}

    try:
        parts = str(gametime_et or "13:00").split(":")
        hh, mm = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except Exception:
        hh, mm = 13, 0

    try:
        # nflverse gametimes are always Eastern Time (America/New_York); convert cleanly to UTC
        d_str = pd.Timestamp(gameday).strftime("%Y-%m-%d")
        ko_et = pd.Timestamp(f"{d_str} {hh:02d}:{mm:02d}:00", tz="America/New_York")
        kw = sw.fetch_kickoff_window(
            venue=v.stadium,
            kickoff_local=ko_et,
            sport="nfl",
            lat=v.lat,
            lon=v.lon,
            elevation_m=v.elevation_m,
            roof_type="retractable" if v.roof_type == "retractable" else "open",
            timezone=v.timezone,
            duration_hours=3,
            mode="forecast",
        )
        if not kw or not np.isfinite(kw.get("temp_mean_c", np.nan)):
            return None
        return {
            "temp_f": round(_c_to_f(float(kw["temp_mean_c"])), 1),
            "wind_mph": round(_kmh_to_mph(float(kw["wind_mean_kmh"])), 1),
            "precip_mm": round(float(kw.get("match_rain_mm", 0.0) or 0.0), 2),
            "source": "sportweather_open_meteo_forecast",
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
    """Align pre-2021 nflverse stadium weather to 2021+ Open-Meteo forecast scale."""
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
    """Fetch and cache Open-Meteo `historical_forecast` kickoff weather via `sportweather.fetch_hourly()`.

    Shares `sportweather`'s per-venue-year Parquet archive cache across R & Python and writes the
    per-game kickoff + 2h summary table to `nfl_historical_forecast_weather.parquet`.
    """
    _ = timeout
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
    open_rows = []
    for r in missing.itertuples(index=False):
        ht = str(r.home_team)
        if is_stadium_enclosed(getattr(r, "roof", None), ht):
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
        odf = pd.DataFrame(open_rows)
        odf["lat_r"] = odf["home_team"].map(lambda t: round(NFL_VENUES[str(t)].lat, 4))
        odf["lon_r"] = odf["home_team"].map(lambda t: round(NFL_VENUES[str(t)].lon, 4))
        for (lat_r, lon_r), grp in odf.groupby(["lat_r", "lon_r"]):
            s_min = max(pd.Timestamp("2021-09-01"), grp["gameday_dt"].min() - pd.Timedelta(days=1))
            s_max = min(today_cap, grp["gameday_dt"].max() + pd.Timedelta(days=1))
            try:
                hr = sw.fetch_hourly(lat_r, lon_r, s_min.date(), s_max.date(), mode="historical_forecast")
            except Exception:
                continue
            if hr.empty:
                continue
            hr = hr.set_index("time")
            for r in grp.itertuples(index=False):
                gt = str(getattr(r, "gametime", "13:00") or "13:00")
                try:
                    parts = gt.split(":")
                    hh, mm = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
                except Exception:
                    hh, mm = 13, 0
                ko_utc = pd.Timestamp(
                    f"{r.gameday_dt.strftime('%Y-%m-%d')} {hh:02d}:{mm:02d}:00",
                    tz="America/New_York",
                ).tz_convert("UTC")
                win = hr.loc[(hr.index >= ko_utc) & (hr.index < ko_utc + pd.Timedelta(hours=3))]
                if win.empty:
                    continue
                t_c = pd.to_numeric(win["temp_c"], errors="coerce").dropna()
                w_k = pd.to_numeric(win["wind_kmh"], errors="coerce").dropna()
                p_m = pd.to_numeric(win["rain_mm"], errors="coerce").dropna()
                if t_c.empty or w_k.empty:
                    continue
                rows.append({
                    "game_id": str(r.game_id),
                    "fc_temp_f": round(_c_to_f(float(t_c.mean())), 1),
                    "fc_wind_mph": round(_kmh_to_mph(float(w_k.mean())), 1),
                    "fc_precip_mm": round(float(p_m.sum()), 2) if not p_m.empty else 0.0,
                    "fc_source": "sportweather_historical_forecast",
                })

    new_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["game_id", "fc_temp_f", "fc_wind_mph", "fc_precip_mm", "fc_source"]
    )
    out = pd.concat([existing, new_df], ignore_index=True).drop_duplicates("game_id", keep="last")
    if not out.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    return out
