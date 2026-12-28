"""Free nflverse-data parquet ingestion for gridironverse (cached in C:/dev/local_odds_cache/nfl)."""
from __future__ import annotations

import pathlib
from typing import Iterable

import pandas as pd
import requests

NFL_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\nfl")
NFLVERSE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"


def _download_parquet(url: str, dest: pathlib.Path, *, force: bool = False) -> pathlib.Path | None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 1024:
        return dest
    r = requests.get(url, timeout=60, allow_redirects=True)
    if r.status_code != 200 or len(r.content) < 512:
        return None
    tmp = dest.with_suffix(".parquet.tmp")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def sync_nflverse_data(
    seasons: Iterable[int] = (2021, 2022, 2023, 2024, 2025, 2026),
    cache_dir: pathlib.Path = NFL_CACHE_DIR,
    *,
    force: bool = False,
) -> dict[str, pathlib.Path]:
    """Download games, weekly player stats, snap counts, and injury reports from nflverse-data."""
    out: dict[str, pathlib.Path] = {}
    seasons_list = sorted({int(s) for s in seasons})

    g_path = _download_parquet(f"{NFLVERSE_BASE}/schedules/games.parquet", cache_dir / "games.parquet", force=force)
    if g_path:
        out["games"] = g_path

    # Weekly player stats (2021..2026)
    ps_frames: list[pd.DataFrame] = []
    for yr in seasons_list:
        p = _download_parquet(
            f"{NFLVERSE_BASE}/stats_player/stats_player_week_{yr}.parquet",
            cache_dir / f"stats_player_week_{yr}.parquet",
            force=force,
        )
        if p is not None:
            ps_frames.append(pd.read_parquet(p))
    if ps_frames:
        ps_all = pd.concat(ps_frames, ignore_index=True)
        dest_ps = cache_dir / "nfl_player_week_all.parquet"
        ps_all.to_parquet(dest_ps, index=False)
        out["player_week"] = dest_ps

    # Snap counts (2022..2026)
    sc_frames: list[pd.DataFrame] = []
    for yr in seasons_list:
        p = _download_parquet(
            f"{NFLVERSE_BASE}/snap_counts/snap_counts_new_{yr}.parquet",
            cache_dir / f"snap_counts_{yr}.parquet",
            force=force,
        )
        if p is not None:
            sc_frames.append(pd.read_parquet(p))
    if sc_frames:
        sc_all = pd.concat(sc_frames, ignore_index=True)
        dest_sc = cache_dir / "nfl_snap_counts_all.parquet"
        sc_all.to_parquet(dest_sc, index=False)
        out["snap_counts"] = dest_sc

    # Injuries (2022..2026)
    inj_frames: list[pd.DataFrame] = []
    for yr in seasons_list:
        p = _download_parquet(
            f"{NFLVERSE_BASE}/injuries/injuries_{yr}.parquet",
            cache_dir / f"injuries_{yr}.parquet",
            force=force,
        )
        if p is not None:
            inj_frames.append(pd.read_parquet(p))
    if inj_frames:
        inj_all = pd.concat(inj_frames, ignore_index=True)
        dest_inj = cache_dir / "nfl_injuries_all.parquet"
        inj_all.to_parquet(dest_inj, index=False)
        out["injuries"] = dest_inj

    return out


if __name__ == "__main__":
    res = sync_nflverse_data()
    for k, p in res.items():
        df = pd.read_parquet(p)
        print(f"NFL {k:14s}: {df.shape} | cols={list(df.columns)[:12]}")
