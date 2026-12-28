"""Run and print locked 2025-2026 NFL Player Props & Weather Match OOS scorecard."""
from __future__ import annotations

import pathlib
import sys
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from gridiron_py import (
    NFL_CACHE_DIR,
    build_causal_nfl_player_features,
    build_nfl_match_features,
    evaluate_nfl_match_oos,
    evaluate_nfl_player_props_oos,
    fit_nfl_match_model,
    fit_nfl_player_prop_models,
)


def main() -> None:
    pw = pd.read_parquet(NFL_CACHE_DIR / "nfl_player_week_all.parquet")
    games = pd.read_parquet(NFL_CACHE_DIR / "games.parquet")
    snaps = pd.read_parquet(NFL_CACHE_DIR / "nfl_snap_counts_all.parquet")
    injs = pd.read_parquet(NFL_CACHE_DIR / "nfl_injuries_all.parquet")

    feat = build_causal_nfl_player_features(pw, games, snap_counts=snaps, injuries=injs)
    models = fit_nfl_player_prop_models(feat, train_max_season=2024)
    ev = evaluate_nfl_player_props_oos(models, feat, test_min_season=2025)
    print("=== LOCKED 2025-2026 NFL PLAYER PROPS OOS (Train <= 2024) ===")
    print(ev.to_string(index=False))

    mdf = build_nfl_match_features(games, player_week=pw)
    mm = fit_nfl_match_model(mdf, train_max_season=2024)
    mev = evaluate_nfl_match_oos(mm, mdf, test_min_season=2025)
    print("\n=== LOCKED 2025-2026 NFL MATCH MODEL vs VEGAS CLOSE ===")
    for k, v in mev.items():
        print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    main()
