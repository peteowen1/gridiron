"""gridiron_py: Strictly causal NFL player-level prop and weather match modeling."""
from .ingest import NFL_CACHE_DIR, sync_nflverse_data
from .match_model import (
    NFLMatchModel,
    build_nfl_match_features,
    evaluate_nfl_match_oos,
    fit_nfl_match_model,
)
from .player_props import (
    NFLPropConfig,
    NFLPropModels,
    build_causal_nfl_player_features,
    evaluate_nfl_player_props_oos,
    fit_nfl_player_prop_models,
    predict_over_prob,
)

__all__ = [
    "NFL_CACHE_DIR",
    "sync_nflverse_data",
    "NFLPropConfig",
    "NFLPropModels",
    "build_causal_nfl_player_features",
    "fit_nfl_player_prop_models",
    "evaluate_nfl_player_props_oos",
    "predict_over_prob",
    "NFLMatchModel",
    "build_nfl_match_features",
    "fit_nfl_match_model",
    "evaluate_nfl_match_oos",
]
