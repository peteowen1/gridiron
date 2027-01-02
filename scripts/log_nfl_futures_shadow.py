"""Live & Automated NFL Futures Shadow Ledger (Division, Conference, Super Bowl).

Logs timestamped Sportsbet NFL Futures snapshots alongside:
  1) Pure market-free ``10k-sim`` tiebreaker probabilities (``model_prob`` from
     ``nfl_season_futures.parquet`` — strictly market-free champion view)
  2) Market-anchored diagnostic probabilities (``mkt_anchor_prob`` — same 10k-sim
     tiebreaker engine & team ratings, substituting Sportsbet power-devigged
     ``Match Betting`` implied spreads for unplayed regular-season games)

This cleanly decomposes every futures divergence into:
  - ``game_line_view_pp``  = ``(model_prob - mkt_anchor_prob) * 100`` (disagreement on upcoming game lines)
  - ``pure_futures_edge_pp`` = ``(mkt_anchor_prob - sb_power_prob) * 100`` (pure futures / tiebreaker pricing gap)
  - ``edge_devig_pp``      = ``(model_prob - sb_power_prob) * 100`` (total model vs devigged book edge)

Idempotently appends to ``C:/dev/local_odds_cache/nfl/nfl_futures_shadow_ledger.parquet``,
auto-grades any mathematically clinched or completed Division / Conference / Super Bowl
outcomes from ``games.parquet``, tracks Opening -> Closing CLV across snapshots, and
writes ``C:/dev/local_odds_cache/nfl/nfl_futures_shadow_summary.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gridiron_py.simulator import NFL_DIVISIONS, TEAM_MAP, simulate_nfl_season_and_playoffs

NFL_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\nfl")
SB_ARCHIVE_ROOT = pathlib.Path(r"C:\dev\local_odds_cache\sportsbet_archive")
LEDGER_PARQUET = NFL_CACHE_DIR / "nfl_futures_shadow_ledger.parquet"
SUMMARY_JSON = NFL_CACHE_DIR / "nfl_futures_shadow_summary.json"

TEAM_NAME_TO_CODE: dict[str, str] = {
    "arizona cardinals": "ARI",
    "atlanta falcons": "ATL",
    "baltimore ravens": "BAL",
    "buffalo bills": "BUF",
    "carolina panthers": "CAR",
    "chicago bears": "CHI",
    "cincinnati bengals": "CIN",
    "cleveland browns": "CLE",
    "dallas cowboys": "DAL",
    "denver broncos": "DEN",
    "detroit lions": "DET",
    "green bay packers": "GB",
    "houston texans": "HOU",
    "indianapolis colts": "IND",
    "jacksonville jaguars": "JAX",
    "kansas city chiefs": "KC",
    "las vegas raiders": "LV",
    "los angeles chargers": "LAC",
    "los angeles rams": "LA",
    "miami dolphins": "MIA",
    "minnesota vikings": "MIN",
    "new england patriots": "NE",
    "new orleans saints": "NO",
    "new york giants": "NYG",
    "new york jets": "NYJ",
    "philadelphia eagles": "PHI",
    "pittsburgh steelers": "PIT",
    "san francisco 49ers": "SF",
    "seattle seahawks": "SEA",
    "tampa bay buccaneers": "TB",
    "tennessee titans": "TEN",
    "washington commanders": "WAS",
}

MARKET_TYPE_TO_MODEL_COL: dict[str, str] = {
    "SUPER_BOWL_WINNER": "win_sb_pct",
    "AFC_CONF_WINNER": "win_conf_pct",
    "NFC_CONF_WINNER": "win_conf_pct",
    "AFC_EAST_WINNER": "win_div_pct",
    "AFC_NORTH_WINNER": "win_div_pct",
    "AFC_SOUTH_WINNER": "win_div_pct",
    "AFC_WEST_WINNER": "win_div_pct",
    "NFC_EAST_WINNER": "win_div_pct",
    "NFC_NORTH_WINNER": "win_div_pct",
    "NFC_SOUTH_WINNER": "win_div_pct",
    "NFC_WEST_WINNER": "win_div_pct",
}

DIV_NAME_TO_MARKET_TYPE: dict[str, str] = {
    "AFC East": "AFC_EAST_WINNER",
    "AFC North": "AFC_NORTH_WINNER",
    "AFC South": "AFC_SOUTH_WINNER",
    "AFC West": "AFC_WEST_WINNER",
    "NFC East": "NFC_EAST_WINNER",
    "NFC North": "NFC_NORTH_WINNER",
    "NFC South": "NFC_SOUTH_WINNER",
    "NFC West": "NFC_WEST_WINNER",
}


def power_devig_probs(odds: np.ndarray) -> np.ndarray:
    """Power-method devigging for multi-runner futures or 2-way match markets."""
    o = np.asarray(odds, dtype=np.float64)
    raw = np.where((o > 1.0) & np.isfinite(o), 1.0 / o, 0.0)
    s = float(raw.sum())
    if s <= 0.0:
        return np.zeros_like(raw)
    if abs(s - 1.0) < 1e-6 or int((raw > 0).sum()) <= 1:
        return raw / s
    lo, hi = 0.2, 5.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if float(np.power(raw[raw > 0], mid).sum()) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p = np.where(raw > 0, np.power(raw, k), 0.0)
    return p / float(p.sum())


def canonicalize_sb_futures_market(market_name: str) -> str | None:
    """Map Sportsbet NFL Futures market_name to one of the 11 canonical NFL futures types."""
    mn = str(market_name or "").lower().strip()
    if any(
        bad in mn
        for bad in (
            "mvp", "halftime", "song", "guest", "special", "regular season wins",
            "win total", "exact", "matchup", "draft", "coach", "rookie", "offensive",
            "defensive", "make the playoffs", "miss the playoffs", "no. 1", "number 1",
            "stage of elimination", "state", "conference of", "division of",
        )
    ):
        return None
    if "super bowl" in mn and "winner" in mn:
        return "SUPER_BOWL_WINNER"
    if "afc" in mn and ("championship" in mn or "conference" in mn) and "winner" in mn:
        return "AFC_CONF_WINNER"
    if "nfc" in mn and ("championship" in mn or "conference" in mn) and "winner" in mn:
        return "NFC_CONF_WINNER"
    for conf in ("afc", "nfc"):
        for div in ("east", "north", "south", "west"):
            if f"{conf} {div}" in mn and ("winner" in mn or "division" in mn):
                return f"{conf.upper()}_{div.upper()}_WINNER"
    return None


def infer_season_stage(games_season: pd.DataFrame) -> tuple[str, int, int, int]:
    """Infer causal checkpoint stage (pre_wk17, pre_wk18, pre_wc, pre_div, pre_conf, pre_sb, settled)."""
    g = games_season.copy()
    g["gt"] = g["game_type"].astype(str).str.upper()
    reg = g[g["gt"] == "REG"]
    reg_comp = int(reg["home_score"].notna().sum())
    reg_rem_df = reg[reg["home_score"].isna()]
    reg_rem = int(len(reg_rem_df))

    po = g[g["gt"].isin(["WC", "DIV", "CON", "SB"])]
    po_comp = int(po["home_score"].notna().sum())

    if reg_rem > 0:
        min_wk = int(reg_rem_df["week"].min())
        return f"pre_wk{min_wk}", reg_comp, reg_rem, po_comp

    for gt, lbl in (("WC", "pre_wc"), ("DIV", "pre_div"), ("CON", "pre_conf"), ("SB", "pre_sb")):
        sub = po[po["gt"] == gt]
        if sub.empty or bool(sub["home_score"].isna().any()):
            return lbl, reg_comp, reg_rem, po_comp

    return "settled", reg_comp, reg_rem, po_comp


def extract_sb_match_home_probs(sb_df: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Extract power-devigged home win probabilities from Sportsbet NFL Match Betting rows.

    Returns dict keyed by ``(away_team_code, home_team_code) -> p_home_devig``.
    """
    if sb_df is None or sb_df.empty:
        return {}
    m = sb_df[
        (sb_df["competition"].astype(str) == "NFL")
        & (sb_df["market_name"].astype(str) == "Match Betting")
        & (sb_df["sel_status"].astype(str) == "A")
    ].copy()
    if m.empty:
        return {}

    out: dict[tuple[str, str], float] = {}
    for ev_name, g in m.groupby("event_name"):
        ev_s = str(ev_name or "").strip()
        # Sportsbet US-sports convention: "<Away Team> At <Home Team>"
        parts = ev_s.split(" At ")
        if len(parts) != 2:
            parts = ev_s.split(" @ ")
        if len(parts) != 2:
            continue
        away_c = TEAM_NAME_TO_CODE.get(parts[0].strip().lower())
        home_c = TEAM_NAME_TO_CODE.get(parts[1].strip().lower())
        if not away_c or not home_c:
            continue
        g = g.copy()
        g["team"] = g["selection_name"].astype(str).str.strip().str.lower().map(TEAM_NAME_TO_CODE)
        g = g.dropna(subset=["team", "win_price"]).drop_duplicates(subset=["team"])
        if set(g["team"].tolist()) != {away_c, home_c}:
            continue
        probs = power_devig_probs(g["win_price"].astype(float).values)
        pmap = dict(zip(g["team"].tolist(), probs.tolist()))
        p_home = float(pmap[home_c])
        if 0.005 < p_home < 0.995:
            out[(away_c, home_c)] = p_home
    return out


def compute_market_anchored_futures(
    games_season: pd.DataFrame,
    fut_df: pd.DataFrame,
    sb_match_home_probs: dict[tuple[str, str], float],
    *,
    upcoming_match_map: dict[str, tuple[float, float]] | None = None,
    n_sims: int = 10_000,
    seed: int = 2026,
    t_df: float = 18.0,
) -> tuple[pd.DataFrame, int]:
    """Run diagnostic 10k-sim overriding unplayed REG spreads with Sportsbet Match Betting lines.

    Keeps team ratings, epistemic SDs, playoff HFA, and exact NFL tiebreaker engine identical
    to ``build_season_futures`` so the difference ``model_prob - mkt_anchor_prob`` cleanly
    isolates upcoming game-line disagreement from futures-market pricing / tiebreaker edge.
    """
    reg = games_season[games_season["game_type"].astype(str).str.upper() == "REG"].copy()
    reg["h_c"] = reg["home_team"].astype(str).replace(TEAM_MAP)
    reg["a_c"] = reg["away_team"].astype(str).replace(TEAM_MAP)

    pm_map = upcoming_match_map or {}
    if "pred_margin" not in reg.columns:
        reg["pred_margin"] = np.nan
    if "margin_sigma" not in reg.columns:
        reg["margin_sigma"] = np.nan
    for idx, r in reg.iterrows():
        gid = str(r["game_id"])
        if gid in pm_map:
            reg.at[idx, "pred_margin"] = float(pm_map[gid][0])
            reg.at[idx, "margin_sigma"] = float(pm_map[gid][1])

    t_scale = math.sqrt((t_df - 2.0) / t_df)
    n_overridden = 0
    unplayed_mask = reg["home_score"].isna()
    for idx, r in reg[unplayed_mask].iterrows():
        key = (str(r["a_c"]), str(r["h_c"]))
        if key in sb_match_home_probs:
            p_home = float(np.clip(sb_match_home_probs[key], 0.01, 0.99))
            sigma = float(r["margin_sigma"]) if pd.notna(r["margin_sigma"]) else 13.4
            # Exact inverse of simulator Student-t margin draw -> P(m_draw > 0) == p_home
            implied_margin = float(stats.t.ppf(p_home, df=t_df) * sigma * t_scale)
            reg.at[idx, "pred_margin"] = implied_margin
            reg.at[idx, "margin_sigma"] = sigma
            n_overridden += 1

    team_ratings = {str(r.team): float(r.team_rating) for r in fut_df.itertuples(index=False)}
    mkt_fut = simulate_nfl_season_and_playoffs(
        reg,
        team_ratings,
        playoff_hfa_pts=2.4,
        div_bye_pts=1.0,
        t_df=t_df,
        n_sims=n_sims,
        seed=seed,
    )
    return mkt_fut, n_overridden


def compute_settled_winners(
    games_season: pd.DataFrame,
    fut_df: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Determine mathematically settled Division, Conference, and Super Bowl winners."""
    winners: dict[str, str] = {}
    g = games_season.copy()
    g["gt"] = g["game_type"].astype(str).str.upper()
    g["h_c"] = g["home_team"].astype(str).replace(TEAM_MAP)
    g["a_c"] = g["away_team"].astype(str).replace(TEAM_MAP)

    sb = g[(g["gt"] == "SB") & g["home_score"].notna()]
    if not sb.empty:
        r = sb.iloc[0]
        winners["SUPER_BOWL_WINNER"] = str(r["h_c"] if r["home_score"] > r["away_score"] else r["a_c"])

    con = g[(g["gt"] == "CON") & g["home_score"].notna()]
    for r in con.itertuples(index=False):
        w = str(r.h_c if r.home_score > r.away_score else r.a_c)
        if w in NFL_DIVISIONS:
            winners[f"{NFL_DIVISIONS[w][0]}_CONF_WINNER"] = w

    reg = g[g["gt"] == "REG"]
    if not reg.empty and bool(reg["home_score"].notna().all()) and len(reg) >= 240:
        # Regular season finished -> deterministic exact NFL tiebreaker winners for all 8 divisions
        det = simulate_nfl_season_and_playoffs(reg, {t: 0.0 for t in NFL_DIVISIONS}, n_sims=10, seed=1)
        for div_name, mt in DIV_NAME_TO_MARKET_TYPE.items():
            sub = det[det["division"] == div_name].sort_values("win_div_pct", ascending=False)
            if not sub.empty and float(sub.iloc[0]["win_div_pct"]) >= 99.9:
                winners[mt] = str(sub.iloc[0]["team"])
    elif fut_df is not None and not fut_df.empty:
        # Also detect mathematically clinched divisions mid-Week 17/18 (e.g. win_div_pct == 100.0)
        for div_name, mt in DIV_NAME_TO_MARKET_TYPE.items():
            sub = fut_df[fut_df["division"] == div_name].sort_values("win_div_pct", ascending=False)
            if not sub.empty and float(sub.iloc[0]["win_div_pct"]) >= 99.99:
                winners[mt] = str(sub.iloc[0]["team"])

    return winners


def build_snapshot_rows(
    sb_df: pd.DataFrame,
    fut_df: pd.DataFrame,
    mkt_fut_df: pd.DataFrame,
    *,
    season: int,
    stage: str,
    n_reg_completed: int,
    n_reg_remaining: int,
    n_po_completed: int,
    n_mkt_overridden: int,
    sb_file: str,
) -> pd.DataFrame:
    """Join active Sportsbet NFL Futures rows against pure-model and market-anchored 10k-sim probs."""
    nfl_fut = sb_df[
        (sb_df["competition"].astype(str) == "NFL Futures")
        & (sb_df["sel_status"].astype(str) == "A")
    ].copy()
    if nfl_fut.empty:
        return pd.DataFrame()

    nfl_fut["market_type"] = nfl_fut["market_name"].map(canonicalize_sb_futures_market)
    nfl_fut = nfl_fut.dropna(subset=["market_type"]).copy()
    if nfl_fut.empty:
        return pd.DataFrame()

    nfl_fut["team"] = nfl_fut["selection_name"].astype(str).str.strip().str.lower().map(TEAM_NAME_TO_CODE)
    nfl_fut = nfl_fut.dropna(subset=["team", "win_price"]).copy()
    nfl_fut["win_price"] = nfl_fut["win_price"].astype(float)
    nfl_fut = nfl_fut[nfl_fut["win_price"] > 1.0].copy()

    # Deterministic snapshot timestamp from Sportsbet parquet fetched_utc
    ts_raw = pd.to_datetime(nfl_fut["fetched_utc"].dropna().iloc[0], utc=True)
    snapshot_utc = ts_raw.strftime("%Y-%m-%dT%H:%M:%SZ")

    pure_idx = fut_df.set_index("team")
    mkt_idx = mkt_fut_df.set_index("team")

    rows: list[dict[str, Any]] = []
    for (mtype, mname), g in nfl_fut.groupby(["market_type", "market_name"]):
        g = g.sort_values("win_price").drop_duplicates(subset=["team"], keep="first").copy()
        if len(g) < 2:
            continue
        odds = g["win_price"].to_numpy(dtype=np.float64)
        raw_p = 1.0 / odds
        devig_p = power_devig_probs(odds)
        overround = float(raw_p.sum())
        mcol = MARKET_TYPE_TO_MODEL_COL[str(mtype)]

        for row_i, r in enumerate(g.itertuples(index=False)):
            tm = str(r.team)
            o = float(odds[row_i])
            rp = float(raw_p[row_i])
            dp = float(devig_p[row_i])
            mp = float(pure_idx.at[tm, mcol]) / 100.0 if tm in pure_idx.index else np.nan
            ap = float(mkt_idx.at[tm, mcol]) / 100.0 if tm in mkt_idx.index else np.nan

            edge_devig_pp = (mp - dp) * 100.0 if np.isfinite(mp) else np.nan
            ev_raw_pct = (mp * o - 1.0) * 100.0 if np.isfinite(mp) else np.nan
            pure_fut_edge_pp = (ap - dp) * 100.0 if np.isfinite(ap) else np.nan
            game_line_view_pp = (mp - ap) * 100.0 if (np.isfinite(mp) and np.isfinite(ap)) else np.nan

            # Conservative 1/4-Kelly shadow stake (capped at 2% bankroll; odds <= 25.0)
            if np.isfinite(mp) and mp > 0.0 and o <= 25.0 and (mp * o - 1.0) > 0.0:
                kelly_full = (mp * o - 1.0) / max(1e-9, o - 1.0)
                k_stake = float(min(0.02, 0.25 * kelly_full))
            else:
                k_stake = 0.0

            rows.append({
                "snapshot_utc": snapshot_utc,
                "season": int(season),
                "stage": stage,
                "n_reg_completed": int(n_reg_completed),
                "n_reg_remaining": int(n_reg_remaining),
                "n_po_completed": int(n_po_completed),
                "n_mkt_overridden": int(n_mkt_overridden),
                "sb_file": sb_file,
                "market_type": str(mtype),
                "market_name": str(mname),
                "team": tm,
                "selection_name": str(r.selection_name),
                "sb_odds": round(o, 3),
                "sb_raw_prob": round(rp, 6),
                "sb_power_prob": round(dp, 6),
                "sb_overround": round(overround, 4),
                "model_prob": round(mp, 6) if np.isfinite(mp) else np.nan,
                "model_fair_odds": round(1.0 / mp, 2) if (np.isfinite(mp) and mp > 0.001) else 999.0,
                "mkt_anchor_prob": round(ap, 6) if np.isfinite(ap) else np.nan,
                "edge_devig_pp": round(edge_devig_pp, 2) if np.isfinite(edge_devig_pp) else np.nan,
                "ev_raw_pct": round(ev_raw_pct, 2) if np.isfinite(ev_raw_pct) else np.nan,
                "pure_futures_edge_pp": round(pure_fut_edge_pp, 2) if np.isfinite(pure_fut_edge_pp) else np.nan,
                "game_line_view_pp": round(game_line_view_pp, 2) if np.isfinite(game_line_view_pp) else np.nan,
                "kelly_quarter_stake": round(k_stake, 5),
                "settled": 0,
                "won": np.nan,
                "flat_pnl": np.nan,
                "kelly_pnl": np.nan,
            })

    return pd.DataFrame(rows)


def grade_ledger(ledger: pd.DataFrame, settled_winners: dict[tuple[int, str], str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Grade settled outcomes and compute Opening -> Latest/Closing CLV across snapshots."""
    df = ledger.copy()
    if df.empty:
        return df, {"n_rows": 0, "n_snapshots": 0}

    df["snapshot_utc"] = df["snapshot_utc"].astype(str)
    df = df.sort_values(["season", "market_type", "team", "snapshot_utc"]).reset_index(drop=True)

    # Stamp settled outcomes for any (season, market_type) with a known winner
    for (sea, mt), win_tm in settled_winners.items():
        mask = (df["season"] == int(sea)) & (df["market_type"] == str(mt))
        if not bool(mask.any()):
            continue
        df.loc[mask, "settled"] = 1
        won_s = (df.loc[mask, "team"] == win_tm).astype(float)
        df.loc[mask, "won"] = won_s
        # Flat 1u PnL only on positive-EV selections (ev_raw_pct > 0 & sb_odds <= 25)
        is_bet = (df.loc[mask, "ev_raw_pct"] > 0.0) & (df.loc[mask, "sb_odds"] <= 25.0)
        odds_s = df.loc[mask, "sb_odds"].astype(float)
        stake_s = df.loc[mask, "kelly_quarter_stake"].astype(float)
        df.loc[mask, "flat_pnl"] = np.where(is_bet, np.where(won_s > 0.5, odds_s - 1.0, -1.0), np.nan)
        df.loc[mask, "kelly_pnl"] = np.where(stake_s > 0.0, stake_s * np.where(won_s > 0.5, odds_s - 1.0, -1.0), np.nan)

    # Compute Opening -> Latest CLV per (season, market_type, team)
    latest_prob = (
        df.groupby(["season", "market_type", "team"], as_index=False)["sb_power_prob"]
        .last()
        .rename(columns={"sb_power_prob": "latest_sb_power_prob"})
    )
    df = df.drop(columns=["latest_sb_power_prob", "clv_to_latest_pp"], errors="ignore").merge(
        latest_prob, on=["season", "market_type", "team"], how="left"
    )
    df["clv_to_latest_pp"] = ((df["latest_sb_power_prob"] - df["sb_power_prob"]) * 100.0).round(2)

    # Build concise summary dict
    latest_ts = str(df["snapshot_utc"].max())
    latest_df = df[df["snapshot_utc"] == latest_ts].copy()

    def _brier(p: pd.Series, y: pd.Series) -> float:
        return float(np.mean((p.to_numpy(dtype=float) - y.to_numpy(dtype=float)) ** 2))

    def _ll(p: pd.Series, y: pd.Series) -> float:
        pc = np.clip(p.to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
        yv = y.to_numpy(dtype=float)
        return float(-np.mean(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc)))

    # First-seen (opening) settled grading to avoid over-counting repeated snapshots
    first_seen = df.groupby(["season", "market_type", "team"], as_index=False).first()
    settled_first = first_seen[first_seen["settled"] == 1].dropna(subset=["model_prob", "sb_power_prob", "won"])

    settled_summary: dict[str, Any] = {
        "n_markets_settled": int(settled_first[["season", "market_type"]].drop_duplicates().shape[0]),
        "n_runners_settled": int(len(settled_first)),
    }
    if not settled_first.empty:
        bets_s = settled_first[settled_first["flat_pnl"].notna()]
        settled_summary.update({
            "model_brier": round(_brier(settled_first["model_prob"], settled_first["won"]), 5),
            "sb_devig_brier": round(_brier(settled_first["sb_power_prob"], settled_first["won"]), 5),
            "model_logloss": round(_ll(settled_first["model_prob"], settled_first["won"]), 5),
            "sb_devig_logloss": round(_ll(settled_first["sb_power_prob"], settled_first["won"]), 5),
            "n_ev_bets": int(len(bets_s)),
            "flat_pnl_u": round(float(bets_s["flat_pnl"].sum()), 3) if not bets_s.empty else 0.0,
            "flat_roi_pct": round(100.0 * float(bets_s["flat_pnl"].mean()), 2) if not bets_s.empty else None,
        })

    # Positive-EV CLV across opening snapshots when >= 2 snapshots exist
    n_snaps = int(df["snapshot_utc"].nunique())
    ev_open = first_seen[(first_seen["ev_raw_pct"] > 0.0) & (first_seen["sb_odds"] <= 25.0)]
    clv_summary = {
        "n_snapshots": n_snaps,
        "n_ev_open_positions": int(len(ev_open)),
        "mean_ev_clv_pp": round(float(ev_open["clv_to_latest_pp"].mean()), 2) if (n_snaps >= 2 and not ev_open.empty) else None,
    }

    top_edges = (
        latest_df[latest_df["ev_raw_pct"] > 0.0]
        .sort_values("ev_raw_pct", ascending=False)[
            [
                "market_type", "team", "sb_odds", "sb_power_prob", "model_prob",
                "mkt_anchor_prob", "edge_devig_pp", "pure_futures_edge_pp",
                "game_line_view_pp", "ev_raw_pct", "kelly_quarter_stake",
            ]
        ]
        .to_dict(orient="records")
    )

    summary = {
        "latest_snapshot_utc": latest_ts,
        "latest_stage": str(latest_df["stage"].iloc[0]) if not latest_df.empty else None,
        "latest_sb_file": str(latest_df["sb_file"].iloc[0]) if not latest_df.empty else None,
        "n_rows": int(len(df)),
        "n_snapshots": n_snaps,
        "latest_markets": sorted(latest_df["market_type"].unique().tolist()),
        "clv": clv_summary,
        "settled_first_seen": settled_summary,
        "latest_positive_ev_edges": top_edges,
    }
    return df, summary


def find_latest_sb_parquet(sb_root: pathlib.Path = SB_ARCHIVE_ROOT) -> pathlib.Path | None:
    files = sorted(sb_root.glob("*/sb_full_*.parquet"))
    return files[-1] if files else None


def run_shadow_snapshot(
    *,
    cache_dir: pathlib.Path = NFL_CACHE_DIR,
    sb_parquet: pathlib.Path | None = None,
    ledger_path: pathlib.Path | None = None,
    summary_path: pathlib.Path | None = None,
    n_sims: int = 10_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Log one live Sportsbet NFL Futures snapshot, grade settled markets, and save outputs."""
    ledger_path = ledger_path or (cache_dir / "nfl_futures_shadow_ledger.parquet")
    summary_path = summary_path or (cache_dir / "nfl_futures_shadow_summary.json")

    sb_path = sb_parquet or find_latest_sb_parquet()
    if sb_path is None or not sb_path.exists():
        raise FileNotFoundError(f"No Sportsbet archive parquet found under {SB_ARCHIVE_ROOT}")

    games_path = cache_dir / "games.parquet"
    fut_path = cache_dir / "nfl_season_futures.parquet"
    if not games_path.exists() or not fut_path.exists():
        raise FileNotFoundError(f"Missing required NFL cache files in {cache_dir}")

    games = pd.read_parquet(games_path)
    fut_df = pd.read_parquet(fut_path)
    sb_df = pd.read_parquet(sb_path)

    target_season = int(fut_df["season"].iloc[0]) if "season" in fut_df.columns else int(games["season"].max())
    games_s = games[games["season"] == target_season].copy()
    stage, n_reg_comp, n_reg_rem, n_po_comp = infer_season_stage(games_s)

    up_map: dict[str, tuple[float, float]] = {}
    up_json = cache_dir / "upcoming_nfl_match_predictions.json"
    if up_json.exists():
        up_raw = json.loads(up_json.read_text(encoding="utf-8"))
        up_list = up_raw.get("games", up_raw.get("matches", [])) if isinstance(up_raw, dict) else up_raw
        for x in up_list:
            if "game_id" in x and "pred_margin" in x:
                up_map[str(x["game_id"])] = (float(x["pred_margin"]), float(x.get("margin_sigma", 13.4)))

    sb_match_probs = extract_sb_match_home_probs(sb_df)
    mkt_fut_df, n_overridden = compute_market_anchored_futures(
        games_s,
        fut_df,
        sb_match_probs,
        upcoming_match_map=up_map,
        n_sims=n_sims,
        seed=target_season,
    )

    new_rows = build_snapshot_rows(
        sb_df,
        fut_df,
        mkt_fut_df,
        season=target_season,
        stage=stage,
        n_reg_completed=n_reg_comp,
        n_reg_remaining=n_reg_rem,
        n_po_completed=n_po_comp,
        n_mkt_overridden=n_overridden,
        sb_file=sb_path.name,
    )

    if ledger_path.exists():
        prev = pd.read_parquet(ledger_path)
        combined = pd.concat([prev, new_rows], ignore_index=True) if not new_rows.empty else prev
    else:
        combined = new_rows

    if not combined.empty:
        combined = combined.drop_duplicates(
            subset=["snapshot_utc", "season", "market_type", "team"], keep="last"
        ).reset_index(drop=True)

    # Compute settled winners across all seasons present in the ledger
    settled_winners: dict[tuple[int, str], str] = {}
    if not combined.empty:
        for sea in sorted(combined["season"].dropna().astype(int).unique().tolist()):
            gs_i = games[games["season"] == sea]
            fut_i = fut_df if sea == target_season else None
            for mt, tm in compute_settled_winners(gs_i, fut_i).items():
                settled_winners[(sea, mt)] = tm

    graded, summary = grade_ledger(combined, settled_winners)
    graded.to_parquet(ledger_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return graded, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Log & grade Sportsbet NFL Futures shadow ledger")
    ap.add_argument("--sb-parquet", type=pathlib.Path, default=None, help="Explicit Sportsbet full archive parquet")
    ap.add_argument("--n-sims", type=int, default=10_000, help="Simulations for market-anchored diagnostic sim")
    args = ap.parse_args()

    graded, summary = run_shadow_snapshot(sb_parquet=args.sb_parquet, n_sims=args.n_sims)
    print(
        f"NFL Futures Shadow Ledger: {summary['n_rows']} rows across {summary['n_snapshots']} snapshot(s) "
        f"| stage={summary['latest_stage']} | sb={summary['latest_sb_file']}"
    )
    print(f"Markets logged: {', '.join(summary['latest_markets'])}")
    edges = summary.get("latest_positive_ev_edges") or []
    if edges:
        print("\nPositive-EV Shadow Positions (Pure Model vs Market-Anchored vs Sportsbet):")
        df_e = pd.DataFrame(edges)
        for c in ("sb_power_prob", "model_prob", "mkt_anchor_prob"):
            df_e[c] = (df_e[c] * 100.0).round(1)
        print(df_e.to_string(index=False))
    print(f"\nSaved -> {LEDGER_PARQUET}")
    print(f"Summary -> {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
