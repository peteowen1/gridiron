"""Automated NFL Shadow CLV & Post-Game Settlement Grader for gridironverse.

Joins live pre-game NFL shadow quotes from:
  1) ``C:/dev/betting/store/shadow/nba_nfl_shadow_clv.jsonl`` (3x/day shadow snapshots)
  2) ``C:/dev/betting/store/shadow/nfl_props_clv.jsonl`` (full main + alt-ladder + SGP-combo snapshots)
  3) ``C:/dev/betting/store/jobs/daily/overnight_r2_shadow_board.json`` (daily Hub NFL shadow rows)
  4) ``C:/dev/local_odds_cache/sportsbet_archive/*/sb_full_*.parquet`` (3-hourly full-site Sportsbet closing lines)
  5) ``C:/dev/local_odds_cache/nfl/shadow_slate_log.jsonl`` (gridironverse model projections)
against settled ``nflverse`` player box scores (``nfl_player_week_all.parquet``) and ``games.parquet``.

Grades ALL 11 NFL shadow market families:
  - 6 core props + 4 alt-line ladders (``passing_yards``, ``receiving_yards``, ``rushing_yards``,
    ``receptions``, ``passing_tds``, ``anytime_td``)
  - 4 correlated SGP/combo families (``rush_rec_combo``, ``pass_rush_combo``,
    ``td_match_double``, ``either_anytime_td``)
  - ``match_odds``

Computes per-prop Opening->Closing CLV (pp), settled hit rate, Brier/LogLoss, flat & 1/4-Kelly
0%-commission ROI, and promotion readiness (``n >= 50`` + positive CLV & ROI) for Hub Tab 2.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

NFL_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\nfl")
BETTING_SHADOW_JSONL = pathlib.Path(r"C:\dev\betting\store\shadow\nba_nfl_shadow_clv.jsonl")
NFL_PROPS_CLV_JSONL = pathlib.Path(r"C:\dev\betting\store\shadow\nfl_props_clv.jsonl")
OVERNIGHT_BOARD_JSON = pathlib.Path(r"C:\dev\betting\store\jobs\daily\overnight_r2_shadow_board.json")
SB_ARCHIVE_ROOT = pathlib.Path(r"C:\dev\local_odds_cache\sportsbet_archive")
NFL_SHADOW_LOG = NFL_CACHE_DIR / "shadow_slate_log.jsonl"
REPORT_JSON = NFL_CACHE_DIR / "nfl_shadow_clv_report.json"

PROMOTION_MIN_N = 50
_RE_PLUS_ALT = re.compile(r"\b\d+(?:\.\d+)?\+\s*(?:yards?|yds?|receptions?|rec|tds?)?\b", re.I)

_TEAM_NAME_TO_CODE: dict[str, str] = {
    "arizona cardinals": "ARI", "atlanta falcons": "ATL", "baltimore ravens": "BAL",
    "buffalo bills": "BUF", "carolina panthers": "CAR", "chicago bears": "CHI",
    "cincinnati bengals": "CIN", "cleveland browns": "CLE", "dallas cowboys": "DAL",
    "denver broncos": "DEN", "detroit lions": "DET", "green bay packers": "GB",
    "houston texans": "HOU", "indianapolis colts": "IND", "jacksonville jaguars": "JAX",
    "kansas city chiefs": "KC", "las vegas raiders": "LV", "los angeles chargers": "LAC",
    "los angeles rams": "LA", "miami dolphins": "MIA", "minnesota vikings": "MIN",
    "new england patriots": "NE", "new orleans saints": "NO", "new york giants": "NYG",
    "new york jets": "NYJ", "philadelphia eagles": "PHI", "pittsburgh steelers": "PIT",
    "san francisco 49ers": "SF", "seattle seahawks": "SEA", "tampa bay buccaneers": "TB",
    "tennessee titans": "TEN", "washington commanders": "WAS",
}


def _norm_name(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
    # Collapse apostrophes & periods before spacing so "D'Andre"=="DAndre", "T.J."=="TJ", "A.J."=="AJ"
    s = re.sub(r"['’.]+", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _infer_odds_tier(raw_tier: Any, odds: Any, market: Any, selection: Any) -> str:
    t = str(raw_tier or "").strip().lower()
    if t in ("main_2way", "near_alt", "longshot_alt"):
        return t
    try:
        o = float(odds)
    except Exception:
        o = 2.0
    if o >= 4.50:
        return "longshot_alt"
    mk_l = str(market or "").lower()
    sel_l = str(selection or "").lower()
    if "alt " in mk_l or _RE_PLUS_ALT.search(sel_l) or o > 2.60:
        return "near_alt"
    return "main_2way"


def _infer_side(raw_side: Any, selection: Any, prop: str) -> str:
    s = str(raw_side or "").strip().lower()
    if s in ("over", "under", "yes", "home", "away"):
        return s
    sel_l = str(selection or "").lower()
    if "under" in sel_l:
        return "under"
    if "over" in sel_l or _RE_PLUS_ALT.search(sel_l):
        return "over"
    if prop in ("anytime_td", "td_match_double", "either_anytime_td"):
        return "yes"
    return "yes"


def _load_nfl_shadow_quotes() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for src_path, src_name in (
        (BETTING_SHADOW_JSONL, "nba_nfl_shadow_clv"),
        (NFL_PROPS_CLV_JSONL, "nfl_props_clv"),
    ):
        if not src_path.exists():
            continue
        for line in src_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if str(rec.get("sport", "")).upper() != "NFL":
                continue
            raw_prop = str(rec.get("prop") or rec.get("market_type") or "").lower()
            if raw_prop.startswith("player_"):
                raw_prop = raw_prop[len("player_"):]
            sel = str(rec.get("selection") or rec.get("side") or "")
            side = _infer_side(rec.get("side"), sel, raw_prop)
            mprob = rec.get("market_prob")
            if mprob is None and rec.get("market_fair_prob") is not None:
                mprob = rec.get("market_fair_prob")
            if mprob is None and rec.get("market_prob_pct") is not None:
                mprob = float(rec["market_prob_pct"]) / 100.0
            edge_v = rec.get("edge_pct")
            if edge_v is None and rec.get("edge_sb_0pct") is not None:
                edge_v = rec.get("edge_sb_0pct")
            rows.append({
                "source": src_name,
                "ts": str(rec.get("ts_utc") or rec.get("captured_utc") or rec.get("generated_utc") or ""),
                "event": str(rec.get("event") or ""),
                "market": str(rec.get("market") or ""),
                "gameday": str(rec.get("gameday") or rec.get("game_date") or rec.get("kickoff_utc") or rec.get("start_utc") or "")[:10],
                "kickoff_utc": str(rec.get("kickoff_utc") or rec.get("start_utc") or ""),
                "player_name": str(rec.get("player_name") or rec.get("entity_name") or ""),
                "player_team": str(rec.get("team") or rec.get("player_team") or "").upper(),
                "prop": raw_prop,
                "selection": sel,
                "side": side,
                "line": rec.get("line"),
                "model_prob": rec.get("model_prob"),
                "market_odds": rec.get("market_odds") or rec.get("odds"),
                "market_prob": mprob,
                "edge_pct": edge_v,
                "odds_tier": _infer_odds_tier(rec.get("odds_tier"), rec.get("market_odds") or rec.get("odds"), rec.get("market"), sel),
                "inactives_confirmed": bool(rec.get("inactives_confirmed") or rec.get("lineups_confirmed") or False),
                "resting_risk": str(rec.get("resting_risk") or "active"),
            })

    if OVERNIGHT_BOARD_JSON.exists():
        try:
            board = json.loads(OVERNIGHT_BOARD_JSON.read_text(encoding="utf-8"))
            ts = str(board.get("generated_utc") or "")
            for r in board.get("rows") or []:
                if str(r.get("sport", "")).upper() != "NFL":
                    continue
                prop = str(r.get("prop") or "").lower()
                sel = str(r.get("selection") or "")
                side = _infer_side(r.get("side"), sel, prop)
                rows.append({
                    "source": "overnight_r2_shadow_board",
                    "ts": ts,
                    "event": str(r.get("event") or ""),
                    "market": str(r.get("market") or ""),
                    "gameday": str(r.get("kickoff_utc") or r.get("start") or "")[:10],
                    "kickoff_utc": str(r.get("kickoff_utc") or r.get("start") or ""),
                    "player_name": str(r.get("player_name") or ""),
                    "player_team": str(r.get("player_team") or "").upper(),
                    "prop": prop,
                    "selection": sel,
                    "side": side,
                    "line": r.get("line"),
                    "model_prob": r.get("model_prob"),
                    "market_odds": r.get("market_odds"),
                    "market_prob": (float(r["market_prob_pct"]) / 100.0) if r.get("market_prob_pct") is not None else None,
                    "edge_pct": r.get("edge_pct"),
                    "odds_tier": _infer_odds_tier(r.get("odds_tier"), r.get("market_odds"), r.get("market"), sel),
                    "inactives_confirmed": bool(r.get("inactives_confirmed") or False),
                    "resting_risk": str(r.get("resting_risk") or "active"),
                })
        except Exception:
            pass

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["name_norm"] = df["player_name"].map(_norm_name)
    df["event_norm"] = df["event"].map(_norm_name)
    df["market_norm"] = df["market"].map(_norm_name)
    df["sel_norm"] = df["selection"].map(_norm_name)
    df["model_prob"] = pd.to_numeric(df["model_prob"], errors="coerce")
    df["market_odds"] = pd.to_numeric(df["market_odds"], errors="coerce")
    df["market_prob"] = pd.to_numeric(df["market_prob"], errors="coerce")
    # Fill raw implied prob when two-way devigged prob wasn't recorded
    imp = np.where(df["market_odds"] > 1.01, 1.0 / df["market_odds"], np.nan)
    df["market_prob"] = df["market_prob"].fillna(pd.Series(imp, index=df.index))
    df["line"] = pd.to_numeric(df["line"], errors="coerce")
    df["edge_pct"] = pd.to_numeric(df["edge_pct"], errors="coerce")
    df["ts_dt"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["kickoff_dt"] = pd.to_datetime(df["kickoff_utc"], utc=True, errors="coerce")
    df["gday_dt"] = pd.to_datetime(df["gameday"], errors="coerce").dt.normalize()
    return df


def _load_sb_archive_closing_prices() -> dict[tuple[str, str, str], tuple[pd.Timestamp, float, float]]:
    """Build latest pre-kickoff Sportsbet price index from full-site ZSTD parquet archives.

    Returns ``(event_norm, market_norm, sel_norm) -> (fetched_dt, close_odds, close_prob)``
    where two-way Over/Under pairs are devigged multiplicatively and one-way markets use 1/odds.
    """
    if not SB_ARCHIVE_ROOT.exists():
        return {}
    files = sorted(SB_ARCHIVE_ROOT.rglob("sb_full_*.parquet"))
    if not files:
        return {}

    latest_map: dict[tuple[str, str, str], tuple[pd.Timestamp, float, float]] = {}
    for fp in files:
        try:
            sb = pd.read_parquet(
                fp,
                columns=["fetched_utc", "competition", "event_name", "start_utc", "is_live",
                         "market_name", "selection_name", "win_price", "handicap"],
            )
        except Exception:
            continue
        nfl = sb[sb["competition"].astype(str).str.contains("NFL", case=False, na=False)].copy()
        if nfl.empty:
            continue
        nfl = nfl[~nfl["is_live"].fillna(False).astype(bool)]
        nfl["win_price"] = pd.to_numeric(nfl["win_price"], errors="coerce")
        nfl = nfl[nfl["win_price"] > 1.01]
        if nfl.empty:
            continue
        nfl["f_dt"] = pd.to_datetime(nfl["fetched_utc"], utc=True, errors="coerce")
        nfl["s_dt"] = pd.to_datetime(nfl["start_utc"], utc=True, errors="coerce")
        # Strictly pre-kickoff snapshots only
        nfl = nfl[nfl["s_dt"].isna() | (nfl["f_dt"] <= nfl["s_dt"])]
        if nfl.empty:
            continue

        nfl["ev_n"] = nfl["event_name"].map(_norm_name)
        nfl["mk_n"] = nfl["market_name"].map(_norm_name)
        nfl["sl_n"] = nfl["selection_name"].map(_norm_name)

        # Compute two-way devigged prob within (ev_n, mk_n) when exactly 2 selections (Over/Under)
        grp_counts = nfl.groupby(["ev_n", "mk_n"])["win_price"].transform("count")
        inv_sum = nfl.groupby(["ev_n", "mk_n"])["win_price"].transform(lambda s: float(np.sum(1.0 / s)))
        raw_p = 1.0 / nfl["win_price"]
        nfl["close_prob"] = np.where((grp_counts == 2) & (inv_sum > 0.5), raw_p / inv_sum, raw_p)

        for r in nfl[["ev_n", "mk_n", "sl_n", "f_dt", "win_price", "close_prob"]].itertuples(index=False):
            key = (r.ev_n, r.mk_n, r.sl_n)
            prev = latest_map.get(key)
            if prev is None or (pd.notna(r.f_dt) and (pd.isna(prev[0]) or r.f_dt >= prev[0])):
                latest_map[key] = (r.f_dt, float(r.win_price), float(r.close_prob))

    return latest_map


def _load_settled_boxscores() -> tuple[pd.DataFrame, pd.DataFrame]:
    pw_p = NFL_CACHE_DIR / "nfl_player_week_all.parquet"
    gm_p = NFL_CACHE_DIR / "games.parquet"
    if not pw_p.exists() or not gm_p.exists():
        return pd.DataFrame(), pd.DataFrame()
    pw = pd.read_parquet(pw_p)
    gm = pd.read_parquet(
        gm_p,
        columns=["game_id", "season", "week", "gameday", "home_team", "away_team", "home_score", "away_score"],
    )
    gm = gm[gm["home_score"].notna() & gm["away_score"].notna()].copy()
    gm["gameday_dt"] = pd.to_datetime(gm["gameday"], errors="coerce").dt.normalize()
    gm["home_score"] = pd.to_numeric(gm["home_score"], errors="coerce")
    gm["away_score"] = pd.to_numeric(gm["away_score"], errors="coerce")
    gm["winner"] = np.where(
        gm["home_score"] > gm["away_score"],
        gm["home_team"].astype(str).str.upper(),
        np.where(gm["away_score"] > gm["home_score"], gm["away_team"].astype(str).str.upper(), "TIE"),
    )

    sub = pw[pw["season"] >= 2025].copy()
    if "game_id" in sub.columns:
        sub = sub.merge(gm[["game_id", "gameday_dt", "home_team", "away_team", "winner"]], on="game_id", how="inner")
    else:
        sub = sub.merge(
            gm[["season", "week", "gameday_dt", "home_team", "away_team", "winner"]].drop_duplicates(["season", "week", "home_team"]),
            on=["season", "week"],
            how="inner",
        )
    name_col = "player_display_name" if "player_display_name" in sub.columns else "player_name"
    sub["name_norm"] = sub[name_col].map(_norm_name)
    for c in ("passing_yards", "passing_tds", "rushing_yards", "receiving_yards", "receptions", "rushing_tds", "receiving_tds"):
        sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0.0) if c in sub.columns else 0.0
    sub["anytime_td"] = ((sub["rushing_tds"] + sub["receiving_tds"]) >= 1.0).astype(float)
    sub["rush_rec_combo"] = sub["rushing_yards"] + sub["receiving_yards"]
    sub["pass_rush_combo"] = sub["passing_yards"] + sub["rushing_yards"]
    tm_col = "team" if "team" in sub.columns else ("recent_team" if "recent_team" in sub.columns else None)
    if tm_col is not None:
        sub["team_u"] = sub[tm_col].astype(str).str.upper()
    else:
        sub["team_u"] = ""
    return sub, gm[gm["season"] >= 2025].copy()


def _lookup_player_box(
    box_idx: Any,
    name_norm: str,
    gday_dt: pd.Timestamp,
    team_u: str = "",
) -> pd.Series | None:
    if not name_norm or name_norm not in box_idx.groups or pd.isna(gday_dt):
        return None
    cand = box_idx.get_group(name_norm)
    cand = cand[(cand["gameday_dt"] - gday_dt).abs().dt.days <= 3]
    if team_u:
        tm_m = cand[cand["team_u"] == team_u]
        if not tm_m.empty:
            cand = tm_m
    return cand.iloc[0] if not cand.empty else None


def grade_nfl_shadow_clv() -> dict[str, Any]:
    quotes = _load_nfl_shadow_quotes()
    shadow_snaps = 0
    if NFL_SHADOW_LOG.exists():
        shadow_snaps = sum(1 for ln in NFL_SHADOW_LOG.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())

    report: dict[str, Any] = {
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "shadow_slate_snapshots": shadow_snaps,
        "total_quote_snapshots": int(len(quotes)),
        "unique_markets": 0,
        "sb_archive_closing_keys": 0,
        "promotion_min_n": PROMOTION_MIN_N,
        "by_prop": {},
        "by_tier": {},
        "by_confirmation": {},
        "by_resting_risk": {},
    }
    if quotes.empty:
        REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    # Collapse multiple timestamped snapshots per unique bet key into Opening (first) & Closing (last)
    key_cols = ["event", "player_name", "prop", "selection", "line"]
    q_sorted = quotes.sort_values("ts_dt").reset_index(drop=True)
    first_q = q_sorted.groupby(key_cols, dropna=False, as_index=False).first()
    last_q = q_sorted.groupby(key_cols, dropna=False, as_index=False).last()
    cnt_q = q_sorted.groupby(key_cols, dropna=False, as_index=False).size().rename(columns={"size": "n_snaps"})
    merged = first_q.merge(
        last_q[key_cols + ["market_odds", "market_prob", "ts_dt"]].rename(
            columns={"market_odds": "close_odds", "market_prob": "close_prob", "ts_dt": "close_ts"}
        ),
        on=key_cols,
        how="left",
    ).merge(cnt_q, on=key_cols, how="left")

    # Enrich closing odds/probs with latest pre-kickoff Sportsbet full-site archive snapshots
    sb_close = _load_sb_archive_closing_prices()
    report["sb_archive_closing_keys"] = int(len(sb_close))
    if sb_close:
        for idx, r in merged.iterrows():
            mk_n = str(r.get("market_norm") or "")
            if not mk_n:
                continue
            hit = sb_close.get((str(r["event_norm"]), mk_n, str(r["sel_norm"])))
            if hit is None:
                continue
            f_dt, c_odds, c_prob = hit
            if pd.notna(f_dt) and (pd.isna(r["close_ts"]) or f_dt > r["close_ts"]):
                merged.at[idx, "close_ts"] = f_dt
                merged.at[idx, "close_odds"] = c_odds
                merged.at[idx, "close_prob"] = c_prob

    merged["clv_pp"] = np.where(
        (merged["close_ts"] > merged["ts_dt"]) & merged["close_prob"].notna() & merged["market_prob"].notna(),
        100.0 * (merged["close_prob"] - merged["market_prob"]),
        np.nan,
    )
    report["unique_markets"] = int(len(merged))

    # Join settled box scores + game results (strict +-3 day date window + exact name_norm & team match)
    box, gm_settled = _load_settled_boxscores()
    settled_map: dict[int, float] = {}
    if not box.empty:
        box_idx = box.groupby("name_norm")
        for idx, r in merged.iterrows():
            prop = str(r["prop"])
            gdt = r["gday_dt"]
            if pd.isna(gdt):
                continue

            if prop == "match_odds":
                sel_code = _TEAM_NAME_TO_CODE.get(str(r["sel_norm"]), str(r["player_team"]).upper())
                if not sel_code or gm_settled.empty:
                    continue
                cand_g = gm_settled[
                    ((gm_settled["gameday_dt"] - gdt).abs().dt.days <= 3)
                    & ((gm_settled["home_team"] == sel_code) | (gm_settled["away_team"] == sel_code))
                ]
                if cand_g.empty:
                    continue
                win_tm = str(cand_g.iloc[0]["winner"])
                if win_tm != "TIE":
                    settled_map[int(idx)] = 1.0 if win_tm == sel_code else 0.0
                continue

            if prop == "either_anytime_td":
                # Selection or player_name formatted as "Player A or Player B" / "Player A / Player B"
                raw_pair = str(r["player_name"] or r["selection"] or "")
                parts = re.split(r"\s+(?:or|/)\s+", raw_pair, maxsplit=1, flags=re.I)
                if len(parts) == 2:
                    ra = _lookup_player_box(box_idx, _norm_name(parts[0]), gdt)
                    rb = _lookup_player_box(box_idx, _norm_name(parts[1]), gdt)
                    if ra is not None or rb is not None:
                        td_a = float(ra["anytime_td"]) if ra is not None else 0.0
                        td_b = float(rb["anytime_td"]) if rb is not None else 0.0
                        settled_map[int(idx)] = 1.0 if (td_a >= 1.0 or td_b >= 1.0) else 0.0
                continue

            act_row = _lookup_player_box(box_idx, str(r["name_norm"]), gdt, str(r["player_team"]))
            if act_row is None:
                continue

            if prop == "anytime_td":
                settled_map[int(idx)] = 1.0 if float(act_row["anytime_td"]) >= 1.0 else 0.0
            elif prop == "td_match_double":
                tm_won = str(act_row["winner"]) == str(act_row["team_u"])
                settled_map[int(idx)] = 1.0 if (float(act_row["anytime_td"]) >= 1.0 and tm_won) else 0.0
            elif prop in act_row.index and pd.notna(r["line"]):
                val = float(act_row[prop])
                ln = float(r["line"])
                if val == ln:
                    continue  # push
                if r["side"] == "over":
                    settled_map[int(idx)] = 1.0 if val > ln else 0.0
                elif r["side"] == "under":
                    settled_map[int(idx)] = 1.0 if val < ln else 0.0

    merged["won"] = merged.index.map(settled_map)

    for prop, grp in merged.groupby("prop"):
        pos_ev = grp[grp["edge_pct"].fillna(-99) >= 3.0]
        clv_s = pos_ev["clv_pp"].dropna()
        clv_all = grp["clv_pp"].dropna()
        set_all = grp[grp["won"].notna()]
        set_ev = pos_ev[pos_ev["won"].notna()]
        n_set = int(len(set_ev))
        flat_roi = None
        qkelly_roi = None
        mod_ll = None
        mkt_ll = None
        if len(set_all) > 0:
            y = set_all["won"].to_numpy(dtype=float)
            pm = np.clip(set_all["model_prob"].fillna(0.5).to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
            pk = np.clip(set_all["market_prob"].fillna(0.5).to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
            mod_ll = round(float(-np.mean(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm))), 5)
            mkt_ll = round(float(-np.mean(y * np.log(pk) + (1.0 - y) * np.log(1.0 - pk))), 5)
        if n_set > 0:
            odds_a = set_ev["market_odds"].to_numpy(dtype=float)
            won_a = set_ev["won"].to_numpy(dtype=float)
            pnl = np.where(won_a > 0.5, odds_a - 1.0, -1.0)
            flat_roi = round(float(np.mean(pnl)) * 100.0, 2)
            # 1/4-Kelly with 50/50 market shrinkage (0% commission Sportsbet)
            p_sh = 0.5 * set_ev["model_prob"].to_numpy(dtype=float) + 0.5 * set_ev["market_prob"].to_numpy(dtype=float)
            b_net = np.maximum(1e-6, odds_a - 1.0)
            fk = np.clip((p_sh * b_net - (1.0 - p_sh)) / b_net, 0.0, 1.0)
            st = np.minimum(0.05, 0.25 * fk)
            if float(np.sum(st)) > 1e-6:
                qkelly_roi = round(float(np.sum(st * pnl) / np.sum(st)) * 100.0, 2)
        mean_clv = round(float(clv_s.mean()), 2) if len(clv_s) else None
        clv_ok = (mean_clv is None) or (mean_clv > 0.0)
        report["by_prop"][str(prop)] = {
            "unique_quotes": int(len(grp)),
            "plus_ev_quotes": int(len(pos_ev)),
            "n_clv_paired_all": int(len(clv_all)),
            "n_clv_paired": int(len(clv_s)),
            "mean_clv_pp": mean_clv,
            "n_settled_all": int(len(set_all)),
            "n_settled_ev": n_set,
            "model_ll": mod_ll,
            "market_ll": mkt_ll,
            "settled_flat_roi_pct": flat_roi,
            "settled_qkelly_roi_pct": qkelly_roi,
            "ready_for_promotion": bool(n_set >= PROMOTION_MIN_N and clv_ok and (flat_roi or 0.0) > 0.0),
        }

    # Stratified CLV & ROI cuts (prevent longshot alt noise & unconfirmed resting games from contaminating main CLV)
    def _summarize_bucket(grp: pd.DataFrame) -> dict[str, Any]:
        pos_ev = grp[grp["edge_pct"].fillna(-99) >= 3.0]
        clv_s = pos_ev["clv_pp"].dropna()
        set_ev = pos_ev[pos_ev["won"].notna()]
        flat_roi = None
        if len(set_ev) > 0:
            pnl = np.where(set_ev["won"].to_numpy(float) > 0.5, set_ev["market_odds"].to_numpy(float) - 1.0, -1.0)
            flat_roi = round(float(np.mean(pnl)) * 100.0, 2)
        return {
            "unique_quotes": int(len(grp)),
            "plus_ev_quotes": int(len(pos_ev)),
            "n_clv_paired": int(len(clv_s)),
            "mean_clv_pp": round(float(clv_s.mean()), 2) if len(clv_s) else None,
            "n_settled_ev": int(len(set_ev)),
            "settled_flat_roi_pct": flat_roi,
        }

    for tier_k, grp in merged.groupby("odds_tier"):
        report["by_tier"][str(tier_k)] = _summarize_bucket(grp)
    for conf_k, grp in merged.groupby("inactives_confirmed"):
        report["by_confirmation"]["confirmed" if bool(conf_k) else "pre_inactives"] = _summarize_bucket(grp)
    for rr_k, grp in merged.groupby("resting_risk"):
        report["by_resting_risk"][str(rr_k)] = _summarize_bucket(grp)

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    rep = grade_nfl_shadow_clv()
    print("=== NFL SHADOW CLV & SETTLEMENT SCORECARD ===")
    print(f"  Generated UTC     : {rep['generated_utc']}")
    print(f"  Slate snapshots   : {rep['shadow_slate_snapshots']} (shadow_slate_log.jsonl)")
    print(f"  Quote snapshots   : {rep['total_quote_snapshots']} ({rep['unique_markets']} unique markets)")
    print(f"  SB archive keys   : {rep['sb_archive_closing_keys']} (sb_full_*.parquet closing lines)")
    for prop, st in sorted(rep["by_prop"].items()):
        clv_s = f"{st['mean_clv_pp']:+.2f}pp (n={st['n_clv_paired']})" if st["mean_clv_pp"] is not None else "awaiting close"
        roi_s = f"{st['settled_flat_roi_pct']:+.2f}% (n={st['n_settled_ev']})" if st["settled_flat_roi_pct"] is not None else f"0/{PROMOTION_MIN_N} settled"
        print(f"  [{prop:18s}] quotes={st['unique_quotes']:4d} | +EV={st['plus_ev_quotes']:3d} | CLV={clv_s:18s} | Settled={roi_s}")
    if rep.get("by_tier"):
        print("  --- By Odds Tier ---")
        for tk, st in sorted(rep["by_tier"].items()):
            clv_s = f"{st['mean_clv_pp']:+.2f}pp (n={st['n_clv_paired']})" if st["mean_clv_pp"] is not None else "awaiting close"
            print(f"  [tier:{tk:13s}] quotes={st['unique_quotes']:4d} | +EV={st['plus_ev_quotes']:3d} | CLV={clv_s}")


if __name__ == "__main__":
    main()
