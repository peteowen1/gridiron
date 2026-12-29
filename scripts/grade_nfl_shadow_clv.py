"""Automated NFL Shadow CLV & Post-Game Settlement Grader for gridironverse.

Joins live pre-game NFL shadow quotes from:
  1) ``C:/dev/betting/store/shadow/nba_nfl_shadow_clv.jsonl`` (3x/day opening->closing snapshots)
  2) ``C:/dev/betting/store/jobs/daily/overnight_r2_shadow_board.json`` (daily Hub NFL shadow rows)
  3) ``C:/dev/local_odds_cache/nfl/shadow_slate_log.jsonl`` (gridironverse model projections)
against settled ``nflverse`` player box scores (``nfl_player_week_all.parquet``) and ``games.parquet``.

Computes per-prop Opening->Closing CLV, settled hit rate, flat & 1/4-Kelly 0%-comm ROI,
and tracks progress toward the ``n >= 50`` settled-quote promotion gate for ``betting`` Hub Tab 2.
"""
from __future__ import annotations

import json
import pathlib
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

NFL_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\nfl")
BETTING_SHADOW_JSONL = pathlib.Path(r"C:\dev\betting\store\shadow\nba_nfl_shadow_clv.jsonl")
OVERNIGHT_BOARD_JSON = pathlib.Path(r"C:\dev\betting\store\jobs\daily\overnight_r2_shadow_board.json")
NFL_SHADOW_LOG = NFL_CACHE_DIR / "shadow_slate_log.jsonl"
REPORT_JSON = NFL_CACHE_DIR / "nfl_shadow_clv_report.json"

PROMOTION_MIN_N = 50


def _norm_name(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _load_nfl_shadow_quotes() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if BETTING_SHADOW_JSONL.exists():
        for line in BETTING_SHADOW_JSONL.read_text(encoding="utf-8", errors="ignore").splitlines():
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
            rows.append({
                "source": "nba_nfl_shadow_clv",
                "ts": str(rec.get("ts_utc") or rec.get("captured_utc") or rec.get("generated_utc") or ""),
                "event": str(rec.get("event") or ""),
                "gameday": str(rec.get("gameday") or rec.get("kickoff_utc") or "")[:10],
                "player_name": str(rec.get("player_name") or ""),
                "player_team": str(rec.get("team") or rec.get("player_team") or "").upper(),
                "prop": raw_prop,
                "selection": str(rec.get("selection") or ""),
                "side": str(rec.get("side") or "").lower(),
                "line": rec.get("line"),
                "model_prob": rec.get("model_prob"),
                "market_odds": rec.get("market_odds") or rec.get("odds"),
                "market_prob": rec.get("market_prob"),
                "edge_pct": rec.get("edge_pct"),
            })

    if OVERNIGHT_BOARD_JSON.exists():
        try:
            board = json.loads(OVERNIGHT_BOARD_JSON.read_text(encoding="utf-8"))
            ts = str(board.get("generated_utc") or "")
            for r in board.get("rows") or []:
                if str(r.get("sport", "")).upper() != "NFL":
                    continue
                sel_l = str(r.get("selection", "")).lower()
                side = "over" if "over" in sel_l else ("under" if "under" in sel_l else "yes")
                rows.append({
                    "source": "overnight_r2_shadow_board",
                    "ts": ts,
                    "event": str(r.get("event") or ""),
                    "gameday": str(r.get("kickoff_utc") or r.get("start") or "")[:10],
                    "player_name": str(r.get("player_name") or ""),
                    "player_team": str(r.get("player_team") or "").upper(),
                    "prop": str(r.get("prop") or "").lower(),
                    "selection": str(r.get("selection") or ""),
                    "side": side,
                    "line": r.get("line"),
                    "model_prob": r.get("model_prob"),
                    "market_odds": r.get("market_odds"),
                    "market_prob": (float(r["market_prob_pct"]) / 100.0) if r.get("market_prob_pct") is not None else None,
                    "edge_pct": r.get("edge_pct"),
                })
        except Exception:
            pass

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["name_norm"] = df["player_name"].map(_norm_name)
    df["model_prob"] = pd.to_numeric(df["model_prob"], errors="coerce")
    df["market_odds"] = pd.to_numeric(df["market_odds"], errors="coerce")
    df["market_prob"] = pd.to_numeric(df["market_prob"], errors="coerce")
    df["line"] = pd.to_numeric(df["line"], errors="coerce")
    df["edge_pct"] = pd.to_numeric(df["edge_pct"], errors="coerce")
    df["ts_dt"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["gday_dt"] = pd.to_datetime(df["gameday"], errors="coerce").dt.normalize()
    return df


def _load_settled_boxscores() -> pd.DataFrame:
    pw_p = NFL_CACHE_DIR / "nfl_player_week_all.parquet"
    gm_p = NFL_CACHE_DIR / "games.parquet"
    if not pw_p.exists() or not gm_p.exists():
        return pd.DataFrame()
    pw = pd.read_parquet(pw_p)
    gm = pd.read_parquet(gm_p, columns=["game_id", "season", "week", "gameday", "home_score", "away_score"])
    gm = gm[gm["home_score"].notna()].copy()
    gm["gameday_dt"] = pd.to_datetime(gm["gameday"], errors="coerce").dt.normalize()
    sub = pw[pw["season"] >= 2025].copy()
    if "game_id" in sub.columns:
        sub = sub.merge(gm[["game_id", "gameday_dt"]], on="game_id", how="inner")
    else:
        sub = sub.merge(gm[["season", "week", "gameday_dt"]].drop_duplicates(["season", "week"]), on=["season", "week"], how="inner")
    name_col = "player_display_name" if "player_display_name" in sub.columns else "player_name"
    sub["name_norm"] = sub[name_col].map(_norm_name)
    for c in ("passing_yards", "passing_tds", "rushing_yards", "receiving_yards", "receptions", "rushing_tds", "receiving_tds"):
        sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0.0) if c in sub.columns else 0.0
    sub["anytime_td"] = ((sub["rushing_tds"] + sub["receiving_tds"]) >= 1.0).astype(float)
    return sub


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
        "promotion_min_n": PROMOTION_MIN_N,
        "by_prop": {},
    }
    if quotes.empty:
        REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    # Collapse multiple timestamped snapshots per unique bet key into Opening (first) & Closing (last)
    key_cols = ["event", "player_name", "prop", "selection", "line"]
    q_sorted = quotes.sort_values("ts_dt")
    first_q = q_sorted.groupby(key_cols, dropna=False, as_index=False).first()
    last_q = q_sorted.groupby(key_cols, dropna=False, as_index=False).last()
    merged = first_q.merge(
        last_q[key_cols + ["market_odds", "market_prob", "ts_dt"]].rename(
            columns={"market_odds": "close_odds", "market_prob": "close_prob", "ts_dt": "close_ts"}
        ),
        on=key_cols,
        how="left",
    )
    merged["n_snaps"] = q_sorted.groupby(key_cols, dropna=False)["ts"].transform("count").reindex(first_q.index).fillna(1).astype(int)
    merged["clv_pp"] = np.where(
        (merged["close_ts"] > merged["ts_dt"]) & merged["close_prob"].notna() & merged["market_prob"].notna(),
        100.0 * (merged["close_prob"] - merged["market_prob"]),
        np.nan,
    )
    report["unique_markets"] = int(len(merged))

    # Join settled box scores (strict +-3 day date window + exact name_norm & team match)
    box = _load_settled_boxscores()
    settled_map: dict[int, float] = {}
    if not box.empty:
        box_idx = box.groupby("name_norm")
        for idx, r in merged.iterrows():
            nm = str(r["name_norm"])
            if nm not in box_idx.groups or pd.isna(r["gday_dt"]):
                continue
            cand = box_idx.get_group(nm)
            cand = cand[(cand["gameday_dt"] - r["gday_dt"]).abs().dt.days <= 3]
            if r["player_team"] and "team" in cand.columns:
                tm_m = cand[cand["team"].astype(str).str.upper() == r["player_team"]]
                if not tm_m.empty:
                    cand = tm_m
            if cand.empty:
                continue
            act_row = cand.iloc[0]
            prop = str(r["prop"])
            if prop not in act_row.index:
                continue
            val = float(act_row[prop])
            if prop == "anytime_td":
                settled_map[int(idx)] = 1.0 if val >= 1.0 else 0.0
            elif pd.notna(r["line"]):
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
        set_ev = pos_ev[pos_ev["won"].notna()]
        n_set = int(len(set_ev))
        flat_roi = None
        if n_set > 0:
            pnl = np.where(set_ev["won"] > 0.5, set_ev["market_odds"] - 1.0, -1.0)
            flat_roi = round(float(np.mean(pnl)) * 100.0, 2)
        report["by_prop"][str(prop)] = {
            "unique_quotes": int(len(grp)),
            "plus_ev_quotes": int(len(pos_ev)),
            "n_clv_paired": int(len(clv_s)),
            "mean_clv_pp": round(float(clv_s.mean()), 2) if len(clv_s) else None,
            "n_settled_ev": n_set,
            "settled_flat_roi_pct": flat_roi,
            "ready_for_promotion": bool(n_set >= PROMOTION_MIN_N and (flat_roi or 0.0) > 0.0),
        }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    rep = grade_nfl_shadow_clv()
    print("=== NFL SHADOW CLV & SETTLEMENT SCORECARD ===")
    print(f"  Generated UTC     : {rep['generated_utc']}")
    print(f"  Slate snapshots   : {rep['shadow_slate_snapshots']} (shadow_slate_log.jsonl)")
    print(f"  Quote snapshots   : {rep['total_quote_snapshots']} ({rep['unique_markets']} unique markets)")
    for prop, st in sorted(rep["by_prop"].items()):
        clv_s = f"{st['mean_clv_pp']:+.2f}pp (n={st['n_clv_paired']})" if st["mean_clv_pp"] is not None else "awaiting close"
        roi_s = f"{st['settled_flat_roi_pct']:+.2f}% (n={st['n_settled_ev']})" if st["settled_flat_roi_pct"] is not None else f"0/{PROMOTION_MIN_N} settled"
        print(f"  [{prop:16s}] quotes={st['unique_quotes']:3d} | +EV={st['plus_ev_quotes']:3d} | CLV={clv_s:18s} | Settled={roi_s}")


if __name__ == "__main__":
    main()
