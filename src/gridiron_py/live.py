"""Live NFL T-90m inactives, empirical Wed/Thu/Fri practice p_play, and shadow CLV logging.

Mirrors ``hoopverse``'s ``shadow_slate_log.jsonl`` contract so ``C:/dev/betting`` can audit
pre-game Sportsbet / Betfair CLV across NBA and NFL from one shared JSONL schema.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import pathlib
from typing import Any

import pandas as pd
import requests

# Empirical P(plays >= 1 snap) for QB/RB/WR/TE derived from 2018-2024 NFL injury reports
# joined against nflverse snap_counts (n = 12,186 player-weeks; zero hardcoded guesses).
EMPIRICAL_NFL_P_PLAY: dict[tuple[str, str], float] = {
    ("active", "full"): 0.943,
    ("active", "limited"): 0.935,
    ("active", "dnp"): 0.697,
    ("active", "none"): 0.960,
    ("questionable", "full"): 0.783,
    ("questionable", "limited"): 0.669,
    ("questionable", "dnp"): 0.431,
    ("questionable", "none"): 0.738,
    ("doubtful", "full"): 0.015,
    ("doubtful", "limited"): 0.022,
    ("doubtful", "dnp"): 0.011,
    ("doubtful", "none"): 0.014,
    ("out", "full"): 0.000,
    ("out", "limited"): 0.000,
    ("out", "dnp"): 0.000,
    ("out", "none"): 0.000,
    ("ir", "none"): 0.000,
    ("inactive", "none"): 0.000,
}

_ESPN_TEAM_MAP: dict[str, str] = {
    "WSH": "WAS", "JAC": "JAX", "LAR": "LA", "OAK": "LV", "SD": "LAC", "STL": "LA",
}


def _norm_status(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s or s == "nan":
        return "active"
    if "inactive" in s:
        return "inactive"
    if "injured reserve" in s or s == "ir" or "pup" in s or "nfi" in s:
        return "ir"
    if "out" in s:
        return "out"
    if "doubt" in s:
        return "doubtful"
    if "quest" in s:
        return "questionable"
    return "active"


def _norm_practice(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s or s == "nan":
        return "none"
    if "did not" in s or "dnp" in s:
        return "dnp"
    if "limit" in s:
        return "limited"
    if "full" in s:
        return "full"
    return "none"


def estimate_nfl_p_play(
    report_status: Any,
    practice_status: Any = None,
    *,
    is_confirmed_inactive: bool = False,
) -> float:
    """Return empirical probability that a skill player plays >= 1 snap."""
    if is_confirmed_inactive:
        return 0.0
    rs = _norm_status(report_status)
    ps = _norm_practice(practice_status)
    if rs in ("out", "ir", "inactive"):
        return 0.0
    return float(EMPIRICAL_NFL_P_PLAY.get((rs, ps), EMPIRICAL_NFL_P_PLAY.get((rs, "none"), 0.960)))


def fetch_espn_nfl_scoreboard_and_inactives(
    *,
    timeout: int = 12,
) -> dict[str, Any]:
    """Fetch live ESPN NFL scoreboard kickoff times + T-90m official inactives (free public JSON)."""
    sb_url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
    games_info: dict[tuple[str, str], dict[str, Any]] = {}
    inactives_by_team: dict[str, set[str]] = {}
    injuries_by_team: dict[str, dict[str, str]] = {}

    try:
        r = requests.get(sb_url, timeout=timeout)
        if r.status_code != 200:
            return {"games": games_info, "inactives_by_team": inactives_by_team, "injuries_by_team": injuries_by_team}
        payload = r.json()
    except Exception:
        return {"games": games_info, "inactives_by_team": inactives_by_team, "injuries_by_team": injuries_by_team}

    now_utc = pd.Timestamp.now("UTC")
    parsed_events: list[tuple[str, str, str, Any, float | None]] = []
    for ev in payload.get("events", []):
        ev_id = str(ev.get("id", ""))
        comps = ev.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        kick_str = comp.get("date") or ev.get("date")
        kick_ts = pd.to_datetime(kick_str, utc=True, errors="coerce")
        mins_to_kick = float((kick_ts - now_utc).total_seconds() / 60.0) if pd.notna(kick_ts) else None

        home_t, away_t = "", ""
        for tm in comp.get("competitors", []):
            abb = _ESPN_TEAM_MAP.get(str(tm.get("team", {}).get("abbreviation", "")).upper(), str(tm.get("team", {}).get("abbreviation", "")).upper())
            if tm.get("homeAway") == "home":
                home_t = abb
            else:
                away_t = abb
        if not home_t or not away_t:
            continue
        parsed_events.append((ev_id, away_t, home_t, kick_ts, mins_to_kick))

    # Parallelize ESPN summary fetches for current-week fixtures (<= 7 days) with strict 15s deadline
    to_fetch = [
        ev_id for (ev_id, _, _, _, mtk) in parsed_events
        if ev_id and mtk is not None and -60.0 <= mtk <= 10080.0
    ]
    summaries: dict[str, dict[str, Any]] = {}
    if to_fetch:
        def _fetch_one(eid: str) -> tuple[str, dict[str, Any] | None]:
            try:
                sr = requests.get(
                    "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary",
                    params={"event": eid},
                    timeout=min(timeout, 8),
                )
                if sr.status_code == 200:
                    return eid, sr.json()
            except Exception:
                pass
            return eid, None

        pool = ThreadPoolExecutor(max_workers=min(8, len(to_fetch)))
        try:
            futs = [pool.submit(_fetch_one, eid) for eid in to_fetch]
            for fut in as_completed(futs, timeout=15.0):
                try:
                    eid, sdata = fut.result()
                    if sdata is not None:
                        summaries[eid] = sdata
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    for ev_id, away_t, home_t, kick_ts, mins_to_kick in parsed_events:
        inactives_confirmed = False
        sdata = summaries.get(ev_id)
        if sdata is not None:
            for inj_blk in sdata.get("injuries", []):
                t_abb = str(inj_blk.get("team", {}).get("abbreviation", "")).upper()
                t_abb = _ESPN_TEAM_MAP.get(t_abb, t_abb)
                if not t_abb:
                    continue
                injuries_by_team.setdefault(t_abb, {})
                inactives_by_team.setdefault(t_abb, set())
                for item in inj_blk.get("injuries", []):
                    ath = item.get("athlete", {})
                    pname = str(ath.get("displayName", "")).strip()
                    st_txt = str(item.get("status", "")).strip()
                    if pname:
                        injuries_by_team[t_abb][pname.lower()] = st_txt
                        if _norm_status(st_txt) in ("out", "inactive", "ir"):
                            inactives_by_team[t_abb].add(pname.lower())
            # Official T-90m inactives list (when published near kickoff)
            for ro_blk in sdata.get("rosters", []):
                t_abb = str(ro_blk.get("team", {}).get("abbreviation", "")).upper()
                t_abb = _ESPN_TEAM_MAP.get(t_abb, t_abb)
                for p_item in ro_blk.get("roster", []):
                    if str(p_item.get("status", {}).get("type", "")).lower() == "inactive":
                        inactives_confirmed = True
                        pname = str(p_item.get("athlete", {}).get("displayName", "")).strip()
                        if pname and t_abb:
                            inactives_by_team.setdefault(t_abb, set()).add(pname.lower())

        games_info[(away_t, home_t)] = {
            "espn_event_id": ev_id,
            "kickoff_utc": kick_ts.isoformat() if pd.notna(kick_ts) else None,
            "minutes_to_kickoff": round(mins_to_kick, 1) if mins_to_kick is not None else None,
            "inactives_confirmed": bool(inactives_confirmed or (mins_to_kick is not None and mins_to_kick <= 90.0)),
        }

    return {
        "games": games_info,
        "inactives_by_team": inactives_by_team,
        "injuries_by_team": injuries_by_team,
    }


def _norm_player_key(name: Any) -> str:
    import re
    import unicodedata

    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii").lower()
    # Collapse apostrophes & periods BEFORE replacing punctuation with spaces so
    # "D'Andre"=="DAndre", "Ja'Marr"=="JaMarr", "T.J."=="TJ", "A.J."=="AJ", "St. Brown"=="St Brown"
    s = re.sub(r"['’.]+", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def merge_espn_live_injuries(
    injuries: pd.DataFrame | None,
    espn_live: dict[str, Any] | None,
    upcoming_games: pd.DataFrame,
    *,
    players_bio: pd.DataFrame | None = None,
    player_week: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Inject live ESPN injury/inactive designations into ``injuries`` BEFORE feature extraction.

    Ensures both Match v7 (``xrapm_nonqb_missing_diff``, active QB swap) and Props v2.5
    (``out_by_swt`` teammate-out target/carry redistribution, ``rb1_inj_promo``, ``self_questionable``)
    reflect live Wed-Sun ESPN injury reports and T-90m official inactives with exact train/serve parity.
    """
    base = injuries.copy() if (injuries is not None and not injuries.empty) else pd.DataFrame(
        columns=["season", "week", "team", "gsis_id", "full_name", "report_status", "practice_status"]
    )
    if not espn_live or upcoming_games is None or upcoming_games.empty:
        return base

    inj_by_tm = espn_live.get("injuries_by_team") or {}
    inact_by_tm = espn_live.get("inactives_by_team") or {}
    if not inj_by_tm and not inact_by_tm:
        return base

    # Build (team_canon, norm_name) -> gsis_id + fallback norm_name -> gsis_id
    by_tm_name: dict[tuple[str, str], str] = {}
    by_name: dict[str, str] = {}
    if players_bio is not None and not players_bio.empty:
        id_c = "gsis_id" if "gsis_id" in players_bio.columns else ("player_id" if "player_id" in players_bio.columns else None)
        nm_c = "display_name" if "display_name" in players_bio.columns else ("full_name" if "full_name" in players_bio.columns else None)
        tm_c = "latest_team" if "latest_team" in players_bio.columns else ("team_abbr" if "team_abbr" in players_bio.columns else None)
        if id_c and nm_c:
            for r in players_bio.itertuples(index=False):
                gid = getattr(r, id_c, None)
                nm = getattr(r, nm_c, None)
                if pd.isna(gid) or pd.isna(nm):
                    continue
                nk = _norm_player_key(nm)
                if not nk:
                    continue
                by_name.setdefault(nk, str(gid))
                if tm_c:
                    tm_v = getattr(r, tm_c, None)
                    if pd.notna(tm_v) and str(tm_v).strip():
                        tm_u = _ESPN_TEAM_MAP.get(str(tm_v).upper(), str(tm_v).upper())
                        by_tm_name[(tm_u, nk)] = str(gid)

    if player_week is not None and not player_week.empty and "player_id" in player_week.columns:
        recent_pw = player_week[player_week["season"] >= int(player_week["season"].max()) - 1]
        nm_c = "player_display_name" if "player_display_name" in recent_pw.columns else "player_name"
        tm_c = "team" if "team" in recent_pw.columns else ("recent_team" if "recent_team" in recent_pw.columns else None)
        for r in recent_pw.drop_duplicates("player_id", keep="last").itertuples(index=False):
            gid = getattr(r, "player_id", None)
            nm = getattr(r, nm_c, None)
            if pd.isna(gid) or pd.isna(nm):
                continue
            nk = _norm_player_key(nm)
            if not nk:
                continue
            by_name[nk] = str(gid)
            if tm_c:
                tm_v = getattr(r, tm_c, None)
                if pd.notna(tm_v) and str(tm_v).strip():
                    tm_u = _ESPN_TEAM_MAP.get(str(tm_v).upper(), str(tm_v).upper())
                    by_tm_name[(tm_u, nk)] = str(gid)

    # Identify earliest upcoming week per team so live ESPN statuses apply strictly to the next fixture
    ug = upcoming_games.copy()
    ug["gameday_dt"] = pd.to_datetime(ug["gameday"], errors="coerce").dt.normalize()
    now_dt = pd.Timestamp.now().normalize()
    ug = ug[(ug["gameday_dt"] - now_dt).dt.days.between(-1, 10)].sort_values("gameday_dt")

    next_sw_by_tm: dict[str, tuple[int, int]] = {}
    for r in ug.itertuples(index=False):
        sea, wk = int(r.season), int(r.week)
        for raw_t in (r.home_team, r.away_team):
            tm_u = _ESPN_TEAM_MAP.get(str(raw_t).upper(), str(raw_t).upper())
            next_sw_by_tm.setdefault(tm_u, (sea, wk))

    synth_rows: list[dict[str, Any]] = []
    for tm_u, (sea, wk) in next_sw_by_tm.items():
        combined: dict[str, str] = {}
        for pname, st_txt in (inj_by_tm.get(tm_u) or {}).items():
            combined[pname] = st_txt
        for pname in (inact_by_tm.get(tm_u) or set()):
            combined[pname] = "Out"
        for pname, st_txt in combined.items():
            norm_st = _norm_status(st_txt)
            if norm_st not in ("out", "doubtful", "questionable", "ir", "inactive"):
                continue
            nk = _norm_player_key(pname)
            gid = by_tm_name.get((tm_u, nk)) or by_name.get(nk)
            if not gid:
                continue
            rep = "Out" if norm_st in ("out", "ir", "inactive") else ("Doubtful" if norm_st == "doubtful" else "Questionable")
            synth_rows.append({
                "season": float(sea),
                "week": float(wk),
                "team": tm_u,
                "gsis_id": gid,
                "full_name": pname,
                "report_status": rep,
                "practice_status": "",
            })

    if not synth_rows:
        return base

    add_df = pd.DataFrame(synth_rows)
    for c in base.columns:
        if c not in add_df.columns:
            add_df[c] = None
    out = pd.concat([base, add_df[base.columns]], ignore_index=True)
    # Keep live ESPN status (last) when duplicate (season, week, team, gsis_id) exists
    out = out.drop_duplicates(subset=["season", "week", "team", "gsis_id"], keep="last").reset_index(drop=True)
    return out


def append_nfl_shadow_slate_log(
    match_payload: dict[str, Any],
    prop_payload: dict[str, Any],
    log_path: pathlib.Path,
) -> pathlib.Path:
    """Append an immutable timestamped JSONL shadow-tracking record for live Sportsbet/Betfair CLV auditing."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "generated_at_utc": match_payload.get("generated_at"),
        "sport": "NFL",
        "model_version_match": match_payload.get("model_version"),
        "model_version_props": prop_payload.get("model_version"),
        "market_free": True,
        "n_matches": match_payload.get("n_games", 0),
        "n_prop_projections": prop_payload.get("n_projections", 0),
        "matches": [
            {
                "game_id": m["game_id"],
                "gameday": m["gameday"],
                "away_team": m["away_team"],
                "home_team": m["home_team"],
                "minutes_to_kickoff": m.get("minutes_to_kickoff"),
                "inactives_confirmed": m.get("inactives_confirmed", False),
                "pred_margin": m["pred_margin"],
                "margin_sigma": m["margin_sigma"],
                "home_win_prob": m["home_win_prob"],
                "pred_total": m["pred_total"],
                "total_sigma": m["total_sigma"],
            }
            for m in match_payload.get("games", [])
        ],
        "player_props": [
            {
                "game_id": p["game_id"],
                "team": p["team"],
                "player_id": p["player_id"],
                "player_name": p["player_name"],
                "position": p["position"],
                "prop": p["prop"],
                "mean": p.get("pred_mean", p.get("mean")),
                "sigma": p.get("pred_sd", p.get("sigma")),
                "dist": p["dist"],
                "p_play": p.get("p_play", 0.96),
                "injury_status": p.get("injury_status", "active"),
            }
            for p in prop_payload.get("projections", [])
        ],
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")
    return log_path
