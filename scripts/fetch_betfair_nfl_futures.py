"""Download & parse Betfair Exchange Historic NFL Futures (2021-2024) into local_odds_cache.

Uses Betfair Historic Data (`Other Sports`, `Basic Plan`, `eventId=29678534` & `33201018` +
dedicated NFL market types) across all 11 canonical NFL futures markets:
  - SUPER_BOWL_WINNER
  - AFC_CONF_WINNER, NFC_CONF_WINNER
  - AFC_EAST_WINNER, AFC_NORTH_WINNER, AFC_SOUTH_WINNER, AFC_WEST_WINNER
  - NFC_EAST_WINNER, NFC_NORTH_WINNER, NFC_SOUTH_WINNER, NFC_WEST_WINNER

Ground-truth winners are computed deterministically from nflverse `games.parquet` (using exact
NFL tiebreaker rules for divisions and playoff game outcomes for Conference/Super Bowl) and
cross-checked with 0-mismatch assertion against Betfair's runner `status == WINNER/LOSER`
wherever Betfair recorded settlement (which also cleanly unlocks 2021 where Betfair omitted
`settledTime` in its Basic Plan re-archive).

Extracts strictly causal point-in-time LTP snapshots BEFORE each standardized NFL checkpoint:
  - `pre_wk13`, `pre_wk15`, `pre_wk17`, `pre_wk18` (regular-season stretch run)
  - `pre_wc`, `pre_div`, `pre_conf`, `pre_sb` (playoff rounds)

All raw .bz2 streams and parsed parquets live strictly outside git in:
  C:/dev/local_odds_cache/betfair/
"""
from __future__ import annotations

import bz2
import calendar
import json
import pathlib
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, r"C:\dev\betting\scripts")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import betfair_sso
from gridiron_py.simulator import NFL_DIVISIONS, TEAM_MAP, simulate_nfl_season_and_playoffs

BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")
BZ2_DIR = BF_DIR / "nfl_futures_bz2"
FILELIST_PATH = BF_DIR / "betfair_nfl_futures_2019_2025_filelist_v3.json"
OUT_PARQUET = BF_DIR / "betfair_nfl_futures_2021_2024.parquet"
GAMES_PARQUET = pathlib.Path(r"C:\dev\local_odds_cache\nfl\games.parquet")

NFL_FUTURES_MARKET_TYPES = [
    "SUPER_BOWL_WINNER",
    "AFC_CONF_WINNER",
    "NFC_CONF_WINNER",
    "AFC_EAST_WINNER",
    "AFC_NORTH_WINNER",
    "AFC_SOUTH_WINNER",
    "AFC_WEST_WINNER",
    "NFC_EAST_WINNER",
    "NFC_NORTH_WINNER",
    "NFC_SOUTH_WINNER",
    "NFC_WEST_WINNER",
]

DIV_NAME_TO_MT = {
    "AFC East": "AFC_EAST_WINNER",
    "AFC North": "AFC_NORTH_WINNER",
    "AFC South": "AFC_SOUTH_WINNER",
    "AFC West": "AFC_WEST_WINNER",
    "NFC East": "NFC_EAST_WINNER",
    "NFC North": "NFC_NORTH_WINNER",
    "NFC South": "NFC_SOUTH_WINNER",
    "NFC West": "NFC_WEST_WINNER",
}

BF_NAME_TO_TEAM: dict[str, str] = {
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
    "oakland raiders": "LV",
    "los angeles chargers": "LAC",
    "san diego chargers": "LAC",
    "los angeles rams": "LA",
    "st louis rams": "LA",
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
    "washington football team": "WAS",
    "washington redskins": "WAS",
}


def compute_ground_truth_winners(games: pd.DataFrame) -> dict[tuple[int, str], str]:
    """Compute exact NFL ground-truth winners for SB, AFC/NFC Conf, and all 8 Divisions from games.parquet."""
    truth: dict[tuple[int, str], str] = {}
    for s in range(2019, 2026):
        gs = games[games["season"] == s].copy()
        if gs.empty:
            continue
        gs["h"] = gs["home_team"].astype(str).replace(TEAM_MAP)
        gs["a"] = gs["away_team"].astype(str).replace(TEAM_MAP)
        # Super Bowl winner
        sb = gs[gs["game_type"] == "SB"]
        if not sb.empty and pd.notna(sb.iloc[0]["home_score"]):
            r = sb.iloc[0]
            truth[(s, "SUPER_BOWL_WINNER")] = str(r["h"] if r["home_score"] > r["away_score"] else r["a"])
        # AFC & NFC Conference Championship winners
        con = gs[gs["game_type"] == "CON"]
        for r in con.itertuples(index=False):
            if pd.isna(r.home_score):
                continue
            w = str(r.h if r.home_score > r.away_score else r.a)
            conf = NFL_DIVISIONS[w][0]
            truth[(s, f"{conf}_CONF_WINNER")] = w
        # 8 Division winners (deterministic: all regular-season games completed -> exact NFL tiebreaker!)
        reg = gs[(gs["game_type"] == "REG") & gs["home_score"].notna()]
        if len(reg) >= 240:
            fut = simulate_nfl_season_and_playoffs(reg, {t: 0.0 for t in NFL_DIVISIONS}, n_sims=10, seed=s)
            for div_name, mt in DIV_NAME_TO_MT.items():
                sub = fut[fut["division"] == div_name].sort_values("win_div_pct", ascending=False)
                if not sub.empty and float(sub.iloc[0]["win_div_pct"]) >= 99.0:
                    truth[(s, mt)] = str(sub.iloc[0]["team"])
    return truth


def canonicalize_market_type(mtype: str, mname: str, evname: str, n_nfl_teams: int) -> str | None:
    mt = str(mtype or "").upper().strip()
    mn = str(mname or "").lower().strip()
    ev = str(evname or "").lower().strip()

    if mt in NFL_FUTURES_MARKET_TYPES and "novelties" not in ev and n_nfl_teams >= 4:
        return mt

    if any(k in mn for k in ("mvp", "rookie", "coach", "offensive player", "defensive player", "draft", "exact", "straight forecast", "dual forecast", "winning conference", "winning division", "regular season wins", "win total", "stage of elimination", "undefeated", "0-16", "0-17", "lowest", "highest", "fewest", "most ", "top ", "to reach", "number 1", "no. 1", "first ", "last ", "novelt")):
        return None
    if any(k in mt for k in ("MVP", "MATCH_ODDS", "HANDICAP", "TOTAL", "TOUCHDOWN", "PROP", "PLAYER", "MARGIN", "QUARTER", "HALF")):
        return None
    if n_nfl_teams < 4:
        return None

    if ("super bowl" in mn or "superbowl" in mn) and ("winner" in mn or mn.strip().startswith("super bowl")):
        if n_nfl_teams >= 12:
            return "SUPER_BOWL_WINNER"
    if mn in ("winner", "outright winner", "nfl winner") and ("nfl" in ev or "super bowl" in ev) and n_nfl_teams >= 28:
        return "SUPER_BOWL_WINNER"

    if ("afc" in mn and ("conference" in mn or "championship" in mn or "winner" in mn)) and not any(d in mn for d in ("east", "north", "south", "west")):
        if n_nfl_teams >= 10:
            return "AFC_CONF_WINNER"
    if ("nfc" in mn and ("conference" in mn or "championship" in mn or "winner" in mn)) and not any(d in mn for d in ("east", "north", "south", "west")):
        if n_nfl_teams >= 10:
            return "NFC_CONF_WINNER"

    for conf in ("afc", "nfc"):
        for div in ("east", "north", "south", "west"):
            if conf in mn and div in mn and ("winner" in mn or "division" in mn or mn == f"{conf} {div}"):
                if n_nfl_teams == 4:
                    return f"{conf.upper()}_{div.upper()}_WINNER"
    return None


def power_devig_probs(odds: np.ndarray) -> np.ndarray:
    o = np.asarray(odds, dtype=np.float64)
    raw = np.where((o > 1.0) & np.isfinite(o), 1.0 / o, 0.0)
    s = float(raw.sum())
    if s <= 0.0:
        return np.zeros_like(raw)
    if abs(s - 1.0) < 1e-6 or (raw > 0).sum() <= 1:
        return raw / s
    lo, hi = 0.2, 5.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        val = float(np.power(raw[raw > 0], mid).sum())
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p = np.where(raw > 0, np.power(raw, k), 0.0)
    return p / float(p.sum())


def _build_season_checkpoints(games: pd.DataFrame) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = {}
    for s in range(2020, 2026):
        gs = games[games["season"] == s].copy()
        if gs.empty:
            continue
        gs["dt"] = pd.to_datetime(gs["gameday"], utc=True)
        reg = gs[gs["game_type"] == "REG"]
        cp: dict[str, int] = {}
        for wk, name in [(13, "pre_wk13"), (15, "pre_wk15"), (17, "pre_wk17"), (18, "pre_wk18")]:
            sub_w = reg[reg["week"] == wk]
            if not sub_w.empty:
                t0 = sub_w["dt"].min()
                cp[name] = int((t0 + pd.Timedelta(hours=12)).value // 10**6)
        for gt, key in [("WC", "pre_wc"), ("DIV", "pre_div"), ("CON", "pre_conf"), ("SB", "pre_sb")]:
            sub = gs[gs["game_type"] == gt]
            if not sub.empty:
                t0 = sub["dt"].min()
                cp[key] = int((t0 + pd.Timedelta(hours=12)).value // 10**6)
        out[s] = cp
    return out


def _list_req(ssoid: str, payload: dict[str, Any]) -> list[str]:
    req = urllib.request.Request(
        f"{betfair_sso.HIST_API_BASE}/DownloadListOfFiles",
        data=json.dumps(payload).encode("utf-8"),
        headers={"ssoid": ssoid, "Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []


def fetch_filelist(ssoid: str, force: bool = False) -> list[str]:
    if FILELIST_PATH.exists() and not force:
        return json.loads(FILELIST_PATH.read_text(encoding="utf-8"))
    files: list[str] = []
    seen: set[str] = set()

    def _add(fs: list[str]) -> None:
        for fp in fs:
            if fp not in seen:
                seen.add(fp)
                files.append(fp)

    # All files under persistent NFL futures events 29678534 and 33201018 (all market types including SEASON_SPECIALS)
    for ev_id in (29678534, 33201018):
        for yr in range(2020, 2027):
            to_mo = 11 if yr == 2026 else 12
            _add(_list_req(ssoid, {
                "sport": "Other Sports", "plan": "Basic Plan",
                "fromDay": 1, "fromMonth": 1, "fromYear": yr,
                "toDay": calendar.monthrange(yr, to_mo)[1], "toMonth": to_mo, "toYear": yr,
                "eventId": ev_id, "eventName": None,
                "marketTypesCollection": [], "countriesCollection": [], "fileTypeCollection": ["M"],
            }))
            time.sleep(0.05)

    FILELIST_PATH.write_text(json.dumps(files, indent=2), encoding="utf-8")
    return files


def download_files(ssoid: str, files: list[str]) -> list[pathlib.Path]:
    BZ2_DIR.mkdir(parents=True, exist_ok=True)

    def _lp(fp: str) -> pathlib.Path:
        parts = fp.strip("/").split("/")
        return BZ2_DIR / f"{parts[-2]}_{parts[-1]}"

    todo = [fp for fp in files if not (_lp(fp).exists() and _lp(fp).stat().st_size >= 50)]
    if todo:
        tls = threading.local()

        def _sess() -> requests.Session:
            s = getattr(tls, "s", None)
            if s is None:
                s = requests.Session()
                s.headers.update({"ssoid": ssoid})
                tls.s = s
            return s

        def _dl(fp: str) -> bool:
            url = f"{betfair_sso.HIST_API_BASE}/DownloadFile?filePath={urllib.parse.quote(fp, safe='')}"
            for _ in range(3):
                try:
                    r = _sess().get(url, timeout=90)
                    if r.status_code == 200 and len(r.content) >= 20:
                        _lp(fp).write_bytes(r.content)
                        return True
                except Exception:
                    time.sleep(0.4)
            return False

        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_dl, fp) for fp in todo]
            ok = sum(1 for f in as_completed(futs) if f.result())
        print(f"Downloaded {ok}/{len(todo)} new .bz2 files")
    return sorted(BZ2_DIR.glob("*.bz2"))


def parse_all_bz2(
    paths: list[pathlib.Path],
    checkpoints: dict[int, dict[str, int]],
    truth: dict[tuple[int, str], str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bf_mismatches = 0
    bf_checked = 0

    for lp in sorted(set(paths)):
        try:
            lines = bz2.decompress(lp.read_bytes()).decode("utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        if not lines:
            continue
        mdef_last: dict[str, Any] | None = None
        market_id = ""
        ltp_events: list[tuple[int, int, float]] = []
        max_pt = 0
        for ln in lines:
            d = json.loads(ln)
            pt = int(d.get("pt") or 0)
            if pt:
                max_pt = max(max_pt, pt)
            for mc in d.get("mc", []):
                if mc.get("id"):
                    market_id = str(mc["id"])
                if "marketDefinition" in mc:
                    mdef_last = mc["marketDefinition"]
                for rc in mc.get("rc", []):
                    if "ltp" in rc and rc["ltp"] is not None:
                        ltp_events.append((pt, int(rc["id"]), float(rc["ltp"])))

        if mdef_last is None or not ltp_events:
            continue
        runners = mdef_last.get("runners") or []
        r_meta: dict[int, tuple[str, str, int]] = {}
        for r in runners:
            rid = int(r["id"])
            rname = str(r.get("name") or "").strip()
            tm = BF_NAME_TO_TEAM.get(rname.lower().replace(".", ""), "")
            st = str(r.get("status") or "").upper()
            bf_won = 1 if st == "WINNER" else (0 if st == "LOSER" else -1)
            r_meta[rid] = (tm, rname, bf_won)
        n_nfl = sum(1 for tm, _, _ in r_meta.values() if tm)
        canon = canonicalize_market_type(
            mdef_last.get("marketType", ""),
            mdef_last.get("name", ""),
            mdef_last.get("eventName", ""),
            n_nfl,
        )
        if canon is None:
            continue

        last_ltp_pt = max(x[0] for x in ltp_events)
        ltp_ts = pd.to_datetime(last_ltp_pt, unit="ms", utc=True)
        # Skip preseason-only truncated streams (e.g. 2020 market stopped on 2020-09-11 before Week 1!)
        if ltp_ts.month in (8, 9, 10):
            continue
        season = int(ltp_ts.year) if ltp_ts.month >= 11 else int(ltp_ts.year - 1)
        if season not in checkpoints:
            continue

        gt_winner = truth.get((season, canon))
        if not gt_winner:
            continue
        # Verify 0 settlement mismatches whenever Betfair recorded a WINNER!
        bf_winners = [tm for tm, _, w in r_meta.values() if w == 1 and tm]
        if bf_winners:
            bf_checked += 1
            if bf_winners[0] != gt_winner:
                bf_mismatches += 1
                print(f"  SETTLEMENT MISMATCH: {season} {canon}: BF={bf_winners[0]} vs GT={gt_winner}")

        ltp_events.sort(key=lambda x: x[0])
        cp_items = sorted(checkpoints[season].items(), key=lambda x: x[1])
        latest_ltp: dict[int, tuple[float, int]] = {}
        ev_i = 0
        n_ev = len(ltp_events)

        for cp_name, cp_ms in cp_items:
            # Skip checkpoints strictly AFTER last trade in this market (already clinched/settled!)
            if cp_ms > last_ltp_pt + 24 * 3600_000:
                continue
            while ev_i < n_ev and ltp_events[ev_i][0] <= cp_ms:
                pt_e, rid_e, ltp_e = ltp_events[ev_i]
                latest_ltp[rid_e] = (ltp_e, pt_e)
                ev_i += 1
            if not latest_ltp:
                continue
            rids = [rid for rid, (tm, _, _) in r_meta.items() if tm]
            if len(rids) < 2:
                continue
            odds_arr = np.array([latest_ltp.get(rid, (np.nan, 0))[0] for rid in rids], dtype=np.float64)
            valid_mask = np.isfinite(odds_arr) & (odds_arr > 1.0)
            if valid_mask.sum() < 2:
                continue
            overround = float(np.sum(np.where(valid_mask, 1.0 / odds_arr, 0.0)))
            probs = power_devig_probs(odds_arr)
            for rid, o_val, p_val in zip(rids, odds_arr, probs):
                tm, rname, bf_won = r_meta[rid]
                last_pt = latest_ltp.get(rid, (np.nan, 0))[1]
                age_hrs = (cp_ms - last_pt) / 3600_000.0 if last_pt > 0 else np.nan
                rows.append({
                    "season": season,
                    "checkpoint": cp_name,
                    "checkpoint_utc": pd.to_datetime(cp_ms, unit="ms", utc=True),
                    "market_id": market_id,
                    "market_type": canon,
                    "raw_market_type": str(mdef_last.get("marketType") or ""),
                    "market_name": str(mdef_last.get("name") or ""),
                    "last_ltp_utc": ltp_ts,
                    "runner_id": rid,
                    "team": tm,
                    "runner_name": rname,
                    "ltp": float(o_val) if np.isfinite(o_val) else np.nan,
                    "bf_raw_prob": (1.0 / float(o_val)) if (np.isfinite(o_val) and o_val > 1.0) else 0.0,
                    "bf_power_prob": float(p_val),
                    "overround": overround,
                    "ltp_age_hrs": float(age_hrs) if np.isfinite(age_hrs) else np.nan,
                    "won": int(tm == gt_winner),
                    "bf_settled_checked": int(bool(bf_winners)),
                    "n_ltp_market": n_ev,
                })

    assert bf_mismatches == 0, f"Found {bf_mismatches} settlement mismatches!"
    print(f"Settlement verification: {bf_checked}/{bf_checked} Betfair-settled markets matched games.parquet 100% (0 mismatches!)")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("n_ltp_market", ascending=False).drop_duplicates(
            subset=["season", "checkpoint", "market_type", "team"], keep="first"
        ).sort_values(["season", "market_type", "checkpoint", "team"]).reset_index(drop=True)
    return df


def main() -> None:
    ssoid = betfair_sso.get_valid_ssoid()
    games = pd.read_parquet(GAMES_PARQUET)
    checkpoints = _build_season_checkpoints(games)
    truth = compute_ground_truth_winners(games)

    files = fetch_filelist(ssoid)
    print(f"Found {len(files)} Betfair Historic NFL futures .bz2 files (29678534 + 33201018)")
    paths = download_files(ssoid, files)
    df = parse_all_bz2(paths, checkpoints, truth)
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"\nSaved {len(df):,} parsed rows -> {OUT_PARQUET}")
    if not df.empty:
        print("\nMarkets x Seasons coverage (# of checkpoints):")
        piv = df.groupby(["season", "market_type"])["checkpoint"].nunique().unstack(fill_value=0)
        print(piv.to_string())
        print("\nSuper Bowl winners check (at pre_wc):")
        sb = df[(df["market_type"] == "SUPER_BOWL_WINNER") & (df["checkpoint"] == "pre_wc") & (df["won"] == 1)]
        print(sb[["season", "team", "ltp", "bf_power_prob", "overround", "n_ltp_market"]].to_string(index=False))


if __name__ == "__main__":
    main()
