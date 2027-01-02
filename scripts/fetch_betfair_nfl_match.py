"""Download & parse Betfair Exchange Historic NFL Match Odds, Handicaps, and Totals (2021-2026).

Uses Betfair Historic Data (``Other Sports``, ``Basic Plan``, 2021-09 through 2026-11)
filtering strictly for NFL games (32 NFL team names, ``eventTypeId == "6423"``) across:
  - ``MATCH_ODDS`` (Moneyline)
  - ``HANDICAP`` (Point Spread)
  - ``COMBINED_TOTAL`` (Total Points O/U)

Extracts strictly causal pre-kickoff LTP snapshots at multiple lead times BEFORE kickoff
(``marketTime`` / first ``inPlay == True``):
  - ``open`` (first traded LTP for both runners)
  - ``t48h``, ``t24h``, ``t6h``, ``t60m``, ``t5m``, ``close`` (last pre-inplay LTP)

Raw .bz2 streams and parsed parquet live strictly outside git in:
  ``C:/dev/local_odds_cache/betfair/nfl_match_bz2/``
  ``C:/dev/local_odds_cache/betfair/betfair_nfl_match_2021_2026.parquet``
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
import betfair_sso

BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")
BZ2_DIR = BF_DIR / "nfl_match_bz2"
FILELIST_PATH = BF_DIR / "betfair_nfl_match_2021_2026_filelist.json"
OUT_PARQUET = BF_DIR / "betfair_nfl_match_2021_2026.parquet"

NFL_TEAMS_FULL: dict[str, str] = {
    "Arizona Cardinals": "ARI",
    "Atlanta Falcons": "ATL",
    "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR",
    "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN",
    "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN",
    "Detroit Lions": "DET",
    "Green Bay Packers": "GB",
    "Houston Texans": "HOU",
    "Indianapolis Colts": "IND",
    "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV",
    "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA",
    "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN",
    "New England Patriots": "NE",
    "New Orleans Saints": "NO",
    "New York Giants": "NYG",
    "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI",
    "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA",
    "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN",
    "Washington Commanders": "WAS",
    "Washington Football Team": "WAS",
}
TEAM_LOWER_TO_CODE = {k.lower(): v for k, v in NFL_TEAMS_FULL.items()}

LEAD_WINDOWS_HRS: list[tuple[str, float]] = [
    ("t48h", 48.0),
    ("t24h", 24.0),
    ("t6h", 6.0),
    ("t60m", 1.0),
    ("t5m", 5.0 / 60.0),
    ("close", 0.0),
]


def _list_req(ssoid: str, payload: dict[str, Any]) -> list[str]:
    req = urllib.request.Request(
        f"{betfair_sso.HIST_API_BASE}/DownloadListOfFiles",
        data=json.dumps(payload).encode("utf-8"),
        headers={"ssoid": ssoid, "Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return []


def fetch_filelist(ssoid: str, force: bool = False) -> list[str]:
    if FILELIST_PATH.exists() and not force:
        return json.loads(FILELIST_PATH.read_text(encoding="utf-8"))

    # Active NFL season date windows (Sep-Feb for 2021..2025, Sep-Nov for 2026 Basic Plan cap)
    windows: list[tuple[int, int, int, int]] = [
        (2021, 9, 2021, 12),
        (2022, 1, 2022, 2),
        (2022, 9, 2022, 12),
        (2023, 1, 2023, 2),
        (2023, 9, 2023, 12),
        (2024, 1, 2024, 2),
        (2024, 9, 2024, 12),
        (2025, 1, 2025, 2),
        (2025, 9, 2025, 12),
        (2026, 1, 2026, 2),
        (2026, 9, 2026, 11),
    ]
    # Querying by 17 teams covers >95%? No — query all 33 names across 11 windows in parallel (fast: ~15s!)
    # Each NFL game appears under both home & away team names -> exact 100% coverage after dedup!
    mts = ["MATCH_ODDS", "HANDICAP", "COMBINED_TOTAL"]
    tasks = [(tname, y1, m1, y2, m2) for tname in NFL_TEAMS_FULL for (y1, m1, y2, m2) in windows]
    seen: set[str] = set()
    files: list[str] = []
    lock = threading.Lock()

    def _run_one(item: tuple[str, int, int, int, int]) -> int:
        tname, y1, m1, y2, m2 = item
        res = _list_req(ssoid, {
            "sport": "Other Sports",
            "plan": "Basic Plan",
            "fromDay": 1, "fromMonth": m1, "fromYear": y1,
            "toDay": calendar.monthrange(y2, m2)[1], "toMonth": m2, "toYear": y2,
            "eventId": None,
            "eventName": tname,
            "marketTypesCollection": mts,
            "countriesCollection": [],
            "fileTypeCollection": ["M"],
        })
        added = 0
        with lock:
            for fp in res:
                if fp not in seen:
                    seen.add(fp)
                    files.append(fp)
                    added += 1
        return added

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_run_one, tasks))
    files.sort()
    FILELIST_PATH.write_text(json.dumps(files, indent=2), encoding="utf-8")
    print(f"Filelist complete: {len(files):,} unique NFL match/HC/total .bz2 files in {time.perf_counter()-t0:.1f}s")
    return files


def download_files(ssoid: str, files: list[str]) -> list[pathlib.Path]:
    BZ2_DIR.mkdir(parents=True, exist_ok=True)

    def _lp(fp: str) -> pathlib.Path:
        parts = fp.strip("/").split("/")
        return BZ2_DIR / f"{parts[-2]}_{parts[-1]}"

    todo = [fp for fp in files if not (_lp(fp).exists() and _lp(fp).stat().st_size >= 40)]
    print(f"Download queue: {len(todo):,} to fetch ({len(files) - len(todo):,} already cached)")
    if todo:
        t0 = time.perf_counter()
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
            for attempt in range(6):
                try:
                    time.sleep(0.12)
                    r = _sess().get(url, timeout=60)
                    if r.status_code == 200 and len(r.content) >= 20:
                        _lp(fp).write_bytes(r.content)
                        return True
                    if r.status_code == 429:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    time.sleep(0.4 * (attempt + 1))
                except Exception:
                    time.sleep(0.6 * (attempt + 1))
            return False

        ok = 0
        with ThreadPoolExecutor(max_workers=3) as ex:
            for res in ex.map(_dl, todo):
                if res:
                    ok += 1
        print(f"Downloaded {ok:,}/{len(todo):,} .bz2 files in {time.perf_counter()-t0:.1f}s")
    return sorted(BZ2_DIR.glob("*.bz2"))


def power_devig_2way(o1: float, o2: float) -> tuple[float, float]:
    if not (np.isfinite(o1) and np.isfinite(o2) and o1 > 1.0 and o2 > 1.0):
        return np.nan, np.nan
    r1, r2 = 1.0 / o1, 1.0 / o2
    if r1 + r2 <= 1.0:
        s = r1 + r2
        return r1 / s, r2 / s
    lo, hi = 0.2, 5.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if r1**mid + r2**mid > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p1, p2 = r1**k, r2**k
    return p1 / (p1 + p2), p2 / (p1 + p2)


def _parse_event_teams(ev_name: str) -> tuple[str | None, str | None]:
    s = str(ev_name or "").strip()
    for sep in (" @ ", " At ", " at "):
        if sep in s:
            a, h = s.split(sep, 1)
            return TEAM_LOWER_TO_CODE.get(a.strip().lower()), TEAM_LOWER_TO_CODE.get(h.strip().lower())
    return None, None


def _parse_one_bz2(lp: pathlib.Path) -> list[dict[str, Any]]:
    try:
        lines = bz2.decompress(lp.read_bytes()).decode("utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    if not lines:
        return []

    mdef_first: dict[str, Any] | None = None
    mdef_last: dict[str, Any] | None = None
    market_id = ""
    inplay_pt: int | None = None
    # Key LTP history by (runner_id, hc) where hc is rounded float (0.0 for MATCH_ODDS)
    ltp_hist: dict[tuple[int, float], list[tuple[int, float]]] = {}

    for ln in lines:
        try:
            d = json.loads(ln)
        except Exception:
            continue
        pt = int(d.get("pt") or 0)
        for mc in d.get("mc", []):
            if mc.get("id"):
                market_id = str(mc["id"])
            if "marketDefinition" in mc:
                md = mc["marketDefinition"]
                if mdef_first is None:
                    mdef_first = md
                mdef_last = md
                if md.get("inPlay") and inplay_pt is None and pt > 0:
                    inplay_pt = pt
            for rc in mc.get("rc", []):
                if "ltp" in rc and pt > 0:
                    rid = int(rc["id"])
                    hc_val = round(float(rc.get("hc", 0.0)), 2)
                    val = float(rc["ltp"])
                    if val > 1.0:
                        ltp_hist.setdefault((rid, hc_val), []).append((pt, val))

    if mdef_last is None or str(mdef_last.get("eventTypeId", "")) != "6423":
        return []

    mtype = str(mdef_last.get("marketType", "")).upper()
    if mtype not in ("MATCH_ODDS", "HANDICAP", "COMBINED_TOTAL"):
        return []
    ev_name = str(mdef_last.get("eventName", ""))
    away_c, home_c = _parse_event_teams(ev_name)
    if not away_c or not home_c:
        return []

    mtime_str = str(mdef_last.get("marketTime") or mdef_first.get("marketTime") or "")
    try:
        mtime_ms = int(pd.Timestamp(mtime_str).value // 10**6)
    except Exception:
        return []

    # Strictly causal pre-kickoff cutoff: first inPlay timestamp near marketTime, else marketTime
    cutoff_ms = inplay_pt if (inplay_pt is not None and abs(inplay_pt - mtime_ms) <= 6 * 3600 * 1000) else mtime_ms

    runners = mdef_last.get("runners", [])
    if len(runners) < 2:
        return []

    def _ltp_at(pre_list: list[tuple[int, float]], target_ms: int) -> tuple[float, float]:
        best_pt = -1
        best_v = np.nan
        for pt, v in pre_list:
            if pt <= target_ms:
                best_pt = pt
                best_v = v
            else:
                break
        if best_pt < 0:
            return np.nan, np.nan
        return best_v, (target_ms - best_pt) / 3600000.0

    def _make_row(
        s1_label: str,
        s2_label: str,
        line_val: float,
        s1_status: str,
        pre1: list[tuple[int, float]],
        pre2: list[tuple[int, float]],
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "market_id": market_id,
            "event_id": str(mdef_last.get("eventId", "")),
            "event_name": ev_name,
            "market_type": mtype,
            "market_name": str(mdef_last.get("name", "")),
            "market_time_utc": mtime_str,
            "gameday_utc": mtime_str[:10],
            "away_team": away_c,
            "home_team": home_c,
            "side1_label": s1_label,
            "side2_label": s2_label,
            "line_val": line_val,
            "side1_won": 1 if s1_status == "WINNER" else (0 if s1_status == "LOSER" else np.nan),
            "n_pre_ltp_s1": len(pre1),
            "n_pre_ltp_s2": len(pre2),
            "open_s1_odds": pre1[0][1],
            "open_s2_odds": pre2[0][1],
            "open_lead_hrs": round((cutoff_ms - max(pre1[0][0], pre2[0][0])) / 3600000.0, 2),
        }
        op1, _ = power_devig_2way(pre1[0][1], pre2[0][1])
        row["open_s1_prob"] = op1
        for wname, hrs in LEAD_WINDOWS_HRS:
            tgt = int(cutoff_ms - hrs * 3600 * 1000)
            o1, age1 = _ltp_at(pre1, tgt)
            o2, age2 = _ltp_at(pre2, tgt)
            p1, _ = power_devig_2way(o1, o2)
            row[f"{wname}_s1_odds"] = o1
            row[f"{wname}_s2_odds"] = o2
            row[f"{wname}_s1_prob"] = p1
            row[f"{wname}_max_age_hrs"] = max(age1, age2) if (np.isfinite(age1) and np.isfinite(age2)) else np.nan
        return row

    out_rows: list[dict[str, Any]] = []

    if mtype == "MATCH_ODDS":
        if len(runners) != 2:
            return []
        by_tm: dict[str, dict[str, Any]] = {}
        for r in runners:
            tm = TEAM_LOWER_TO_CODE.get(str(r.get("name", "")).strip().lower())
            if tm:
                rid = int(r["id"])
                pre = [(pt, v) for (pt, v) in ltp_hist.get((rid, 0.0), []) if pt <= cutoff_ms]
                by_tm[tm] = {"status": str(r.get("status", "")).upper(), "pre": pre}
        if home_c in by_tm and away_c in by_tm and by_tm[home_c]["pre"] and by_tm[away_c]["pre"]:
            out_rows.append(_make_row(home_c, away_c, np.nan, by_tm[home_c]["status"], by_tm[home_c]["pre"], by_tm[away_c]["pre"]))
        return out_rows

    if mtype == "HANDICAP":
        # Asian-style multi-line: pair (home_team, hc=h) with (away_team, hc=-h)
        home_lines: dict[float, tuple[int, str]] = {}
        away_lines: dict[float, tuple[int, str]] = {}
        for r in runners:
            if r.get("hc") is None:
                continue
            hc_v = round(float(r["hc"]), 2)
            tm = TEAM_LOWER_TO_CODE.get(str(r.get("name", "")).strip().lower())
            if tm == home_c:
                home_lines[hc_v] = (int(r["id"]), str(r.get("status", "")).upper())
            elif tm == away_c:
                away_lines[hc_v] = (int(r["id"]), str(r.get("status", "")).upper())
        for h_hc, (h_rid, h_stat) in home_lines.items():
            a_key = round(-h_hc, 2)
            if a_key not in away_lines:
                continue
            a_rid, _ = away_lines[a_key]
            pre1 = [(pt, v) for (pt, v) in ltp_hist.get((h_rid, h_hc), []) if pt <= cutoff_ms]
            pre2 = [(pt, v) for (pt, v) in ltp_hist.get((a_rid, a_key), []) if pt <= cutoff_ms]
            if pre1 and pre2:
                out_rows.append(_make_row(home_c, away_c, h_hc, h_stat, pre1, pre2))
        return out_rows

    if mtype == "COMBINED_TOTAL":
        # Asian-style multi-line: pair (Over, hc=L) with (Under, hc=L)
        ov_lines: dict[float, tuple[int, str]] = {}
        un_lines: dict[float, tuple[int, str]] = {}
        for r in runners:
            if r.get("hc") is None:
                continue
            hc_v = round(float(r["hc"]), 2)
            rn = str(r.get("name", "")).strip().lower()
            if "over" in rn:
                ov_lines[hc_v] = (int(r["id"]), str(r.get("status", "")).upper())
            elif "under" in rn:
                un_lines[hc_v] = (int(r["id"]), str(r.get("status", "")).upper())
        for l_hc, (o_rid, o_stat) in ov_lines.items():
            if l_hc not in un_lines:
                continue
            u_rid, _ = un_lines[l_hc]
            pre1 = [(pt, v) for (pt, v) in ltp_hist.get((o_rid, l_hc), []) if pt <= cutoff_ms]
            pre2 = [(pt, v) for (pt, v) in ltp_hist.get((u_rid, l_hc), []) if pt <= cutoff_ms]
            if pre1 and pre2:
                out_rows.append(_make_row("OVER", "UNDER", l_hc, o_stat, pre1, pre2))
        return out_rows

    return out_rows


def main() -> None:
    t0 = time.perf_counter()
    ssoid = betfair_sso.get_valid_ssoid()
    files = fetch_filelist(ssoid)
    paths = download_files(ssoid, files)

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_parse_one_bz2, paths):
            rows.extend(res)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["_lv"] = df["line_val"].fillna(-9999.0)
        df = df.sort_values("n_pre_ltp_s1", ascending=False).drop_duplicates(
            subset=["market_id", "_lv"], keep="first"
        ).drop(columns=["_lv"]).sort_values(["market_time_utc", "market_type", "line_val"]).reset_index(drop=True)
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"\nSaved {len(df):,} parsed NFL Betfair market-lines -> {OUT_PARQUET} in {time.perf_counter()-t0:.1f}s")
    if not df.empty:
        df["yr"] = pd.to_datetime(df["market_time_utc"], utc=True).dt.year
        print("Rows (market-lines) by year x market_type:")
        print(df.groupby(["yr", "market_type"]).size().unstack(fill_value=0).to_string())
        print("\nUnique games (event_id) by year x market_type:")
        print(df.groupby(["yr", "market_type"])["event_id"].nunique().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
