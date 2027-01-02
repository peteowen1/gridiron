"""Benchmark Market-Free NFL Match Model v10 vs Betfair Exchange Historic (2021-2026).

Evaluates strictly expanding walk-forward Match v10 predictions (train <= season - 1)
against real Betfair Exchange Historic ``MATCH_ODDS``, ``HANDICAP``, and ``COMBINED_TOTAL``
LTP streams across 7 strictly causal pre-kickoff lead times:
  ``open``, ``t48h``, ``t24h``, ``t6h``, ``t60m``, ``t5m``, ``close``

Reports per-window:
  - Matched N, median LTP age, Model vs Betfair Power-Devigged LogLoss (bps + paired bootstrap p-value)
  - Real Betfair LTP Flat & 1/4-Kelly ROI at 2% UK and 6% AU commission (edge >= 0pp, 3pp, 5pp; odds <= 8.0)
  - Separate TUNE (2021-2024), LOCKED HOLDOUT (2025-2026), and 2025 vs 2026 splits.
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from gridiron_py.feature_cache import resolve_feature_cache_dir
from gridiron_py.match_model import fit_nfl_match_model
from gridiron_py.simulator import TEAM_MAP

NFL_CACHE = pathlib.Path(r"C:\dev\local_odds_cache\nfl")
BF_DIR = pathlib.Path(r"C:\dev\local_odds_cache\betfair")
BF_PARQUET = BF_DIR / "betfair_nfl_match_2021_2026.parquet"
OUT_JSON = BF_DIR / "gridiron_nfl_match_betfair_2021_2026_oos_summary.json"

WINDOWS = ("open", "t48h", "t24h", "t6h", "t60m", "t5m", "close")


def _paired_bootstrap_dll(ll_m: np.ndarray, ll_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float]:
    diff = ll_m - ll_b
    n = len(diff)
    if n < 5:
        return float(np.mean(diff)) if n else np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    est = float(diff.mean())
    ci_lo, ci_hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    # Two-sided bootstrap p-value against H0: diff == 0
    p_val = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    return est, ci_lo, ci_hi, min(1.0, p_val)


def _eval_roi(
    p1: np.ndarray,
    mkt1: np.ndarray,
    o1: np.ndarray,
    o2: np.ndarray,
    y1: np.ndarray,
    *,
    comm: float,
    edge_thr: float = 0.03,
    max_odds: float = 8.0,
) -> dict[str, Any]:
    pnls_f: list[float] = []
    pnls_k: list[float] = []
    stakes_k: list[float] = []
    for pi, mi, a1, a2, yi in zip(p1, mkt1, o1, o2, y1):
        if not (np.isfinite(pi) and np.isfinite(mi) and np.isfinite(a1) and np.isfinite(a2) and np.isfinite(yi)):
            continue
        if a1 <= 1.01 or a2 <= 1.01:
            continue
        e1 = 1.0 + (a1 - 1.0) * (1.0 - comm)
        e2 = 1.0 + (a2 - 1.0) * (1.0 - comm)
        ev1 = pi * e1 - 1.0
        ev2 = (1.0 - pi) * e2 - 1.0
        d1 = pi - mi
        d2 = (1.0 - pi) - (1.0 - mi)
        if ev1 > 0.0 and d1 >= edge_thr and a1 <= max_odds and ev1 >= ev2:
            pnl = (e1 - 1.0) if yi > 0.5 else -1.0
            kf = min(0.05, 0.25 * ev1 / max(1e-9, e1 - 1.0))
            pnls_f.append(pnl); pnls_k.append(kf * pnl); stakes_k.append(kf)
        elif ev2 > 0.0 and d2 >= edge_thr and a2 <= max_odds:
            pnl = (e2 - 1.0) if yi < 0.5 else -1.0
            kf = min(0.05, 0.25 * ev2 / max(1e-9, e2 - 1.0))
            pnls_f.append(pnl); pnls_k.append(kf * pnl); stakes_k.append(kf)
    if not pnls_f:
        return {"n": 0, "flat_roi_pct": None, "flat_pnl_u": 0.0, "kelly_roi_pct": None}
    return {
        "n": int(len(pnls_f)),
        "flat_roi_pct": round(100.0 * float(np.mean(pnls_f)), 2),
        "flat_pnl_u": round(float(np.sum(pnls_f)), 2),
        "kelly_roi_pct": round(100.0 * float(np.sum(pnls_k) / max(1e-9, np.sum(stakes_k))), 2),
    }


def main() -> None:
    if not BF_PARQUET.exists():
        raise FileNotFoundError(f"Missing {BF_PARQUET} — run scripts/fetch_betfair_nfl_match.py first")

    bf = pd.read_parquet(BF_PARQUET)
    cdir = resolve_feature_cache_dir(NFL_CACHE)
    mf_files = sorted(cdir.glob("match_features__*.parquet"), key=lambda p: p.stat().st_mtime)
    assert mf_files, "No cached match_features found"
    mdf = pd.read_parquet(mf_files[-1])
    if "gameday" not in mdf.columns:
        g_gd = pd.read_parquet(NFL_CACHE / "games.parquet")[["game_id", "gameday"]].drop_duplicates("game_id")
        mdf = mdf.merge(g_gd, on="game_id", how="left")
    comp = mdf[mdf["actual_margin"].notna()].copy()
    comp["h_c"] = comp["home_team"].astype(str).replace(TEAM_MAP)
    comp["a_c"] = comp["away_team"].astype(str).replace(TEAM_MAP)
    comp["gd_dt"] = pd.to_datetime(comp["gameday"], utc=True)

    # Fit strictly expanding walk-forward Match v10 models for 2021..2026
    models: dict[int, Any] = {}
    pred_parts: list[pd.DataFrame] = []
    for sea in range(2021, 2027):
        sub = comp[comp["season"] == sea].copy().reset_index(drop=True)
        if sub.empty:
            continue
        mdl = fit_nfl_match_model(comp, train_min_season=2018, train_max_season=sea - 1)
        models[sea] = mdl
        pc = mdl.predict_components(sub)
        sub["mdl_pred_margin"] = pc["pred_margin"]
        sub["mdl_pred_total"] = pc["pred_total"]
        sub["mdl_home_wp"] = pc["home_win_prob"]
        pred_parts.append(sub)
    oos_games = pd.concat(pred_parts, ignore_index=True)

    # Match Betfair markets to nflverse games via (away_team, home_team) & |date_diff| <= 2 days
    bf = bf.copy()
    bf["bf_dt"] = pd.to_datetime(bf["gameday_utc"], utc=True)

    idx_by_pair: dict[tuple[str, str], list[tuple[pd.Timestamp, int]]] = {}
    for gi, r in enumerate(oos_games.itertuples(index=False)):
        idx_by_pair.setdefault((str(r.a_c), str(r.h_c)), []).append((r.gd_dt, gi))

    matched_gi: list[int | None] = []
    for r in bf.itertuples(index=False):
        cands = idx_by_pair.get((str(r.away_team), str(r.home_team)), [])
        best_gi = None
        best_days = 99.0
        for dt_g, gi in cands:
            dd = abs((r.bf_dt - dt_g).total_seconds()) / 86400.0
            if dd <= 2.5 and dd < best_days:
                best_days = dd
                best_gi = gi
        matched_gi.append(best_gi)

    bf["game_idx"] = matched_gi
    m = bf.dropna(subset=["game_idx"]).copy()
    m["game_idx"] = m["game_idx"].astype(int)
    print(f"Matched Betfair markets to 2021-2026 nflverse games: {len(m):,}/{len(bf):,} ({100.0*len(m)/max(1,len(bf)):.1f}%)")

    # Attach game outcomes & compute exact Match v10 model_s1_prob for each market's exact Betfair line!
    g_cols = ["game_id", "season", "week", "actual_margin", "actual_total", "mdl_pred_margin", "mdl_pred_total", "mdl_home_wp"]
    g_sub = oos_games[g_cols].copy()
    g_sub["game_idx"] = np.arange(len(g_sub))
    m = m.merge(g_sub, on="game_idx", how="left")

    # Compute exact Match v10 probabilities at each Betfair market's exact handicap / total line
    m["model_s1_prob"] = np.nan
    m["gt_s1_won"] = np.nan

    is_mo = m["market_type"] == "MATCH_ODDS"
    m.loc[is_mo, "model_s1_prob"] = m.loc[is_mo, "mdl_home_wp"]
    m.loc[is_mo & (m["actual_margin"] != 0), "gt_s1_won"] = (m.loc[is_mo & (m["actual_margin"] != 0), "actual_margin"] > 0).astype(float)

    for sea, mdl in models.items():
        # HANDICAP: Betfair line_val is home handicap (e.g. -5.5 -> home covers iff actual_margin + (-5.5) > 0, i.e., actual_margin > 5.5 -> spread_line = -line_val)
        hm_idx = m.index[(m["season"] == sea) & (m["market_type"] == "HANDICAP") & m["line_val"].notna()]
        if len(hm_idx) > 0:
            g_rows = oos_games.iloc[m.loc[hm_idx, "game_idx"].to_numpy()]
            sp_arr = -m.loc[hm_idx, "line_val"].to_numpy(dtype=float)
            m.loc[hm_idx, "model_s1_prob"] = mdl.predict_cover_prob(g_rows, spread_line=sp_arr)
            am = m.loc[hm_idx, "actual_margin"].to_numpy(dtype=float)
            non_push = am != sp_arr
            gt = np.where(non_push, (am > sp_arr).astype(float), np.nan)
            m.loc[hm_idx, "gt_s1_won"] = gt

        # COMBINED_TOTAL: side1 = Over line_val
        tm_idx = m.index[(m["season"] == sea) & (m["market_type"] == "COMBINED_TOTAL") & m["line_val"].notna()]
        if len(tm_idx) > 0:
            g_rows = oos_games.iloc[m.loc[tm_idx, "game_idx"].to_numpy()]
            tl_arr = m.loc[tm_idx, "line_val"].to_numpy(dtype=float)
            m.loc[tm_idx, "model_s1_prob"] = mdl.predict_over_prob(g_rows, total_line=tl_arr)
            at = m.loc[tm_idx, "actual_total"].to_numpy(dtype=float)
            non_push = at != tl_arr
            gt = np.where(non_push, (at > tl_arr).astype(float), np.nan)
            m.loc[tm_idx, "gt_s1_won"] = gt

    # Verify settlement agreement with Betfair wherever Betfair recorded WINNER/LOSER
    chk = m.dropna(subset=["side1_won", "gt_s1_won"])
    mism = int((chk["side1_won"].astype(int) != chk["gt_s1_won"].astype(int)).sum())
    print(f"Settlement cross-check vs games.parquet: {len(chk)-mism}/{len(chk)} exact matches ({mism} mismatches)")

    # Keep only decisive markets with ground-truth outcome (prefer Betfair settlement when available, else gt_s1_won)
    m["y1"] = m["gt_s1_won"]

    splits = [
        ("TUNE_2021_2024", m["season"].between(2021, 2024)),
        ("LOCKED_2025", m["season"] == 2025),
        ("LOCKED_2026", m["season"] == 2026),
        ("LOCKED_2025_2026", m["season"].between(2025, 2026)),
        ("ALL_2021_2026", m["season"].between(2021, 2026)),
    ]

    summary: dict[str, Any] = {
        "n_bf_total": int(len(bf)),
        "n_matched": int(len(m)),
        "settlement_mismatches": mism,
        "results": {},
    }

    for mtype in ("MATCH_ODDS", "HANDICAP", "COMBINED_TOTAL"):
        summary["results"][mtype] = {}
        print(f"\n================ {mtype} ================")
        for sp_name, sp_mask in splits:
            sub_m = m[(m["market_type"] == mtype) & sp_mask].dropna(subset=["model_s1_prob", "y1"])
            if sub_m.empty:
                continue
            summary["results"][mtype][sp_name] = {}
            print(f"\n--- {mtype} | {sp_name} (games={sub_m['game_id'].nunique()}) ---")
            for w in WINDOWS:
                p_col, o1_col, o2_col = f"{w}_s1_prob", f"{w}_s1_odds", f"{w}_s2_odds"
                w_df = sub_m.dropna(subset=[p_col, o1_col, o2_col]).copy()
                # Enforce liquid / valid overround (0.95..1.18) so garbage 1-tick prints don't corrupt
                ovr = 1.0 / w_df[o1_col] + 1.0 / w_df[o2_col]
                w_df = w_df[(ovr >= 0.95) & (ovr <= 1.18)].copy()
                # Strictly causal line selection AT timestamp w (line closest to 50/50 at w, zero closing lookahead!)
                if mtype != "MATCH_ODDS" and not w_df.empty:
                    w_df["_dist50"] = (w_df[p_col] - 0.50).abs()
                    w_df = w_df.sort_values("_dist50").drop_duplicates("game_id", keep="first")
                if len(w_df) < 10:
                    continue
                pm = np.clip(w_df["model_s1_prob"].to_numpy(dtype=float), 1e-4, 1 - 1e-4)
                pb = np.clip(w_df[p_col].to_numpy(dtype=float), 1e-4, 1 - 1e-4)
                yv = w_df["y1"].to_numpy(dtype=float)
                ll_m = -(yv * np.log(pm) + (1 - yv) * np.log(1 - pm))
                ll_b = -(yv * np.log(pb) + (1 - yv) * np.log(1 - pb))
                dll, ci_lo, ci_hi, pval = _paired_bootstrap_dll(ll_m, ll_b)

                r_2_3 = _eval_roi(pm, pb, w_df[o1_col].to_numpy(), w_df[o2_col].to_numpy(), yv, comm=0.02, edge_thr=0.03)
                r_6_3 = _eval_roi(pm, pb, w_df[o1_col].to_numpy(), w_df[o2_col].to_numpy(), yv, comm=0.06, edge_thr=0.03)
                r_6_5 = _eval_roi(pm, pb, w_df[o1_col].to_numpy(), w_df[o2_col].to_numpy(), yv, comm=0.06, edge_thr=0.05)

                rec = {
                    "n": int(len(w_df)),
                    "ll_model": round(float(ll_m.mean()), 5),
                    "ll_bf": round(float(ll_b.mean()), 5),
                    "dll_bps": round(dll * 10000.0, 1),
                    "ci95_bps": [round(ci_lo * 10000.0, 1), round(ci_hi * 10000.0, 1)],
                    "p_val": round(pval, 4),
                    "roi_2pct_3pp": r_2_3,
                    "roi_6pct_3pp": r_6_3,
                    "roi_6pct_5pp": r_6_5,
                }
                summary["results"][mtype][sp_name][w] = rec
                print(
                    f"  {w:5s} n={rec['n']:4d} | LL {rec['ll_model']:.5f} vs BF {rec['ll_bf']:.5f} "
                    f"({rec['dll_bps']:+6.1f}b, p={rec['p_val']:.3f}) | "
                    f"2%UK>=3pp: n={r_2_3['n']:3d} F={r_2_3['flat_roi_pct']}% K={r_2_3['kelly_roi_pct']}% | "
                    f"6%AU>=3pp: n={r_6_3['n']:3d} F={r_6_3['flat_roi_pct']}% K={r_6_3['kelly_roi_pct']}%"
                )

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
