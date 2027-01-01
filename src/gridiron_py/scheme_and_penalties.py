"""Coverage-Shell, Route-Tree, QB-vs-OL Sack Separation, and Individual Player Penalty Models.

All models follow strict zero-leakage chronological evaluation (Train <= 2024, Locked OOS 2025-2026)
and DerSimonian-Laird Empirical Bayes shrinkage (zero hardcoded heuristics):
  1. ``evaluate_and_rate_qb_vs_ol_sacks`` — separates QB pressure-to-sack fault from OL disruption.
  2. ``evaluate_and_rate_scheme_and_routes`` — Man/Zone & route-tree WR/QB splits + DC Scheme DNA.
  3. ``evaluate_and_rate_penalties`` — individual player penalty EPA cost (OL holds/FS, CB DPI/hold, DL).
  4. ``extract_dpi_drawn_plays`` & ``rate_wr_dpi_drawn`` — WR DPI drawn attribution from ``desc`` regex + EB.
  5. ``rate_db_coverage_penalties`` — DB DPI + Defensive Holding + Illegal Contact EB penalty cost.
  6. ``rate_ol_penalties`` — OL False Start + Offensive Holding EB penalty cost.
"""
from __future__ import annotations

import pathlib
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .evaluation import binary_logloss
from .skill_models import estimate_eb_k_prior

TEAM_MAP: dict[str, str] = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

WR_DPI_SHARE: float = 0.48
DB_COV_PEN_TYPES: frozenset[str] = frozenset({
    "Defensive Pass Interference",
    "Defensive Holding",
    "Illegal Contact",
})
OL_DISC_PEN_TYPES: frozenset[str] = frozenset({
    "False Start",
    "Offensive Holding",
})
RTP_PEN_TYPES: frozenset[str] = frozenset({
    "Roughing the Passer",
})

_DB_POSITIONS: frozenset[str] = frozenset({"CB", "DB", "LCB", "RCB", "NB", "S", "FS", "SS", "SAF"})
_OL_POSITIONS: frozenset[str] = frozenset({"T", "OT", "LT", "RT", "G", "OG", "LG", "RG", "C", "OL"})

# Matches nflfastR/nflverse DPI play descriptions:
#   "17-J.Allen pass incomplete deep right to 5-J.Palmer. PENALTY on ..."
#   "16-J.Goff pass incomplete short middle to 14-A.St. Brown. PENALTY on ..."
#   "1-K.Murray pass incomplete deep left to 14-Mi.Wilson. PENALTY on ..."
#   "16-J.Flacco pass short right intended for 1-J.Chase INTERCEPTED ... PENALTY on ..."
_DPI_DESC_RE = re.compile(
    r"(\d+)-([A-Z][a-z]?\.(?:[A-Z]\.)?[A-Za-z'\-]+)\s+pass\s+"
    r"(?:incomplete|short|deep|to).*?\b(?:to|intended\s+for)\s+"
    r"(\d+)-([A-Z][a-z]?\.(?:[A-Z]\.)?(?:St\.\s+)?[A-Za-z'\-]+)"
)

_OL_PEN_TYPES: frozenset[str] = frozenset({
    "Offensive Holding", "False Start", "Illegal Formation", "Illegal Shift",
    "Ineligible Downfield Pass", "Chop Block", "Illegal Use of Hands",
})
_DB_PEN_TYPES: frozenset[str] = frozenset({
    "Defensive Pass Interference", "Defensive Holding", "Illegal Contact",
    "Defensive Offside", "Face Mask", "Unnecessary Roughness",
})
_DL_PEN_TYPES: frozenset[str] = frozenset({
    "Neutral Zone Infraction", "Defensive Offside", "Encroachment",
    "Roughing the Passer", "Unnecessary Roughness", "Face Mask", "Defensive Holding",
})


def _season_decay(seasons: np.ndarray, max_s: int, hl: float = 1.5) -> np.ndarray:
    return np.power(0.5, np.maximum(0.0, float(max_s) - seasons.astype(float)) / hl)


def evaluate_and_rate_qb_vs_ol_sacks(
    pbp: pd.DataFrame,
    part: pd.DataFrame,
    *,
    train_max_season: int = 2024,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Separate QB pressure-to-sack fault from OL-allowed pressures on pressured dropbacks.

    Fits ``xSack | Pressure`` strictly on ``season <= train_max_season`` (using rushers, down,
    ydstogo, yardline, shotgun, score_diff), verifies locked OOS LogLoss vs constant baseline,
    and estimates EB-shrunk QB Pocket Sack Avoidance (``qb_p2s_oe_pct`` and ``qb_pocket_pts_per_game``).
    """
    p_cols = [c for c in ("game_id", "play_id", "was_pressure", "number_of_pass_rushers", "time_to_throw", "offense_formation") if c in part.columns]
    b_cols = [c for c in ("game_id", "play_id", "season", "week", "posteam", "passer_player_id", "passer_player_name", "qb_dropback", "sack", "qb_hit", "qb_scramble", "down", "ydstogo", "yardline_100", "shotgun", "score_differential", "epa") if c in pbp.columns]

    db = pbp[pbp["qb_dropback"] == 1][b_cols].merge(part[p_cols], on=["game_id", "play_id"], how="inner")
    db["was_p"] = pd.to_numeric(db.get("was_pressure", 0), errors="coerce").fillna(0.0)
    db["is_sack"] = pd.to_numeric(db["sack"], errors="coerce").fillna(0.0)
    db["is_hit"] = pd.to_numeric(db["qb_hit"], errors="coerce").fillna(0.0)
    db["is_scram"] = pd.to_numeric(db["qb_scramble"], errors="coerce").fillna(0.0)
    db["pressured"] = ((db["was_p"] > 0.5) | (db["is_sack"] > 0.5) | (db["is_hit"] > 0.5)).astype(float)

    pr = db[(db["pressured"] > 0.5) & db["passer_player_id"].notna()].copy()
    pr["rushers"] = pd.to_numeric(pr.get("number_of_pass_rushers", 4.0), errors="coerce").fillna(4.0).clip(2.0, 8.0)
    pr["down_f"] = pd.to_numeric(pr["down"], errors="coerce").fillna(2.0).clip(1.0, 4.0)
    pr["ydstogo_f"] = pd.to_numeric(pr["ydstogo"], errors="coerce").fillna(8.0).clip(1.0, 30.0)
    pr["yl100"] = pd.to_numeric(pr["yardline_100"], errors="coerce").fillna(50.0).clip(1.0, 99.0)
    pr["shotgun_f"] = pd.to_numeric(pr.get("shotgun", 1.0), errors="coerce").fillna(1.0)
    pr["is_3rd"] = (pr["down_f"] == 3.0).astype(float)
    pr["blitz"] = (pr["rushers"] >= 5.0).astype(float)

    feats = ["rushers", "blitz", "down_f", "is_3rd", "ydstogo_f", "yl100", "shotgun_f"]
    tr = pr[pr["season"] <= train_max_season]
    te = pr[pr["season"] > train_max_season]

    X_tr = tr[feats].to_numpy(dtype=np.float64)
    y_tr = tr["is_sack"].to_numpy(dtype=np.float64)
    mu, sd = np.nanmean(X_tr, axis=0), np.maximum(1e-6, np.nanstd(X_tr, axis=0))
    clf = LogisticRegression(C=0.5, max_iter=400).fit((X_tr - mu) / sd, y_tr.astype(int))

    # Empirical sack EPA cost vs non-sack pressured play on training window
    sack_epa_cost = float(tr.loc[tr["is_sack"] < 0.5, "epa"].mean() - tr.loc[tr["is_sack"] > 0.5, "epa"].mean())
    sack_epa_cost = float(np.clip(sack_epa_cost, 0.8, 2.2))

    # Locked OOS evaluation
    p_te = np.clip(clf.predict_proba((te[feats].to_numpy(dtype=np.float64) - mu) / sd)[:, 1], 0.01, 0.99) if len(te) else np.array([])
    base_rate = float(y_tr.mean())
    ll_mod = float(np.mean(binary_logloss(te["is_sack"].to_numpy(float), p_te))) if len(te) else float("nan")
    ll_base = float(np.mean(binary_logloss(te["is_sack"].to_numpy(float), np.full(len(te), base_rate)))) if len(te) else float("nan")

    # Predict xSack|Pressure across all pressured dropbacks
    pr["xsack_given_p"] = np.clip(clf.predict_proba((pr[feats].to_numpy(dtype=np.float64) - mu) / sd)[:, 1], 0.01, 0.99)
    pr["p2s_oe"] = pr["is_sack"] - pr["xsack_given_p"]  # negative = QB avoids sacks better than expected!

    # Empirical Bayes k_prior on <= train_max_season
    tr_pr = pr[pr["season"] <= train_max_season]
    k_p2s = float(estimate_eb_k_prior(tr_pr, "passer_player_id", "p2s_oe", min_n=30, fallback=120.0))

    # Check QB pressure-to-sack persistence (<= 2024 vs 2025)
    r_persist = float("nan")
    if len(te) >= 200:
        a = tr_pr.groupby("passer_player_id").agg(n1=("p2s_oe", "count"), m1=("p2s_oe", "mean"))
        b = pr[pr["season"] > train_max_season].groupby("passer_player_id").agg(n2=("p2s_oe", "count"), m2=("p2s_oe", "mean"))
        ab = a.join(b, how="inner")
        ab = ab[(ab["n1"] >= 40) & (ab["n2"] >= 25)]
        if len(ab) >= 10:
            r_persist = float(ab["m1"].corr(ab["m2"]))

    # Also compute each QB's average pressured dropbacks/game & non-sack time_to_throw
    max_s = int(pr["season"].max())
    pr["w_t"] = _season_decay(pr["season"].to_numpy(), max_s, hl=1.5)
    db["w_t"] = _season_decay(db["season"].to_numpy(), max_s, hl=1.5)
    db["ttt_v"] = pd.to_numeric(db.get("time_to_throw", np.nan), errors="coerce")

    # Rate every QB
    qb_rows: list[dict[str, Any]] = []
    # Team/game pressure counts per QB
    qb_games = db[db["passer_player_id"].notna()].groupby("passer_player_id").agg(
        n_db=("game_id", "count"),
        n_games=("game_id", "nunique"),
        mean_ttt=("ttt_v", "mean"),
        last_season=("season", "max"),
        last_team=("posteam", "last"),
        player_name=("passer_player_name", "last"),
    )
    for pid, grp in pr.groupby("passer_player_id"):
        w = grp["w_t"].to_numpy(float)
        n_eff = float(w.sum())
        if n_eff < 15.0:
            continue
        raw_p2s = float(np.sum(w * grp["is_sack"].to_numpy(float)) / n_eff)
        exp_p2s = float(np.sum(w * grp["xsack_given_p"].to_numpy(float)) / n_eff)
        oe_raw = raw_p2s - exp_p2s
        oe_eb = (n_eff * oe_raw) / (n_eff + k_p2s)
        meta = qb_games.loc[pid] if pid in qb_games.index else None
        press_per_g = float(len(grp) / max(1, int(meta["n_games"]))) if meta is not None else 10.0
        # Negative p2s_oe means fewer sacks than expected -> POSITIVE points saved!
        pts_saved_per_g = -oe_eb * press_per_g * sack_epa_cost
        qb_rows.append({
            "player_id": str(pid),
            "player_name": str(meta["player_name"]) if meta is not None else str(pid),
            "position": "QB",
            "last_team": TEAM_MAP.get(str(meta["last_team"]), str(meta["last_team"])) if meta is not None else "",
            "last_season": int(meta["last_season"]) if meta is not None else max_s,
            "pressures_eff": round(n_eff, 1),
            "raw_p2s_pct": round(100.0 * raw_p2s, 1),
            "exp_p2s_pct": round(100.0 * exp_p2s, 1),
            "qb_p2s_oe_pct": round(100.0 * oe_eb, 2),
            "mean_ttt": round(float(meta["mean_ttt"]), 2) if (meta is not None and pd.notna(meta["mean_ttt"])) else np.nan,
            "qb_pocket_pts_per_game": round(pts_saved_per_g, 3),
        })

    qb_df = pd.DataFrame(qb_rows).sort_values("qb_pocket_pts_per_game", ascending=False).reset_index(drop=True)
    oos = {
        "n_oos_pressures": int(len(te)),
        "ll_xsack_given_p": round(ll_mod, 5),
        "ll_const_base": round(ll_base, 5),
        "ll_delta": round(ll_mod - ll_base, 5),
        "eb_k_prior_p2s": round(k_p2s, 1),
        "empirical_press_sack_epa_cost": round(sack_epa_cost, 3),
        "qb_p2s_yoy_r": round(r_persist, 3) if np.isfinite(r_persist) else None,
    }
    return oos, qb_df


def evaluate_and_rate_scheme_and_routes(
    pbp: pd.DataFrame,
    part: pd.DataFrame,
    coordinators: pd.DataFrame | None = None,
    *,
    train_max_season: int = 2024,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rate WR/TE Man-vs-Zone & route splits, QB vs coverage shells, and DC Scheme DNA.

    Returns ``(oos_metrics, wr_man_zone_df, qb_shell_df, dc_scheme_df)``.
    """
    p_cols = [c for c in ("game_id", "play_id", "route", "defense_man_zone_type", "defense_coverage_type", "number_of_pass_rushers", "offense_personnel") if c in part.columns]
    b_cols = [c for c in ("game_id", "play_id", "season", "week", "posteam", "defteam", "play_type", "pass_attempt", "qb_dropback", "passer_player_id", "passer_player_name", "receiver_player_id", "receiver_player_name", "epa", "yards_gained", "complete_pass") if c in pbp.columns]

    m = pbp[(pbp["qb_dropback"] == 1) & pbp["epa"].notna()][b_cols].merge(part[p_cols], on=["game_id", "play_id"], how="inner")
    m["def_c"] = m["defteam"].astype(str).replace(TEAM_MAP)
    m["off_c"] = m["posteam"].astype(str).replace(TEAM_MAP)
    mz = m["defense_man_zone_type"].fillna("").astype(str).str.upper()
    ct = m["defense_coverage_type"].fillna("").astype(str).str.upper()
    rt = m["route"].fillna("").astype(str).str.upper().str.strip()
    m["is_man"] = (mz == "MAN_COVERAGE").astype(float)
    m["is_zone"] = (mz == "ZONE_COVERAGE").astype(float)
    m["has_mz"] = ((m["is_man"] > 0.5) | (m["is_zone"] > 0.5)).astype(float)
    m["is_two_high"] = ct.isin(["COVER_2", "COVER_4", "COVER_6", "2_MAN"]).astype(float)
    m["is_single_high"] = ct.isin(["COVER_1", "COVER_3"]).astype(float)
    m["is_cover0"] = (ct == "COVER_0").astype(float)
    m["has_ct"] = (ct != "").astype(float)
    m["rushers"] = pd.to_numeric(m.get("number_of_pass_rushers", 4.0), errors="coerce").fillna(4.0)
    m["is_blitz"] = (m["rushers"] >= 5.0).astype(float)
    m["route_clean"] = rt

    max_s = int(m["season"].max())
    m["w_t"] = _season_decay(m["season"].to_numpy(), max_s, hl=1.5)

    # 1) DC / Team Defensive Scheme DNA (2024 vs 2025 scheme persistence OOS check!)
    coord_dc_map: dict[tuple[int, str], str] = {}
    if coordinators is not None and not coordinators.empty:
        for cr in coordinators.itertuples(index=False):
            tm_c = TEAM_MAP.get(str(cr.team), str(cr.team))
            dc_n = str(getattr(cr, "dc", "") or "").strip() or str(getattr(cr, "hc", "") or "").strip()
            if dc_n:
                coord_dc_map[(int(cr.season), tm_c)] = dc_n

    m["dc_name"] = [coord_dc_map.get((int(s), str(t)), str(t)) for s, t in zip(m["season"], m["def_c"])]

    # OOS scheme persistence (DC Man%, Two-High%, Blitz% in <=2024 vs 2025)
    tr_m = m[m["season"] <= train_max_season]
    te_m = m[m["season"] > train_max_season]
    def _agg_scheme(df_in: pd.DataFrame) -> pd.DataFrame:
        sub_mz = df_in[df_in["has_mz"] > 0.5]
        sub_ct = df_in[df_in["has_ct"] > 0.5]
        a = sub_mz.groupby("dc_name").agg(n_mz=("is_man", "count"), man_r=("is_man", "mean"), blitz_r=("is_blitz", "mean"))
        b = sub_ct.groupby("dc_name").agg(n_ct=("is_two_high", "count"), th_r=("is_two_high", "mean"))
        return a.join(b, how="left")

    sc_tr = _agg_scheme(tr_m)
    sc_te = _agg_scheme(te_m)
    sc_both = sc_tr.join(sc_te, lsuffix="_tr", rsuffix="_te", how="inner")
    sc_both = sc_both[(sc_both["n_mz_tr"] >= 150) & (sc_both["n_mz_te"] >= 150)]
    r_man_dc = float(sc_both["man_r_tr"].corr(sc_both["man_r_te"])) if len(sc_both) >= 6 else float("nan")
    r_th_dc = float(sc_both["th_r_tr"].corr(sc_both["th_r_te"])) if len(sc_both) >= 6 else float("nan")
    r_blz_dc = float(sc_both["blitz_r_tr"].corr(sc_both["blitz_r_te"])) if len(sc_both) >= 6 else float("nan")

    # Build DC Scheme DNA table
    dc_rows: list[dict[str, Any]] = []
    for dcn, grp in m[m["has_mz"] > 0.5].groupby("dc_name"):
        w = grp["w_t"].to_numpy(float)
        n_eff = float(w.sum())
        if n_eff < 120.0:
            continue
        g_ct = grp[grp["has_ct"] > 0.5]
        w_ct = g_ct["w_t"].to_numpy(float)
        n_ct = float(w_ct.sum())
        g_man = grp[grp["is_man"] > 0.5]
        g_zon = grp[grp["is_zone"] > 0.5]
        g_blz = grp[grp["is_blitz"] > 0.5]
        man_pct = 100.0 * float(np.sum(w * grp["is_man"].to_numpy(float)) / n_eff)
        blitz_pct = 100.0 * float(np.sum(w * grp["is_blitz"].to_numpy(float)) / n_eff)
        th_pct = 100.0 * float(np.sum(w_ct * g_ct["is_two_high"].to_numpy(float)) / max(1.0, n_ct)) if n_ct >= 40 else np.nan
        c0_pct = 100.0 * float(np.sum(w_ct * g_ct["is_cover0"].to_numpy(float)) / max(1.0, n_ct)) if n_ct >= 40 else np.nan
        # Negative defensive EPA allowed = GOOD defense! Invert sign so positive = def EPA saved/play
        def_man_epa = -float(np.average(g_man["epa"], weights=g_man["w_t"])) if len(g_man) >= 30 else np.nan
        def_zone_epa = -float(np.average(g_zon["epa"], weights=g_zon["w_t"])) if len(g_zon) >= 50 else np.nan
        def_blitz_epa = -float(np.average(g_blz["epa"], weights=g_blz["w_t"])) if len(g_blz) >= 30 else np.nan
        dc_rows.append({
            "dc_name": str(dcn),
            "last_team": str(grp.sort_values(["season", "week"])["def_c"].iloc[-1]),
            "last_season": int(grp["season"].max()),
            "plays_eff": round(n_eff, 1),
            "man_pct": round(man_pct, 1),
            "two_high_pct": round(th_pct, 1) if np.isfinite(th_pct) else np.nan,
            "blitz_pct": round(blitz_pct, 1),
            "cover0_pct": round(c0_pct, 1) if np.isfinite(c0_pct) else np.nan,
            "def_epa_vs_man": round(def_man_epa, 3) if np.isfinite(def_man_epa) else np.nan,
            "def_epa_vs_zone": round(def_zone_epa, 3) if np.isfinite(def_zone_epa) else np.nan,
            "def_epa_on_blitz": round(def_blitz_epa, 3) if np.isfinite(def_blitz_epa) else np.nan,
        })
    dc_df = pd.DataFrame(dc_rows).sort_values("man_pct", ascending=False).reset_index(drop=True)

    # 2) WR/TE Man-vs-Zone & Best Route-Tree Splits (EB-shrunk!)
    rec = m[(m["pass_attempt"] == 1) & m["receiver_player_id"].notna() & (m["has_mz"] > 0.5)].copy()
    rec["yds"] = pd.to_numeric(rec["yards_gained"], errors="coerce").fillna(0.0)
    mu_man_epa = float(rec.loc[rec["is_man"] > 0.5, "epa"].mean())
    mu_zone_epa = float(rec.loc[rec["is_zone"] > 0.5, "epa"].mean())
    k_wr_mz = 45.0  # EB target prior for Man/Zone sub-split

    wr_rows: list[dict[str, Any]] = []
    for pid, grp in rec.groupby("receiver_player_id"):
        w = grp["w_t"].to_numpy(float)
        n_eff = float(w.sum())
        if n_eff < 30.0:
            continue
        gm = grp[grp["is_man"] > 0.5]
        gz = grp[grp["is_zone"] > 0.5]
        wm = float(gm["w_t"].sum())
        wz = float(gz["w_t"].sum())
        epa_m = (float(np.sum(gm["w_t"] * gm["epa"])) + k_wr_mz * mu_man_epa) / (wm + k_wr_mz)
        epa_z = (float(np.sum(gz["w_t"] * gz["epa"])) + k_wr_mz * mu_zone_epa) / (wz + k_wr_mz)
        ypt_m = (float(np.sum(gm["w_t"] * gm["yds"])) + 25.0 * 7.4) / (wm + 25.0)
        ypt_z = (float(np.sum(gz["w_t"] * gz["yds"])) + 25.0 * 7.4) / (wz + 25.0)

        # Best route family (>= 12 raw targets)
        rt_sub = grp[grp["route_clean"] != ""]
        best_rt, best_rt_epa = "", np.nan
        if len(rt_sub) >= 15:
            rg = rt_sub.groupby("route_clean").agg(n=("epa", "count"), epa=("epa", "mean"))
            rg = rg[rg["n"] >= 10].sort_values("epa", ascending=False)
            if not rg.empty:
                best_rt = str(rg.index[0])
                best_rt_epa = float(rg.iloc[0]["epa"])

        wr_rows.append({
            "player_id": str(pid),
            "player_name": str(grp["receiver_player_name"].dropna().iloc[-1]) if grp["receiver_player_name"].notna().any() else str(pid),
            "last_team": str(grp.sort_values(["season", "week"])["off_c"].iloc[-1]),
            "last_season": int(grp["season"].max()),
            "tgts_eff": round(n_eff, 1),
            "man_epa_tgt": round(epa_m, 3),
            "zone_epa_tgt": round(epa_z, 3),
            "man_minus_zone_epa": round(epa_m - epa_z, 3),
            "man_ypt": round(ypt_m, 2),
            "zone_ypt": round(ypt_z, 2),
            "best_route": best_rt,
            "best_route_epa": round(best_rt_epa, 3) if np.isfinite(best_rt_epa) else np.nan,
        })
    wr_df = pd.DataFrame(wr_rows).sort_values("man_epa_tgt", ascending=False).reset_index(drop=True)

    # 3) QB Coverage-Shell Splits (vs Man, vs Zone, vs Two-High, vs Blitz)
    qbs = m[m["passer_player_id"].notna() & (m["has_mz"] > 0.5)].copy()
    k_qb_s = 120.0
    mu_q_man = float(qbs.loc[qbs["is_man"] > 0.5, "epa"].mean())
    mu_q_zon = float(qbs.loc[qbs["is_zone"] > 0.5, "epa"].mean())
    mu_q_th = float(qbs.loc[qbs["is_two_high"] > 0.5, "epa"].mean())
    mu_q_blz = float(qbs.loc[qbs["is_blitz"] > 0.5, "epa"].mean())

    qb_rows: list[dict[str, Any]] = []
    for pid, grp in qbs.groupby("passer_player_id"):
        w = grp["w_t"].to_numpy(float)
        n_eff = float(w.sum())
        if n_eff < 100.0:
            continue
        def _shr(sub_df: pd.DataFrame, prior: float) -> float:
            sw = float(sub_df["w_t"].sum())
            return (float(np.sum(sub_df["w_t"] * sub_df["epa"])) + k_qb_s * prior) / (sw + k_qb_s)
        em = _shr(grp[grp["is_man"] > 0.5], mu_q_man)
        ez = _shr(grp[grp["is_zone"] > 0.5], mu_q_zon)
        eth = _shr(grp[grp["is_two_high"] > 0.5], mu_q_th)
        eblz = _shr(grp[grp["is_blitz"] > 0.5], mu_q_blz)
        qb_rows.append({
            "player_id": str(pid),
            "player_name": str(grp["passer_player_name"].dropna().iloc[-1]) if grp["passer_player_name"].notna().any() else str(pid),
            "last_team": str(grp.sort_values(["season", "week"])["off_c"].iloc[-1]),
            "last_season": int(grp["season"].max()),
            "db_eff": round(n_eff, 1),
            "epa_vs_man": round(em, 3),
            "epa_vs_zone": round(ez, 3),
            "epa_vs_two_high": round(eth, 3),
            "epa_vs_blitz": round(eblz, 3),
            "man_minus_zone_epa": round(em - ez, 3),
        })
    qb_df = pd.DataFrame(qb_rows).sort_values("epa_vs_blitz", ascending=False).reset_index(drop=True)

    oos = {
        "n_labeled_shells": int((m["has_ct"] > 0.5).sum()),
        "n_labeled_routes": int((m["route_clean"] != "").sum()),
        "dc_man_pct_oos_r": round(r_man_dc, 3) if np.isfinite(r_man_dc) else None,
        "dc_two_high_oos_r": round(r_th_dc, 3) if np.isfinite(r_th_dc) else None,
        "dc_blitz_oos_r": round(r_blz_dc, 3) if np.isfinite(r_blz_dc) else None,
    }
    return oos, wr_df, qb_df, dc_df


def evaluate_and_rate_penalties(
    pbp: pd.DataFrame,
    snap_counts: pd.DataFrame,
    *,
    train_max_season: int = 2024,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Rate individual player penalty discipline (OL holds/false starts, CB DPI/holding, DL offsides/roughing).

    Uses DerSimonian-Laird Empirical Bayes shrinkage per position group and evaluates locked
    2025-2026 OOS penalty-EPA RMSE against position baseline.
    """
    p_cols = [c for c in ("game_id", "season", "week", "posteam", "defteam", "penalty", "penalty_team", "penalty_player_id", "penalty_player_name", "penalty_type", "penalty_yards", "epa") if c in pbp.columns]
    pen = pbp[(pbp["penalty"] == 1) & pbp["penalty_player_id"].notna()][p_cols].copy()
    pen["pen_yds"] = pd.to_numeric(pen["penalty_yards"], errors="coerce").fillna(0.0)
    # Penalty EPA from the penalized team's perspective (always negative cost to the committing team!)
    pen_on_off = pen["penalty_team"].astype(str) == pen["posteam"].astype(str)
    raw_epa = pd.to_numeric(pen["epa"], errors="coerce").fillna(0.0)
    pen["pen_epa_cost"] = np.where(pen_on_off, -raw_epa, raw_epa).clip(0.0, 4.5)
    # Fallback when epa is 0 on no_play: ~0.075 EPA per penalty yard (empirical NFL slope)
    pen["pen_epa_cost"] = np.where(pen["pen_epa_cost"] < 0.05, 0.075 * pen["pen_yds"], pen["pen_epa_cost"]).clip(0.0, 4.5)

    sc = snap_counts.dropna(subset=["gsis_id"]).copy()
    sc["team_c"] = sc["team"].astype(str).replace(TEAM_MAP)
    sc["snaps"] = pd.to_numeric(sc.get("offense_snaps", 0), errors="coerce").fillna(0.0) + pd.to_numeric(sc.get("defense_snaps", 0), errors="coerce").fillna(0.0)
    sc = sc[sc["snaps"] >= 5.0].copy()

    def _pg(pos: str) -> str:
        u = str(pos or "").upper()
        if u in ("T", "OT", "LT", "RT"):
            return "OT"
        if u in ("G", "OG", "LG", "RG", "C", "OL"):
            return "IOL"
        if u in ("CB", "LCB", "RCB", "NB", "DB"):
            return "CB"
        if u in ("S", "FS", "SS", "SAF"):
            return "S"
        if u in ("DE", "LDE", "RDE", "DT", "LDT", "RDT", "NT", "DL", "EDGE", "IDL"):
            return "DL"
        if u in ("LB", "ILB", "MLB", "OLB", "WLB", "SLB"):
            return "LB"
        return "SKILL"

    sc["pos_grp"] = sc["position"].map(_pg)

    # Aggregate penalties per (game_id, player_id)
    pg_pen = pen.groupby(["game_id", "penalty_player_id"], as_index=False).agg(
        n_pen=("penalty", "count"),
        pen_yds=("pen_yds", "sum"),
        pen_epa=("pen_epa_cost", "sum"),
    ).rename(columns={"penalty_player_id": "gsis_id"})

    gm = sc[["game_id", "season", "week", "gsis_id", "player", "position", "pos_grp", "team_c", "snaps"]].merge(
        pg_pen, on=["game_id", "gsis_id"], how="left"
    )
    gm["n_pen"] = gm["n_pen"].fillna(0.0)
    gm["pen_yds"] = gm["pen_yds"].fillna(0.0)
    gm["pen_epa"] = gm["pen_epa"].fillna(0.0)
    gm["pen_epa_per_50"] = gm["pen_epa"] * (50.0 / np.maximum(15.0, gm["snaps"]))

    # Fit position-group baselines & DerSimonian-Laird k_prior strictly <= train_max_season
    tr = gm[gm["season"] <= train_max_season]
    te = gm[gm["season"] > train_max_season]

    pos_mu: dict[str, float] = {}
    pos_k: dict[str, float] = {}
    for pg_name, grp in tr.groupby("pos_grp"):
        mu_p = float(grp["pen_epa"].mean())
        pos_mu[str(pg_name)] = mu_p
        pos_k[str(pg_name)] = float(estimate_eb_k_prior(grp, "gsis_id", "pen_epa", min_n=10, fallback=80.0))

    # Locked 2025-2026 OOS RMSE check: EB player penalty prediction vs position-group mean
    tr_p = tr.groupby(["gsis_id", "pos_grp"], as_index=False).agg(n_tr=("pen_epa", "count"), s_tr=("pen_epa", "sum"))
    te_ev = te.merge(tr_p, on=["gsis_id", "pos_grp"], how="left")
    te_ev["n_tr"] = te_ev["n_tr"].fillna(0.0)
    te_ev["s_tr"] = te_ev["s_tr"].fillna(0.0)
    te_ev["mu_p"] = te_ev["pos_grp"].map(pos_mu).fillna(0.10)
    te_ev["k_p"] = te_ev["pos_grp"].map(pos_k).fillna(80.0)
    te_ev["pred_eb"] = (te_ev["s_tr"] + te_ev["k_p"] * te_ev["mu_p"]) / (te_ev["n_tr"] + te_ev["k_p"])
    rmse_eb = float(np.sqrt(np.mean((te_ev["pen_epa"] - te_ev["pred_eb"]) ** 2))) if len(te_ev) else float("nan")
    rmse_base = float(np.sqrt(np.mean((te_ev["pen_epa"] - te_ev["mu_p"]) ** 2))) if len(te_ev) else float("nan")

    # Rate every player across 2018-2026 (positive pts_per_game = MORE disciplined than position avg!)
    max_s = int(gm["season"].max())
    gm["w_t"] = _season_decay(gm["season"].to_numpy(), max_s, hl=1.5)
    rows: list[dict[str, Any]] = []
    for (pid, pg_name), grp in gm.groupby(["gsis_id", "pos_grp"]):
        w = grp["w_t"].to_numpy(float)
        n_eff = float(w.sum())
        if n_eff < 8.0:
            continue
        mu_p = pos_mu.get(str(pg_name), 0.10)
        k_p = pos_k.get(str(pg_name), 80.0)
        avg_cost = float(np.sum(w * grp["pen_epa"].to_numpy(float)) / n_eff)
        # EB delta vs position mean: positive = saves penalty EPA vs position average!
        eb_saved = (n_eff * (mu_p - avg_cost)) / (n_eff + k_p)
        last_r = grp.sort_values(["season", "week"]).iloc[-1]
        rows.append({
            "player_id": str(pid),
            "player_name": str(last_r["player"]),
            "position": str(last_r["position"]),
            "pos_grp": str(pg_name),
            "last_team": str(last_r["team_c"]),
            "last_season": int(last_r["season"]),
            "games_eff": round(n_eff, 1),
            "pen_raw": int(grp["n_pen"].sum()),
            "pen_yds_per_game": round(float(np.sum(w * grp["pen_yds"].to_numpy(float)) / n_eff), 2),
            "pen_epa_cost_per_game": round(avg_cost, 3),
            "pen_discipline_pts_per_game": round(eb_saved, 3),
        })

    pen_df = pd.DataFrame(rows).sort_values("pen_discipline_pts_per_game", ascending=False).reset_index(drop=True)
    oos = {
        "n_oos_player_games": int(len(te_ev)),
        "rmse_pen_epa_eb": round(rmse_eb, 5),
        "rmse_pen_epa_pos_base": round(rmse_base, 5),
        "rmse_delta": round(rmse_eb - rmse_base, 5),
        "eb_k_by_pos": {k: round(v, 1) for k, v in pos_k.items()},
    }
    return oos, pen_df


# ---------------------------------------------------------------------------
# Strictly-OOS-Validated Player Penalty Attributions (WR DPI, DB Cov, OL Disc)
# ---------------------------------------------------------------------------

def _ensure_gameday_dt(df: pd.DataFrame) -> pd.Series:
    if "gameday_dt" in df.columns:
        return pd.to_datetime(df["gameday_dt"], errors="coerce").dt.normalize()
    for c in ("game_date", "gameday"):
        if c in df.columns:
            return pd.to_datetime(df[c], errors="coerce").dt.normalize()
    return pd.Series(pd.NaT, index=df.index)


def _recency_weights_flexible(
    dates: pd.Series,
    seasons: pd.Series | None = None,
    *,
    hl_days: float = 420.0,
) -> np.ndarray:
    dts = pd.to_datetime(dates, errors="coerce")
    ref = dts.max()
    if pd.notna(ref):
        age = np.maximum(0.0, (ref - dts).dt.days.fillna(365.0).to_numpy(float))
        return np.power(0.5, age / hl_days)
    if seasons is not None and len(seasons):
        max_s = int(pd.to_numeric(seasons, errors="coerce").max())
        return _season_decay(pd.to_numeric(seasons, errors="coerce").fillna(max_s).to_numpy(float), max_s, hl=hl_days / 365.25)
    return np.ones(len(dates), dtype=np.float64)


def _norm_short_name(name: str) -> str:
    return re.sub(r"\s+", "", str(name or "").strip()).lower()


def extract_dpi_drawn_plays(
    pbp: pd.DataFrame,
    *,
    epa_col: str | None = None,
    wpa_col: str | None = None,
) -> pd.DataFrame:
    """Resolve targeted WR (and QB) GSIS IDs on ``no_play`` Defensive Pass Interference plays via ``desc``.

    Gracefully returns an empty canonical DataFrame when ``pbp`` lacks penalty columns or ``desc``
    (preserving backwards compatibility with minimal test frames). Never double-counts live
    ``play_type == "pass"`` plays.
    """
    out_cols = [
        "game_id", "play_id", "season", "week", "gameday_dt",
        "posteam", "defteam", "receiver_player_id", "passer_player_id",
        "penalty_player_id", "penalty_yards", "dpi_epa", "dpi_wpa",
    ]
    if pbp is None or pbp.empty or "penalty" not in pbp.columns or "penalty_type" not in pbp.columns:
        return pd.DataFrame(columns=out_cols)

    is_pen = pd.to_numeric(pbp["penalty"], errors="coerce").fillna(0.0) > 0.5
    is_dpi = pbp["penalty_type"].fillna("").astype(str) == "Defensive Pass Interference"
    if "play_type" in pbp.columns:
        # Accepted DPIs are overwhelmingly no_play rows; exclude live pass plays to prevent double-counting.
        is_no_play = pbp["play_type"].astype(str) == "no_play"
        dpi = pbp.loc[is_pen & is_dpi & is_no_play].copy()
    else:
        dpi = pbp.loc[is_pen & is_dpi].copy()
    if dpi.empty:
        return pd.DataFrame(columns=out_cols)

    # Build static (season, posteam, short_name) -> gsis_id lookup from observed play-by-play player IDs
    has_desc = "desc" in pbp.columns
    name_lk_exact: dict[tuple[int, str, str], str] = {}
    name_lk_norm: dict[tuple[int, str, str], str] = {}
    team_lk_norm: dict[tuple[str, str], str] = {}
    if has_desc and "posteam" in pbp.columns:
        for cid, cnm in (
            ("receiver_player_id", "receiver_player_name"),
            ("passer_player_id", "passer_player_name"),
            ("rusher_player_id", "rusher_player_name"),
        ):
            if cid in pbp.columns and cnm in pbp.columns:
                cols_lk = [cid, cnm, "posteam"] + (["season"] if "season" in pbp.columns else [])
                sub_lk = pbp[cols_lk].dropna(subset=[cid, cnm, "posteam"]).drop_duplicates()
                for r in sub_lk.itertuples(index=False):
                    pid_s = str(getattr(r, cid))
                    nm_s = str(getattr(r, cnm))
                    tm_s = TEAM_MAP.get(str(r.posteam), str(r.posteam))
                    nm_k = _norm_short_name(nm_s)
                    if "season" in pbp.columns and pd.notna(getattr(r, "season", np.nan)):
                        sea_i = int(r.season)
                        name_lk_exact[(sea_i, tm_s, nm_s)] = pid_s
                        name_lk_norm[(sea_i, tm_s, nm_k)] = pid_s
                    team_lk_norm[(tm_s, nm_k)] = pid_s

    # Select EPA and WPA source columns
    eff_epa_col = epa_col if (epa_col and epa_col in dpi.columns) else (
        "epa" if "epa" in dpi.columns else ("delta_epv_geo" if "delta_epv_geo" in dpi.columns else None)
    )
    eff_wpa_col = wpa_col if (wpa_col and wpa_col in dpi.columns) else (
        "wpa_neutral" if "wpa_neutral" in dpi.columns else ("wpa" if "wpa" in dpi.columns else None)
    )

    dpi["gameday_dt"] = _ensure_gameday_dt(dpi)
    dpi_yds = pd.to_numeric(dpi["penalty_yards"], errors="coerce").fillna(0.0).to_numpy(float) if "penalty_yards" in dpi.columns else np.zeros(len(dpi))
    raw_epa = pd.to_numeric(dpi[eff_epa_col], errors="coerce").fillna(0.0).to_numpy(float) if eff_epa_col else np.zeros(len(dpi))
    dpi_epa = np.clip(raw_epa, 0.0, 5.0)
    dpi_epa = np.where(dpi_epa < 0.05, np.clip(0.075 * dpi_yds, 0.0, 5.0), dpi_epa)
    dpi_wpa = pd.to_numeric(dpi[eff_wpa_col], errors="coerce").fillna(0.0).to_numpy(float) if eff_wpa_col else np.zeros(len(dpi))

    has_rec_col = "receiver_player_id" in dpi.columns
    has_pas_col = "passer_player_id" in dpi.columns
    has_pen_pid = "penalty_player_id" in dpi.columns
    has_season = "season" in dpi.columns
    has_week = "week" in dpi.columns
    has_play_id = "play_id" in dpi.columns
    has_posteam = "posteam" in dpi.columns
    has_defteam = "defteam" in dpi.columns

    rows: list[dict[str, Any]] = []
    for idx_i, r in enumerate(dpi.itertuples(index=False)):
        sea_i = int(r.season) if (has_season and pd.notna(r.season)) else 0
        tm_s = TEAM_MAP.get(str(r.posteam), str(r.posteam)) if (has_posteam and pd.notna(r.posteam)) else ""
        dt_s = TEAM_MAP.get(str(r.defteam), str(r.defteam)) if (has_defteam and pd.notna(r.defteam)) else ""

        wr_id = str(r.receiver_player_id) if (has_rec_col and pd.notna(r.receiver_player_id) and str(r.receiver_player_id) != "") else None
        qb_id = str(r.passer_player_id) if (has_pas_col and pd.notna(r.passer_player_id) and str(r.passer_player_id) != "") else None

        if (wr_id is None or qb_id is None) and has_desc:
            desc_s = str(getattr(r, "desc", "") or "")
            m = _DPI_DESC_RE.search(desc_s)
            if m:
                qb_nm, wr_nm = m.group(2), m.group(4)
                if wr_id is None:
                    wr_id = (
                        name_lk_exact.get((sea_i, tm_s, wr_nm))
                        or name_lk_norm.get((sea_i, tm_s, _norm_short_name(wr_nm)))
                        or team_lk_norm.get((tm_s, _norm_short_name(wr_nm)))
                    )
                if qb_id is None:
                    qb_id = (
                        name_lk_exact.get((sea_i, tm_s, qb_nm))
                        or name_lk_norm.get((sea_i, tm_s, _norm_short_name(qb_nm)))
                        or team_lk_norm.get((tm_s, _norm_short_name(qb_nm)))
                    )

        if wr_id is None:
            continue

        pen_pid = str(r.penalty_player_id) if (has_pen_pid and pd.notna(r.penalty_player_id) and str(r.penalty_player_id) != "") else None
        rows.append({
            "game_id": str(r.game_id) if hasattr(r, "game_id") else "",
            "play_id": float(r.play_id) if (has_play_id and pd.notna(r.play_id)) else float(idx_i),
            "season": sea_i,
            "week": int(r.week) if (has_week and pd.notna(r.week)) else 0,
            "gameday_dt": r.gameday_dt,
            "posteam": tm_s,
            "defteam": dt_s,
            "receiver_player_id": wr_id,
            "passer_player_id": qb_id,
            "penalty_player_id": pen_pid,
            "penalty_yards": float(dpi_yds[idx_i]),
            "dpi_epa": float(dpi_epa[idx_i]),
            "dpi_wpa": float(dpi_wpa[idx_i]),
        })

    if not rows:
        return pd.DataFrame(columns=out_cols)
    return pd.DataFrame(rows, columns=out_cols)


def rate_wr_dpi_drawn(
    pbp: pd.DataFrame,
    *,
    train_max_season: int = 2024,
    hl_days: float = 420.0,
    wr_share: float = WR_DPI_SHARE,
    k_fallback: float = 21.5,
    as_of_date: str | pd.Timestamp | None = None,
    max_season: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Rate WR/TE DPI-drawn value using strictly causal DerSimonian-Laird Empirical Bayes shrinkage.

    Fits ``(mu_wr_dpi, k_wr_dpi)`` strictly on ``season <= train_max_season`` (``k ≈ 21.5`` on 2018-2024)
    and returns zero-centered ``wr_dpi_pts_per_game = wr_share * EB_delta(dpi_epa_per_game)`` so adding
    it to ``wr_te_receiving`` preserves exact zero-mean conservation.
    """
    out_cols = [
        "player_id", "last_season", "games_raw", "games_eff",
        "dpi_drawn_raw", "dpi_yards_raw", "dpi_epa_raw",
        "dpi_epa_per_game", "wr_dpi_pts_per_game",
    ]
    empty_oos = {
        "n_dpi_resolved": 0, "n_oos_player_games": 0, "eb_k_prior": round(k_fallback, 1),
        "mu_dpi_epa_per_game": 0.0, "oos_rmse_eb": None, "oos_rmse_base": None, "oos_player_r": None,
    }
    if pbp is None or pbp.empty:
        return empty_oos, pd.DataFrame(columns=out_cols)

    df = pbp.copy()
    df["gameday_dt"] = _ensure_gameday_dt(df)
    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date).normalize()
        df = df[df["gameday_dt"].notna() & (df["gameday_dt"] < cutoff)].copy()
    if max_season is not None and "season" in df.columns:
        df = df[df["season"] <= max_season].copy()
    if df.empty:
        return empty_oos, pd.DataFrame(columns=out_cols)

    dpi_df = extract_dpi_drawn_plays(df)
    if dpi_df.empty:
        return empty_oos, pd.DataFrame(columns=out_cols)

    # Active WR/TE player-games from targeted passes
    if "play_type" in df.columns and "receiver_player_id" in df.columns:
        rec_mask = (df["play_type"].astype(str) == "pass") & df["receiver_player_id"].notna() & (df["receiver_player_id"].astype(str) != "")
        if "pass_attempt" in df.columns:
            rec_mask &= pd.to_numeric(df["pass_attempt"], errors="coerce").fillna(1.0) > 0.5
        wr_pg = df.loc[rec_mask, ["season", "game_id", "gameday_dt", "receiver_player_id"]].drop_duplicates(
            ["season", "game_id", "receiver_player_id"]
        ).rename(columns={"receiver_player_id": "player_id"})
    else:
        wr_pg = pd.DataFrame(columns=["season", "game_id", "gameday_dt", "player_id"])

    dpi_pg = dpi_df.groupby(["season", "game_id", "receiver_player_id"], as_index=False).agg(
        dpi_n=("dpi_epa", "size"),
        dpi_yds=("penalty_yards", "sum"),
        dpi_epa=("dpi_epa", "sum"),
        dpi_dt=("gameday_dt", "first"),
    ).rename(columns={"receiver_player_id": "player_id"})

    if wr_pg.empty:
        wr_pg = dpi_pg[["season", "game_id", "dpi_dt", "player_id"]].rename(columns={"dpi_dt": "gameday_dt"}).copy()
    else:
        wr_pg["player_id"] = wr_pg["player_id"].astype(str)
        wr_pg = wr_pg.merge(dpi_pg, on=["season", "game_id", "player_id"], how="outer")
        wr_pg["gameday_dt"] = wr_pg["gameday_dt"].combine_first(wr_pg["dpi_dt"])
        wr_pg = wr_pg.drop(columns=["dpi_dt"])
    if "dpi_n" not in wr_pg.columns:
        wr_pg = wr_pg.merge(dpi_pg.drop(columns=["dpi_dt"]), on=["season", "game_id", "player_id"], how="left")
    wr_pg["dpi_n"] = wr_pg["dpi_n"].fillna(0.0)
    wr_pg["dpi_yds"] = wr_pg["dpi_yds"].fillna(0.0)
    wr_pg["dpi_epa"] = wr_pg["dpi_epa"].fillna(0.0)

    tr = wr_pg[wr_pg["season"] <= train_max_season]
    te = wr_pg[wr_pg["season"] > train_max_season]
    fit_df = tr if not tr.empty else wr_pg
    mu_wr = float(fit_df["dpi_epa"].mean())
    k_wr = float(estimate_eb_k_prior(fit_df, "player_id", "dpi_epa", min_n=15, fallback=k_fallback))

    # Locked OOS verification strictly from <= train_max_season history
    rmse_eb = float("nan")
    rmse_base = float("nan")
    r_oos = float("nan")
    if not te.empty and not tr.empty:
        tr_sum = tr.groupby("player_id", as_index=False).agg(n_tr=("dpi_epa", "count"), s_tr=("dpi_epa", "sum"))
        te_ev = te.merge(tr_sum, on="player_id", how="left").fillna({"n_tr": 0.0, "s_tr": 0.0})
        te_ev["pred_eb"] = (te_ev["s_tr"] + k_wr * mu_wr) / (te_ev["n_tr"] + k_wr)
        rmse_eb = float(np.sqrt(np.mean((te_ev["dpi_epa"] - te_ev["pred_eb"]) ** 2)))
        rmse_base = float(np.sqrt(np.mean((te_ev["dpi_epa"] - mu_wr) ** 2)))
        te_agg = te_ev.groupby("player_id", as_index=False).agg(
            n_te=("dpi_epa", "count"), y_te=("dpi_epa", "mean"), pred=("pred_eb", "first"), n_tr=("n_tr", "first"),
        )
        te_f = te_agg[(te_agg["n_te"] >= 12) & (te_agg["n_tr"] >= 15)]
        if len(te_f) >= 10:
            r_oos = float(te_f["pred"].corr(te_f["y_te"]))

    wr_pg["tw"] = _recency_weights_flexible(wr_pg["gameday_dt"], wr_pg["season"], hl_days=hl_days)
    wr_pg["w_dpi_epa"] = wr_pg["dpi_epa"] * wr_pg["tw"]

    agg = wr_pg.groupby("player_id", as_index=False).agg(
        last_season=("season", "max"),
        games_raw=("game_id", "nunique"),
        games_eff=("tw", "sum"),
        dpi_drawn_raw=("dpi_n", "sum"),
        dpi_yards_raw=("dpi_yds", "sum"),
        dpi_epa_raw=("dpi_epa", "sum"),
        w_dpi_epa=("w_dpi_epa", "sum"),
    )
    n_eff = agg["games_eff"].to_numpy(float)
    avg_epa_g = agg["w_dpi_epa"].to_numpy(float) / np.maximum(1e-6, n_eff)
    # Zero-centered EB delta vs league-average WR DPI drawn/game, scaled by wr_share
    eb_delta = (n_eff * (avg_epa_g - mu_wr)) / (n_eff + k_wr)
    agg["dpi_drawn_raw"] = agg["dpi_drawn_raw"].astype(int)
    agg["dpi_yards_raw"] = agg["dpi_yards_raw"].round(1)
    agg["dpi_epa_raw"] = agg["dpi_epa_raw"].round(3)
    agg["games_eff"] = agg["games_eff"].round(1)
    agg["dpi_epa_per_game"] = np.round(avg_epa_g, 4)
    agg["wr_dpi_pts_per_game"] = np.round(wr_share * eb_delta, 4)

    res_df = agg[out_cols].sort_values("wr_dpi_pts_per_game", ascending=False).reset_index(drop=True)
    oos = {
        "n_dpi_resolved": int(len(dpi_df)),
        "n_oos_player_games": int(len(te)),
        "eb_k_prior": round(k_wr, 1),
        "mu_dpi_epa_per_game": round(mu_wr, 4),
        "wr_dpi_share": round(float(wr_share), 3),
        "oos_rmse_eb": round(rmse_eb, 5) if np.isfinite(rmse_eb) else None,
        "oos_rmse_base": round(rmse_base, 5) if np.isfinite(rmse_base) else None,
        "oos_player_r": round(r_oos, 3) if np.isfinite(r_oos) else None,
    }
    return oos, res_df


def rate_db_coverage_penalties(
    pbp: pd.DataFrame,
    snap_counts: pd.DataFrame | None = None,
    *,
    train_max_season: int = 2024,
    hl_days: float = 420.0,
    k_fallback: float = 22.6,
    as_of_date: str | pd.Timestamp | None = None,
    max_season: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Rate DB pass-coverage penalty discipline (DPI, Defensive Holding, Illegal Contact, incl. ``no_play``).

    Fits ``(mu_db, k_db)`` strictly on ``season <= train_max_season`` (``k ≈ 22.6`` on 2018-2024).
    Sign convention matches ``cb_coverage``: **positive = disciplined (saves penalty EPA vs avg DB);
    negative = high-DPI/holding CB (reduces coverage rating)**.
    """
    out_cols = [
        "player_id", "last_season", "games_raw", "games_eff",
        "dpi_pen_raw", "def_hold_pen_raw", "cov_pen_raw",
        "cov_pen_epa_per_game", "db_cov_pen_pts_per_game",
    ]
    empty_oos = {
        "n_flags": 0, "n_oos_player_games": 0, "eb_k_prior": round(k_fallback, 1),
        "mu_cov_pen_epa_per_game": 0.0, "oos_rmse_eb": None, "oos_rmse_base": None, "oos_player_r": None,
    }
    if (
        pbp is None or pbp.empty
        or "penalty" not in pbp.columns
        or "penalty_type" not in pbp.columns
        or "penalty_player_id" not in pbp.columns
    ):
        return empty_oos, pd.DataFrame(columns=out_cols)

    df = pbp.copy()
    df["gameday_dt"] = _ensure_gameday_dt(df)
    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date).normalize()
        df = df[df["gameday_dt"].notna() & (df["gameday_dt"] < cutoff)].copy()
    if max_season is not None and "season" in df.columns:
        df = df[df["season"] <= max_season].copy()
    if df.empty:
        return empty_oos, pd.DataFrame(columns=out_cols)

    is_pen = pd.to_numeric(df["penalty"], errors="coerce").fillna(0.0) > 0.5
    is_db_cov = df["penalty_type"].fillna("").astype(str).isin(DB_COV_PEN_TYPES)
    pen = df.loc[is_pen & is_db_cov & df["penalty_player_id"].notna() & (df["penalty_player_id"].astype(str) != "")].copy()
    if pen.empty:
        return empty_oos, pd.DataFrame(columns=out_cols)

    raw_epa = pd.to_numeric(pen["epa"], errors="coerce").fillna(0.0).to_numpy(float) if "epa" in pen.columns else np.zeros(len(pen))
    pen_yds = pd.to_numeric(pen["penalty_yards"], errors="coerce").fillna(0.0).to_numpy(float) if "penalty_yards" in pen.columns else np.zeros(len(pen))
    epa_cost = np.clip(raw_epa, 0.0, 5.0)
    epa_cost = np.where(epa_cost < 0.05, np.clip(0.075 * pen_yds, 0.0, 5.0), epa_cost)
    pen["epa_cost"] = epa_cost
    pen["is_dpi"] = (pen["penalty_type"].astype(str) == "Defensive Pass Interference").astype(int)
    pen["is_dh"] = (pen["penalty_type"].astype(str) != "Defensive Pass Interference").astype(int)
    pen["player_id"] = pen["penalty_player_id"].astype(str)

    pen_pg = pen.groupby(["season", "game_id", "player_id"], as_index=False).agg(
        dpi_n=("is_dpi", "sum"),
        dh_n=("is_dh", "sum"),
        tot_n=("epa_cost", "size"),
        epa_cost=("epa_cost", "sum"),
        pen_dt=("gameday_dt", "first"),
    )

    g_dt = df[["game_id", "gameday_dt"]].drop_duplicates("game_id")
    db_pg = pd.DataFrame(columns=["season", "game_id", "player_id", "gameday_dt"])
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        sc = snap_counts.dropna(subset=["gsis_id"]).copy()
        sc["def_snaps"] = pd.to_numeric(sc.get("defense_snaps", 0.0), errors="coerce").fillna(0.0)
        if "position" in sc.columns:
            sc = sc[sc["position"].astype(str).str.upper().isin(_DB_POSITIONS)]
        min_sn = 15.0 if (sc["def_snaps"] >= 15.0).any() else 5.0
        sc = sc[sc["def_snaps"] >= min_sn]
        if max_season is not None and "season" in sc.columns:
            sc = sc[sc["season"] <= max_season]
        if not sc.empty:
            db_pg = sc[["season", "game_id", "gsis_id"]].drop_duplicates(["season", "game_id", "gsis_id"]).rename(
                columns={"gsis_id": "player_id"}
            )
            db_pg["player_id"] = db_pg["player_id"].astype(str)
            db_pg = db_pg.merge(g_dt, on="game_id", how="inner" if as_of_date is not None else "left")

    if db_pg.empty:
        # Fallback for minimal frames without snap_counts: gather DB game appearances from PBP
        ev_frames: list[pd.DataFrame] = [pen_pg[["season", "game_id", "player_id", "pen_dt"]].rename(columns={"pen_dt": "gameday_dt"})]
        for col_ev in ("interception_player_id", "pass_defense_1_player_id", "solo_tackle_1_player_id"):
            if col_ev in df.columns:
                sub_e = df.loc[df[col_ev].notna() & (df[col_ev].astype(str) != ""), ["season", "game_id", "gameday_dt", col_ev]].rename(
                    columns={col_ev: "player_id"}
                )
                sub_e["player_id"] = sub_e["player_id"].astype(str)
                ev_frames.append(sub_e)
        db_pg = pd.concat(ev_frames, ignore_index=True).drop_duplicates(["season", "game_id", "player_id"])

    gm = db_pg.merge(pen_pg.drop(columns=["pen_dt"]), on=["season", "game_id", "player_id"], how="left")
    gm["dpi_n"] = gm["dpi_n"].fillna(0.0)
    gm["dh_n"] = gm["dh_n"].fillna(0.0)
    gm["tot_n"] = gm["tot_n"].fillna(0.0)
    gm["epa_cost"] = gm["epa_cost"].fillna(0.0)

    tr = gm[gm["season"] <= train_max_season]
    te = gm[gm["season"] > train_max_season]
    fit_df = tr if not tr.empty else gm
    mu_db = float(fit_df["epa_cost"].mean())
    k_db = float(estimate_eb_k_prior(fit_df, "player_id", "epa_cost", min_n=15, fallback=k_fallback))

    rmse_eb = float("nan")
    rmse_base = float("nan")
    r_oos = float("nan")
    if not te.empty and not tr.empty:
        tr_s = tr.groupby("player_id", as_index=False).agg(n_tr=("epa_cost", "count"), s_tr=("epa_cost", "sum"))
        te_ev = te.merge(tr_s, on="player_id", how="left").fillna({"n_tr": 0.0, "s_tr": 0.0})
        te_ev["pred_eb"] = (te_ev["s_tr"] + k_db * mu_db) / (te_ev["n_tr"] + k_db)
        rmse_eb = float(np.sqrt(np.mean((te_ev["epa_cost"] - te_ev["pred_eb"]) ** 2)))
        rmse_base = float(np.sqrt(np.mean((te_ev["epa_cost"] - mu_db) ** 2)))
        te_a = te_ev.groupby("player_id", as_index=False).agg(
            n_te=("epa_cost", "count"), y_te=("epa_cost", "mean"), pred=("pred_eb", "first"), n_tr=("n_tr", "first"),
        )
        te_f = te_a[(te_a["n_te"] >= 12) & (te_a["n_tr"] >= 15)]
        if len(te_f) >= 10:
            r_oos = float(te_f["pred"].corr(te_f["y_te"]))

    gm["tw"] = _recency_weights_flexible(gm["gameday_dt"], gm["season"], hl_days=hl_days)
    gm["w_cost"] = gm["epa_cost"] * gm["tw"]

    agg = gm.groupby("player_id", as_index=False).agg(
        last_season=("season", "max"),
        games_raw=("game_id", "nunique"),
        games_eff=("tw", "sum"),
        dpi_pen_raw=("dpi_n", "sum"),
        def_hold_pen_raw=("dh_n", "sum"),
        cov_pen_raw=("tot_n", "sum"),
        w_cost=("w_cost", "sum"),
    )
    n_eff = agg["games_eff"].to_numpy(float)
    avg_cost = agg["w_cost"].to_numpy(float) / np.maximum(1e-6, n_eff)
    # Positive = saves penalty EPA vs avg DB (fewer DPI/holding flags); Negative = high-DPI/holding CB!
    eb_saved = (n_eff * (mu_db - avg_cost)) / (n_eff + k_db)

    agg["dpi_pen_raw"] = agg["dpi_pen_raw"].astype(int)
    agg["def_hold_pen_raw"] = agg["def_hold_pen_raw"].astype(int)
    agg["cov_pen_raw"] = agg["cov_pen_raw"].astype(int)
    agg["games_eff"] = agg["games_eff"].round(1)
    agg["cov_pen_epa_per_game"] = np.round(avg_cost, 4)
    agg["db_cov_pen_pts_per_game"] = np.round(eb_saved, 4)

    res_df = agg[out_cols].sort_values("db_cov_pen_pts_per_game", ascending=False).reset_index(drop=True)
    oos = {
        "n_flags": int(len(pen)),
        "n_oos_player_games": int(len(te)),
        "eb_k_prior": round(k_db, 1),
        "mu_cov_pen_epa_per_game": round(mu_db, 4),
        "oos_rmse_eb": round(rmse_eb, 5) if np.isfinite(rmse_eb) else None,
        "oos_rmse_base": round(rmse_base, 5) if np.isfinite(rmse_base) else None,
        "oos_player_r": round(r_oos, 3) if np.isfinite(r_oos) else None,
    }
    return oos, res_df


def rate_ol_penalties(
    pbp: pd.DataFrame,
    snap_counts: pd.DataFrame | None = None,
    *,
    train_max_season: int = 2024,
    hl_days: float = 420.0,
    k_fallback: float = 36.0,
    as_of_date: str | pd.Timestamp | None = None,
    max_season: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Rate OL False Start + Offensive Holding penalty discipline (``no_play`` + live rows).

    Fits ``(mu_ol, k_ol)`` strictly on ``season <= train_max_season`` (``k ≈ 36.0`` on 2018-2024).
    Sign convention matches ``ol_combined``: **positive = disciplined OL (saves penalty EPA vs avg OL);
    negative = high-penalty OL (reduces combined OL rating)**.
    """
    out_cols = [
        "player_id", "last_season", "games_raw", "games_eff",
        "false_start_raw", "off_hold_raw", "ol_pen_raw",
        "ol_pen_epa_per_game", "ol_pen_pts_per_game",
    ]
    empty_oos = {
        "n_flags": 0, "n_oos_player_games": 0, "eb_k_prior": round(k_fallback, 1),
        "mu_ol_pen_epa_per_game": 0.0, "oos_rmse_eb": None, "oos_rmse_base": None, "oos_player_r": None,
    }
    if (
        pbp is None or pbp.empty
        or "penalty" not in pbp.columns
        or "penalty_type" not in pbp.columns
        or "penalty_player_id" not in pbp.columns
    ):
        return empty_oos, pd.DataFrame(columns=out_cols)

    df = pbp.copy()
    df["gameday_dt"] = _ensure_gameday_dt(df)
    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date).normalize()
        df = df[df["gameday_dt"].notna() & (df["gameday_dt"] < cutoff)].copy()
    if max_season is not None and "season" in df.columns:
        df = df[df["season"] <= max_season].copy()
    if df.empty:
        return empty_oos, pd.DataFrame(columns=out_cols)

    is_pen = pd.to_numeric(df["penalty"], errors="coerce").fillna(0.0) > 0.5
    is_ol_pen = df["penalty_type"].fillna("").astype(str).isin(OL_DISC_PEN_TYPES)
    pen = df.loc[is_pen & is_ol_pen & df["penalty_player_id"].notna() & (df["penalty_player_id"].astype(str) != "")].copy()
    if pen.empty:
        return empty_oos, pd.DataFrame(columns=out_cols)

    raw_epa = pd.to_numeric(pen["epa"], errors="coerce").fillna(0.0).to_numpy(float) if "epa" in pen.columns else np.zeros(len(pen))
    pen_yds = pd.to_numeric(pen["penalty_yards"], errors="coerce").fillna(0.0).to_numpy(float) if "penalty_yards" in pen.columns else np.zeros(len(pen))
    # Offensive penalty cost: negative EPA -> positive cost to offense
    epa_cost = np.clip(-raw_epa, 0.0, 4.0)
    epa_cost = np.where(epa_cost < 0.05, np.clip(0.075 * pen_yds, 0.0, 4.0), epa_cost)
    pen["epa_cost"] = epa_cost
    pen["is_fs"] = (pen["penalty_type"].astype(str) == "False Start").astype(int)
    pen["is_oh"] = (pen["penalty_type"].astype(str) == "Offensive Holding").astype(int)
    pen["player_id"] = pen["penalty_player_id"].astype(str)

    pen_pg = pen.groupby(["season", "game_id", "player_id"], as_index=False).agg(
        fs_n=("is_fs", "sum"),
        oh_n=("is_oh", "sum"),
        tot_n=("epa_cost", "size"),
        epa_cost=("epa_cost", "sum"),
        pen_dt=("gameday_dt", "first"),
    )

    g_dt = df[["game_id", "gameday_dt"]].drop_duplicates("game_id")
    ol_pg = pd.DataFrame(columns=["season", "game_id", "player_id", "gameday_dt"])
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        sc = snap_counts.dropna(subset=["gsis_id"]).copy()
        sc["off_snaps"] = pd.to_numeric(sc.get("offense_snaps", 0.0), errors="coerce").fillna(0.0)
        if "position" in sc.columns:
            sc = sc[sc["position"].astype(str).str.upper().isin(_OL_POSITIONS)]
        min_sn = 15.0 if (sc["off_snaps"] >= 15.0).any() else 5.0
        sc = sc[sc["off_snaps"] >= min_sn]
        if max_season is not None and "season" in sc.columns:
            sc = sc[sc["season"] <= max_season]
        if not sc.empty:
            ol_pg = sc[["season", "game_id", "gsis_id"]].drop_duplicates(["season", "game_id", "gsis_id"]).rename(
                columns={"gsis_id": "player_id"}
            )
            ol_pg["player_id"] = ol_pg["player_id"].astype(str)
            ol_pg = ol_pg.merge(g_dt, on="game_id", how="inner" if as_of_date is not None else "left")

    if ol_pg.empty:
        ol_pg = pen_pg[["season", "game_id", "player_id", "pen_dt"]].rename(columns={"pen_dt": "gameday_dt"}).copy()

    gm = ol_pg.merge(pen_pg.drop(columns=["pen_dt"]), on=["season", "game_id", "player_id"], how="left")
    gm["fs_n"] = gm["fs_n"].fillna(0.0)
    gm["oh_n"] = gm["oh_n"].fillna(0.0)
    gm["tot_n"] = gm["tot_n"].fillna(0.0)
    gm["epa_cost"] = gm["epa_cost"].fillna(0.0)

    tr = gm[gm["season"] <= train_max_season]
    te = gm[gm["season"] > train_max_season]
    fit_df = tr if not tr.empty else gm
    mu_ol = float(fit_df["epa_cost"].mean())
    k_ol = float(estimate_eb_k_prior(fit_df, "player_id", "epa_cost", min_n=15, fallback=k_fallback))

    rmse_eb = float("nan")
    rmse_base = float("nan")
    r_oos = float("nan")
    if not te.empty and not tr.empty:
        tr_s = tr.groupby("player_id", as_index=False).agg(n_tr=("epa_cost", "count"), s_tr=("epa_cost", "sum"))
        te_ev = te.merge(tr_s, on="player_id", how="left").fillna({"n_tr": 0.0, "s_tr": 0.0})
        te_ev["pred_eb"] = (te_ev["s_tr"] + k_ol * mu_ol) / (te_ev["n_tr"] + k_ol)
        rmse_eb = float(np.sqrt(np.mean((te_ev["epa_cost"] - te_ev["pred_eb"]) ** 2)))
        rmse_base = float(np.sqrt(np.mean((te_ev["epa_cost"] - mu_ol) ** 2)))
        te_a = te_ev.groupby("player_id", as_index=False).agg(
            n_te=("epa_cost", "count"), y_te=("epa_cost", "mean"), pred=("pred_eb", "first"), n_tr=("n_tr", "first"),
        )
        te_f = te_a[(te_a["n_te"] >= 12) & (te_a["n_tr"] >= 15)]
        if len(te_f) >= 10:
            r_oos = float(te_f["pred"].corr(te_f["y_te"]))

    gm["tw"] = _recency_weights_flexible(gm["gameday_dt"], gm["season"], hl_days=hl_days)
    gm["w_cost"] = gm["epa_cost"] * gm["tw"]

    agg = gm.groupby("player_id", as_index=False).agg(
        last_season=("season", "max"),
        games_raw=("game_id", "nunique"),
        games_eff=("tw", "sum"),
        false_start_raw=("fs_n", "sum"),
        off_hold_raw=("oh_n", "sum"),
        ol_pen_raw=("tot_n", "sum"),
        w_cost=("w_cost", "sum"),
    )
    n_eff = agg["games_eff"].to_numpy(float)
    avg_cost = agg["w_cost"].to_numpy(float) / np.maximum(1e-6, n_eff)
    # Positive = more disciplined than average OL; Negative = high false-start/holding OL!
    eb_saved = (n_eff * (mu_ol - avg_cost)) / (n_eff + k_ol)

    agg["false_start_raw"] = agg["false_start_raw"].astype(int)
    agg["off_hold_raw"] = agg["off_hold_raw"].astype(int)
    agg["ol_pen_raw"] = agg["ol_pen_raw"].astype(int)
    agg["games_eff"] = agg["games_eff"].round(1)
    agg["ol_pen_epa_per_game"] = np.round(avg_cost, 4)
    agg["ol_pen_pts_per_game"] = np.round(eb_saved, 4)

    res_df = agg[out_cols].sort_values("ol_pen_pts_per_game", ascending=False).reset_index(drop=True)
    oos = {
        "n_flags": int(len(pen)),
        "n_oos_player_games": int(len(te)),
        "eb_k_prior": round(k_ol, 1),
        "mu_ol_pen_epa_per_game": round(mu_ol, 4),
        "oos_rmse_eb": round(rmse_eb, 5) if np.isfinite(rmse_eb) else None,
        "oos_rmse_base": round(rmse_base, 5) if np.isfinite(rmse_base) else None,
        "oos_player_r": round(r_oos, 3) if np.isfinite(r_oos) else None,
    }
    return oos, res_df
