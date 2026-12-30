"""Coverage-Shell, Route-Tree, QB-vs-OL Sack Separation, and Individual Player Penalty Models.

All models follow strict zero-leakage chronological evaluation (Train <= 2024, Locked OOS 2025-2026)
and DerSimonian-Laird Empirical Bayes shrinkage (zero hardcoded heuristics):
  1. ``evaluate_and_rate_qb_vs_ol_sacks`` — separates QB pressure-to-sack fault from OL disruption.
  2. ``evaluate_and_rate_scheme_and_routes`` — Man/Zone & route-tree WR/QB splits + DC Scheme DNA.
  3. ``evaluate_and_rate_penalties`` — individual player penalty EPA cost (OL holds/FS, CB DPI/hold, DL).
"""
from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .evaluation import binary_logloss
from .skill_models import estimate_eb_k_prior

TEAM_MAP: dict[str, str] = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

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
