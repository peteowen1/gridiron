"""10,000-Simulation Vectorized NFL Regular Season & 14-Team Playoff Monte Carlo Simulator.

Uses market-free Match Model v6/v7 predictions (``pred_margin``, ``margin_sigma``, ``t_df=18``)
and locks all completed results automatically. Resolves all 8 NFL Divisions, Wildcard seeds
(#5-#7 per conference), and the exact 14-team NFL Playoff Bracket (Wildcard -> Divisional ->
Conference Championship -> neutral-site Super Bowl) with exact probability invariants:
  - ``sum(super_bowl_prob) == 1.0``
  - ``sum(afc_champ_prob) == 1.0`` and ``sum(nfc_champ_prob) == 1.0``
  - ``sum(div_win_prob) == 1.0`` within each of the 8 divisions
  - ``sum(make_playoffs_prob) == 14.0``
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TEAM_MAP: dict[str, str] = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

NFL_DIVISIONS: dict[str, tuple[str, str]] = {
    # AFC East
    "BUF": ("AFC", "AFC East"), "MIA": ("AFC", "AFC East"), "NE": ("AFC", "AFC East"), "NYJ": ("AFC", "AFC East"),
    # AFC North
    "BAL": ("AFC", "AFC North"), "CIN": ("AFC", "AFC North"), "CLE": ("AFC", "AFC North"), "PIT": ("AFC", "AFC North"),
    # AFC South
    "HOU": ("AFC", "AFC South"), "IND": ("AFC", "AFC South"), "JAX": ("AFC", "AFC South"), "TEN": ("AFC", "AFC South"),
    # AFC West
    "DEN": ("AFC", "AFC West"), "KC": ("AFC", "AFC West"), "LAC": ("AFC", "AFC West"), "LV": ("AFC", "AFC West"),
    # NFC East
    "DAL": ("NFC", "NFC East"), "NYG": ("NFC", "NFC East"), "PHI": ("NFC", "NFC East"), "WAS": ("NFC", "NFC East"),
    # NFC North
    "CHI": ("NFC", "NFC North"), "DET": ("NFC", "NFC North"), "GB": ("NFC", "NFC North"), "MIN": ("NFC", "NFC North"),
    # NFC South
    "ATL": ("NFC", "NFC South"), "CAR": ("NFC", "NFC South"), "NO": ("NFC", "NFC South"), "TB": ("NFC", "NFC South"),
    # NFC West
    "ARI": ("NFC", "NFC West"), "LA": ("NFC", "NFC West"), "SEA": ("NFC", "NFC West"), "SF": ("NFC", "NFC West"),
}


def simulate_nfl_season_and_playoffs(
    season_games: pd.DataFrame,
    team_ratings: dict[str, float],
    *,
    team_rating_sd: dict[str, float] | None = None,
    default_rating_sd: float = 1.6,
    hfa_pts: float = 1.9,
    playoff_hfa_pts: float = 2.4,
    div_bye_pts: float = 1.0,
    game_sigma: float = 13.4,
    t_df: float = 18.0,
    n_sims: int = 10_000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Run ``n_sims`` vectorized simulations of remaining regular season + full 14-team NFL Playoffs.

    Parameters
    ----------
    season_games : DataFrame
        Regular-season schedule for one NFL season (completed games have non-null ``home_score``/``away_score``;
        upcoming games optionally carry ``pred_margin`` & ``margin_sigma`` from Match Model v6/v7).
    team_ratings : dict[str, float]
        Latest market-free team strength ratings (points above average) used for playoff matchups
        and any unplayed game missing an explicit ``pred_margin``.
    """
    rng = np.random.default_rng(seed)
    teams = sorted(NFL_DIVISIONS.keys())
    t2i = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)

    reg = season_games.copy()
    if "game_type" in reg.columns:
        reg = reg[reg["game_type"].astype(str).str.upper() == "REG"].copy()
    reg["h_c"] = reg["home_team"].astype(str).replace(TEAM_MAP)
    reg["a_c"] = reg["away_team"].astype(str).replace(TEAM_MAP)
    reg = reg[reg["h_c"].isin(t2i) & reg["a_c"].isin(t2i)].copy()

    rating_arr = np.array([float(team_ratings.get(t, 0.0)) for t in teams], dtype=np.float64)
    sd_map = team_rating_sd or {}
    rating_sd_arr = np.array(
        [float(np.clip(sd_map.get(t, default_rating_sd), 0.0, 4.5)) for t in teams],
        dtype=np.float64,
    )
    # Trial-level 2D team strength matrix (n_sims, n_t) preserving epistemic uncertainty across
    # remaining regular-season games AND all 4 rounds of the 14-team NFL Playoff bracket!
    rating_sim = rating_arr[None, :] + rng.normal(0.0, rating_sd_arr[None, :], size=(n_sims, n_t))

    # Accumulate locked completed regular-season stats
    base_wins = np.zeros(n_t, dtype=np.float64)
    base_div_wins = np.zeros(n_t, dtype=np.float64)
    base_conf_wins = np.zeros(n_t, dtype=np.float64)
    base_pd = np.zeros(n_t, dtype=np.float64)

    rem_games: list[tuple[int, int, float, float, bool, bool]] = []
    for r in reg.itertuples(index=False):
        hi, ai = t2i[str(r.h_c)], t2i[str(r.a_c)]
        same_div = NFL_DIVISIONS[str(r.h_c)][1] == NFL_DIVISIONS[str(r.a_c)][1]
        same_conf = NFL_DIVISIONS[str(r.h_c)][0] == NFL_DIVISIONS[str(r.a_c)][0]
        if pd.notna(r.home_score) and pd.notna(r.away_score):
            mgn = float(r.home_score) - float(r.away_score)
            base_pd[hi] += mgn
            base_pd[ai] -= mgn
            hw = 1.0 if mgn > 0 else (0.5 if mgn == 0 else 0.0)
            aw = 1.0 - hw
            base_wins[hi] += hw
            base_wins[ai] += aw
            if same_div:
                base_div_wins[hi] += hw
                base_div_wins[ai] += aw
            if same_conf:
                base_conf_wins[hi] += hw
                base_conf_wins[ai] += aw
        else:
            pm = float(r.pred_margin) if (hasattr(r, "pred_margin") and pd.notna(r.pred_margin)) else (rating_arr[hi] - rating_arr[ai] + hfa_pts)
            ps = float(r.margin_sigma) if (hasattr(r, "margin_sigma") and pd.notna(r.margin_sigma)) else game_sigma
            rem_games.append((hi, ai, pm, ps, same_div, same_conf))

    # Simulate all remaining regular-season games in one vectorized pass: shape (n_sims, n_t)
    wins = np.broadcast_to(base_wins, (n_sims, n_t)).copy()
    div_wins = np.broadcast_to(base_div_wins, (n_sims, n_t)).copy()
    conf_wins = np.broadcast_to(base_conf_wins, (n_sims, n_t)).copy()
    pt_diff = np.broadcast_to(base_pd, (n_sims, n_t)).copy()

    t_scale = np.sqrt((t_df - 2.0) / t_df)
    for hi, ai, pm, ps, same_div, same_conf in rem_games:
        # Couple regular-season simulation draws to trial-level latent team strength deviation
        trial_shift = (rating_sim[:, hi] - rating_arr[hi]) - (rating_sim[:, ai] - rating_arr[ai])
        # Avoid double-counting epistemic SD already inside margin_sigma
        ep_var = rating_sd_arr[hi] ** 2 + rating_sd_arr[ai] ** 2
        al_ps = float(np.sqrt(max(64.0, ps * ps - ep_var)))
        m_draw = pm + trial_shift + al_ps * t_scale * rng.standard_t(t_df, size=n_sims)
        h_win = (m_draw > 0.0).astype(np.float64)
        a_win = 1.0 - h_win
        wins[:, hi] += h_win
        wins[:, ai] += a_win
        pt_diff[:, hi] += m_draw
        pt_diff[:, ai] -= m_draw
        if same_div:
            div_wins[:, hi] += h_win
            div_wins[:, ai] += a_win
        if same_conf:
            conf_wins[:, hi] += h_win
            conf_wins[:, ai] += a_win

    # Composite NFL tiebreaker key: Wins > Div/Conf wins > Point Diff > tiny random jitter
    # Separate division key (uses div_wins) vs conference/wildcard key (uses conf_wins)
    jitter = rng.uniform(0.0, 1e-6, size=(n_sims, n_t))
    div_key = wins * 1e5 + div_wins * 1e3 + conf_wins * 100.0 + np.clip(pt_diff, -400.0, 400.0) * 0.1 + jitter
    conf_key = wins * 1e5 + conf_wins * 1e3 + np.clip(pt_diff, -400.0, 400.0) * 0.1 + jitter

    div_win_cnt = np.zeros(n_t, dtype=np.float64)
    seed1_cnt = np.zeros(n_t, dtype=np.float64)
    playoff_cnt = np.zeros(n_t, dtype=np.float64)
    div_rd_cnt = np.zeros(n_t, dtype=np.float64)
    conf_champ_cnt = np.zeros(n_t, dtype=np.float64)
    sb_cnt = np.zeros(n_t, dtype=np.float64)

    # Pre-index teams per conference & division
    conf_divs: dict[str, list[list[int]]] = {"AFC": [], "NFC": []}
    for conf in ("AFC", "NFC"):
        dnames = sorted({d for c, d in NFL_DIVISIONS.values() if c == conf})
        for dn in dnames:
            conf_divs[conf].append([t2i[t] for t, (_, d) in NFL_DIVISIONS.items() if d == dn])

    sim_idx = np.arange(n_sims)

    def _sim_playoff_game(
        home_ids: np.ndarray,
        away_ids: np.ndarray,
        *,
        neutral: bool = False,
        extra_home_pts: float = 0.0,
    ) -> np.ndarray:
        hfa = 0.0 if neutral else (playoff_hfa_pts + extra_home_pts)
        diff = rating_sim[sim_idx, home_ids] - rating_sim[sim_idx, away_ids] + hfa
        ep_var = rating_sd_arr[home_ids] ** 2 + rating_sd_arr[away_ids] ** 2
        al_sd = np.sqrt(np.maximum(64.0, game_sigma * game_sigma - ep_var))
        draw = diff + al_sd * t_scale * rng.standard_t(t_df, size=len(home_ids))
        return np.where(draw > 0.0, home_ids, away_ids)

    conf_winners: dict[str, np.ndarray] = {}

    for conf in ("AFC", "NFC"):
        # 1) 4 Division winners
        d_winners = np.empty((n_sims, 4), dtype=np.int32)
        all_conf_teams = []
        for di, d_members in enumerate(conf_divs[conf]):
            all_conf_teams.extend(d_members)
            sub_k = div_key[:, d_members]
            best_pos = np.argmax(sub_k, axis=1)
            w_arr = np.asarray(d_members, dtype=np.int32)[best_pos]
            d_winners[:, di] = w_arr
            np.add.at(div_win_cnt, w_arr, 1.0)

        # Rank 4 division winners -> Seeds #1..#4
        dw_scores = conf_key[sim_idx[:, None], d_winners]
        dw_order = np.argsort(-dw_scores, axis=1)
        seeds_1_4 = d_winners[sim_idx[:, None], dw_order]

        # 2) Top 3 remaining teams in conference -> Wildcard Seeds #5..#7
        c_teams = np.asarray(all_conf_teams, dtype=np.int32)
        c_scores = conf_key[:, c_teams].copy()
        # Mask out the 4 division winners
        for di in range(4):
            is_dw = c_teams[None, :] == d_winners[:, di : di + 1]
            c_scores[is_dw] = -1e12
        wc_order = np.argsort(-c_scores, axis=1)[:, :3]
        seeds_5_7 = c_teams[wc_order]

        seeds = np.concatenate([seeds_1_4, seeds_5_7], axis=1)  # (n_sims, 7)
        np.add.at(seed1_cnt, seeds[:, 0], 1.0)
        for s_col in range(7):
            np.add.at(playoff_cnt, seeds[:, s_col], 1.0)

        # 3) Wildcard Round: #2 vs #7, #3 vs #6, #4 vs #5 (higher seed hosts)
        w27 = _sim_playoff_game(seeds[:, 1], seeds[:, 6])
        w36 = _sim_playoff_game(seeds[:, 2], seeds[:, 5])
        w45 = _sim_playoff_game(seeds[:, 3], seeds[:, 4])

        # Seed rank of each WC winner (1-indexed seed: 2..7) for NFL re-seeding!
        r27 = np.where(w27 == seeds[:, 1], 2, 7)
        r36 = np.where(w36 == seeds[:, 2], 3, 6)
        r45 = np.where(w45 == seeds[:, 3], 4, 5)
        wc_teams = np.stack([w27, w36, w45], axis=1)
        wc_ranks = np.stack([r27, r36, r45], axis=1)
        reseed_ord = np.argsort(wc_ranks, axis=1)  # ascending seed rank: [best, mid, worst]
        wc_sorted = wc_teams[sim_idx[:, None], reseed_ord]

        # Divisional Round: #1 hosts lowest remaining (with empirical first-round bye rest edge),
        # best WC winner hosts mid WC winner
        for arr in (seeds[:, 0], wc_sorted[:, 0], wc_sorted[:, 1], wc_sorted[:, 2]):
            np.add.at(div_rd_cnt, arr, 1.0)
        div1 = _sim_playoff_game(seeds[:, 0], wc_sorted[:, 2], extra_home_pts=div_bye_pts)
        div2 = _sim_playoff_game(wc_sorted[:, 0], wc_sorted[:, 1])

        # Conference Championship: higher seed hosts (if #1 won div1, #1 hosts; else div2's winner had better seed unless upset)
        div1_rank = np.where(div1 == seeds[:, 0], 1, wc_ranks[sim_idx, reseed_ord[:, 2]])
        div2_rank = np.where(div2 == wc_sorted[:, 0], wc_ranks[sim_idx, reseed_ord[:, 0]], wc_ranks[sim_idx, reseed_ord[:, 1]])
        cc_home = np.where(div1_rank < div2_rank, div1, div2)
        cc_away = np.where(div1_rank < div2_rank, div2, div1)
        cc_win = _sim_playoff_game(cc_home, cc_away)
        np.add.at(conf_champ_cnt, cc_win, 1.0)
        conf_winners[conf] = cc_win

    # 4) Neutral-site Super Bowl
    sb_win = _sim_playoff_game(conf_winners["AFC"], conf_winners["NFC"], neutral=True)
    np.add.at(sb_cnt, sb_win, 1.0)

    out_rows = []
    for i, t in enumerate(teams):
        conf, div = NFL_DIVISIONS[t]
        out_rows.append({
            "team": t,
            "conference": conf,
            "division": div,
            "team_rating": round(float(rating_arr[i]), 2),
            "locked_wins": round(float(base_wins[i]), 1),
            "exp_wins": round(float(wins[:, i].mean()), 2),
            "make_playoffs_pct": round(100.0 * float(playoff_cnt[i] / n_sims), 1),
            "win_div_pct": round(100.0 * float(div_win_cnt[i] / n_sims), 1),
            "seed1_pct": round(100.0 * float(seed1_cnt[i] / n_sims), 1),
            "div_round_pct": round(100.0 * float(div_rd_cnt[i] / n_sims), 1),
            "win_conf_pct": round(100.0 * float(conf_champ_cnt[i] / n_sims), 1),
            "win_sb_pct": round(100.0 * float(sb_cnt[i] / n_sims), 1),
            "fair_sb_odds": round(float(n_sims / max(0.5, sb_cnt[i])), 1) if sb_cnt[i] >= 1.0 else 999.0,
        })

    return pd.DataFrame(out_rows).sort_values(["win_sb_pct", "win_conf_pct", "exp_wins"], ascending=False).reset_index(drop=True)
