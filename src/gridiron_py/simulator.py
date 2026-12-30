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

import math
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

    # Accumulate locked completed regular-season stats + exact schedule/H2H matrices
    base_wins = np.zeros(n_t, dtype=np.float64)
    base_div_wins = np.zeros(n_t, dtype=np.float64)
    base_conf_wins = np.zeros(n_t, dtype=np.float64)
    base_pd = np.zeros(n_t, dtype=np.float64)
    games_played = np.zeros(n_t, dtype=np.float64)
    div_games = np.zeros(n_t, dtype=np.float64)
    conf_games = np.zeros(n_t, dtype=np.float64)
    sched_cnt = np.zeros((n_t, n_t), dtype=np.int16)
    base_h2h_half = np.zeros((n_t, n_t), dtype=np.int16)  # 2 per win, 1 per tie

    team_div_id = np.array([NFL_DIVISIONS[t][1] for t in teams], dtype=object)

    rem_games: list[tuple[int, int, float, float, bool, bool]] = []
    for r in reg.itertuples(index=False):
        hi, ai = t2i[str(r.h_c)], t2i[str(r.a_c)]
        same_div = NFL_DIVISIONS[str(r.h_c)][1] == NFL_DIVISIONS[str(r.a_c)][1]
        same_conf = NFL_DIVISIONS[str(r.h_c)][0] == NFL_DIVISIONS[str(r.a_c)][0]
        games_played[hi] += 1.0
        games_played[ai] += 1.0
        sched_cnt[hi, ai] += 1
        sched_cnt[ai, hi] += 1
        if same_div:
            div_games[hi] += 1.0
            div_games[ai] += 1.0
        if same_conf:
            conf_games[hi] += 1.0
            conf_games[ai] += 1.0
        if pd.notna(r.home_score) and pd.notna(r.away_score):
            mgn = float(r.home_score) - float(r.away_score)
            base_pd[hi] += mgn
            base_pd[ai] -= mgn
            hw = 1.0 if mgn > 0 else (0.5 if mgn == 0 else 0.0)
            aw = 1.0 - hw
            base_wins[hi] += hw
            base_wins[ai] += aw
            base_h2h_half[hi, ai] += int(round(2.0 * hw))
            base_h2h_half[ai, hi] += int(round(2.0 * aw))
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
    h2h_half = np.broadcast_to(base_h2h_half[None, :, :], (n_sims, n_t, n_t)).copy()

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
        h_half = (2 * (m_draw > 0.0)).astype(np.int16)
        h2h_half[:, hi, ai] += h_half
        h2h_half[:, ai, hi] += (2 - h_half)
        if same_div:
            div_wins[:, hi] += h_win
            div_wins[:, ai] += a_win
        if same_conf:
            conf_wins[:, hi] += h_win
            conf_wins[:, ai] += a_win

    # Exact NFL win percentages + Strength of Victory (SOV) + Strength of Schedule (SOS)
    win_pct = wins / np.maximum(1.0, games_played)[None, :]
    div_pct = div_wins / np.maximum(1.0, div_games)[None, :]
    conf_pct = conf_wins / np.maximum(1.0, conf_games)[None, :]
    beaten_cnt = (h2h_half // 2).astype(np.float32)  # exact integer victories (ties excluded per NFL SOV rule)
    sov_num = np.einsum("sij,sj->si", beaten_cnt, wins.astype(np.float32))
    sov_den = np.einsum("sij,j->si", beaten_cnt, games_played.astype(np.float32))
    sov = (sov_num / np.maximum(1.0, sov_den)).astype(np.float64)
    sched_f = sched_cnt.astype(np.float64)
    sos_den = np.maximum(1.0, (sched_f * games_played[None, :]).sum(axis=1))
    sos = (wins @ sched_f.T) / sos_den[None, :]
    jitter = rng.uniform(0.0, 1e-8, size=(n_sims, n_t))

    # Cache common opponents per sorted tuple of tied teams (constant across all n_sims)
    _comm_cache: dict[tuple[int, ...], tuple[int, ...]] = {}

    def _common_opps(grp: tuple[int, ...]) -> tuple[int, ...]:
        res = _comm_cache.get(grp)
        if res is not None:
            return res
        g_set = set(grp)
        comm = tuple(
            o for o in range(n_t)
            if o not in g_set and all(sched_cnt[t, o] > 0 for t in grp)
        )
        _comm_cache[grp] = comm
        return comm

    def _filter_max(cand: list[int], vals: list[float], tol: float = 1e-12) -> list[int]:
        mx = max(vals)
        return [c for c, v in zip(cand, vals) if v >= mx - tol]

    def _break_division_tie(s: int, tied: list[int]) -> int:
        """Exact official NFL Division Tiebreaker (H2H -> Div -> Common -> Conf -> SOV -> SOS -> PD)."""
        cur = list(tied)
        while len(cur) > 1:
            n_cur = len(cur)
            # Rule 1: Head-to-head win% among tied clubs
            h2h_g = [int(sum(sched_cnt[t, o] for o in cur if o != t)) for t in cur]
            if all(g > 0 for g in h2h_g):
                h2h_p = [
                    0.5 * float(sum(int(h2h_half[s, t, o]) for o in cur if o != t)) / g
                    for t, g in zip(cur, h2h_g)
                ]
                nxt = _filter_max(cur, h2h_p)
                if len(nxt) < n_cur:
                    cur = nxt
                    continue
            # Rule 2: Division win%
            nxt = _filter_max(cur, [float(div_pct[s, t]) for t in cur])
            if len(nxt) < n_cur:
                cur = nxt
                continue
            # Rule 3: Common games win%
            comm = _common_opps(tuple(sorted(cur)))
            if comm:
                cg = [int(sum(sched_cnt[t, o] for o in comm)) for t in cur]
                if all(g > 0 for g in cg):
                    cp = [
                        0.5 * float(sum(int(h2h_half[s, t, o]) for o in comm)) / g
                        for t, g in zip(cur, cg)
                    ]
                    nxt = _filter_max(cur, cp)
                    if len(nxt) < n_cur:
                        cur = nxt
                        continue
            # Rule 4: Conference win%
            nxt = _filter_max(cur, [float(conf_pct[s, t]) for t in cur])
            if len(nxt) < n_cur:
                cur = nxt
                continue
            # Rule 5: Strength of Victory (SOV)
            nxt = _filter_max(cur, [float(sov[s, t]) for t in cur])
            if len(nxt) < n_cur:
                cur = nxt
                continue
            # Rule 6: Strength of Schedule (SOS)
            nxt = _filter_max(cur, [float(sos[s, t]) for t in cur])
            if len(nxt) < n_cur:
                cur = nxt
                continue
            # Rule 7: Point Differential + tiny jitter
            return max(cur, key=lambda t: float(pt_diff[s, t]) + float(jitter[s, t]))
        return cur[0]

    def _break_interdiv_tie(s: int, tied: list[int], *, apply_div_first: bool) -> int:
        """Exact official NFL Wildcard/Seeding Tiebreaker (Div-collapse -> H2H/Sweep -> Conf -> Common>=4 -> SOV -> SOS -> PD)."""
        cur = list(tied)
        while len(cur) > 1:
            # Wildcard pre-step: if 2+ clubs from same division are tied, keep only top club per division
            if apply_div_first:
                by_div: dict[Any, list[int]] = {}
                for t in cur:
                    by_div.setdefault(team_div_id[t], []).append(t)
                if any(len(v) > 1 for v in by_div.values()):
                    cur = [_break_division_tie(s, v) if len(v) > 1 else v[0] for v in by_div.values()]
                    if len(cur) == 1:
                        return cur[0]
            n_cur = len(cur)
            # Rule 1: Head-to-head (exact for 2 clubs; sweep-win or sweep-loss for 3+ clubs)
            if n_cur == 2:
                a, b = cur[0], cur[1]
                if sched_cnt[a, b] > 0:
                    ha, hb = int(h2h_half[s, a, b]), int(h2h_half[s, b, a])
                    if ha != hb:
                        return a if ha > hb else b
            else:
                # 3+ team H2H sweep: applies if one club defeated all others (wins) or lost to all others (eliminated)
                all_played = all(sched_cnt[a, b] > 0 for i_a, a in enumerate(cur) for b in cur[i_a + 1 :])
                if all_played:
                    swept_win = [
                        t for t in cur
                        if all(int(h2h_half[s, t, o]) == 2 * int(sched_cnt[t, o]) for o in cur if o != t)
                    ]
                    if len(swept_win) == 1:
                        return swept_win[0]
                    swept_loss = {
                        t for t in cur
                        if all(int(h2h_half[s, t, o]) == 0 for o in cur if o != t)
                    }
                    if swept_loss and len(swept_loss) < n_cur:
                        cur = [t for t in cur if t not in swept_loss]
                        continue
            # Rule 2: Conference win%
            nxt = _filter_max(cur, [float(conf_pct[s, t]) for t in cur])
            if len(nxt) < n_cur:
                cur = nxt
                continue
            # Rule 3: Common games win% (minimum 4 games required per NFL Wildcard rule)
            comm = _common_opps(tuple(sorted(cur)))
            if comm:
                cg = [int(sum(sched_cnt[t, o] for o in comm)) for t in cur]
                if min(cg) >= 4:
                    cp = [
                        0.5 * float(sum(int(h2h_half[s, t, o]) for o in comm)) / g
                        for t, g in zip(cur, cg)
                    ]
                    nxt = _filter_max(cur, cp)
                    if len(nxt) < n_cur:
                        cur = nxt
                        continue
            # Rule 4: Strength of Victory (SOV)
            nxt = _filter_max(cur, [float(sov[s, t]) for t in cur])
            if len(nxt) < n_cur:
                cur = nxt
                continue
            # Rule 5: Strength of Schedule (SOS)
            nxt = _filter_max(cur, [float(sos[s, t]) for t in cur])
            if len(nxt) < n_cur:
                cur = nxt
                continue
            # Rule 6: Point Differential + tiny jitter
            return max(cur, key=lambda t: float(pt_diff[s, t]) + float(jitter[s, t]))
        return cur[0]

    def _pick_top_k_seeds(s: int, pool: list[int], k: int, *, apply_div_first: bool) -> list[int]:
        rem = list(pool)
        out: list[int] = []
        for _ in range(k):
            best_wp = max(float(win_pct[s, t]) for t in rem)
            tied = [t for t in rem if float(win_pct[s, t]) >= best_wp - 1e-12]
            winner = tied[0] if len(tied) == 1 else _break_interdiv_tie(s, tied, apply_div_first=apply_div_first)
            out.append(winner)
            rem.remove(winner)
        return out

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
        # 1) 4 Division winners (vectorized fast-path + exact NFL tiebreaker on tied trials)
        d_winners = np.empty((n_sims, 4), dtype=np.int32)
        all_conf_teams: list[int] = []
        for di, d_members in enumerate(conf_divs[conf]):
            all_conf_teams.extend(d_members)
            dm_arr = np.asarray(d_members, dtype=np.int32)
            sub_wp = win_pct[:, d_members]
            max_wp = sub_wp.max(axis=1, keepdims=True)
            is_top = sub_wp >= (max_wp - 1e-12)
            n_top = is_top.sum(axis=1)
            w_arr = dm_arr[np.argmax(sub_wp, axis=1)].copy()
            tied_trials = np.where(n_top > 1)[0]
            for s in tied_trials:
                tied_m = [d_members[j] for j in range(len(d_members)) if is_top[s, j]]
                w_arr[s] = _break_division_tie(int(s), tied_m)
            d_winners[:, di] = w_arr
            np.add.at(div_win_cnt, w_arr, 1.0)

        # Rank 4 division winners -> Seeds #1..#4 (exact NFL tiebreaker whenever any 2 tie on win_pct)
        dw_wp = win_pct[sim_idx[:, None], d_winners]
        dw_order = np.argsort(-dw_wp, axis=1)
        seeds_1_4 = d_winners[sim_idx[:, None], dw_order]
        dw_wp_sorted = dw_wp[sim_idx[:, None], dw_order]
        dw_has_tie = np.any(np.abs(np.diff(dw_wp_sorted, axis=1)) < 1e-12, axis=1)
        for s in np.where(dw_has_tie)[0]:
            seeds_1_4[s] = _pick_top_k_seeds(int(s), d_winners[s].tolist(), 4, apply_div_first=False)

        # 2) Top 3 remaining teams in conference -> Wildcard Seeds #5..#7 (exact NFL wildcard tiebreaker)
        c_teams = np.asarray(all_conf_teams, dtype=np.int32)
        c_wp = win_pct[:, c_teams].copy()
        for di in range(4):
            is_dw = c_teams[None, :] == d_winners[:, di : di + 1]
            c_wp[is_dw] = -1.0
        wc_ord_all = np.argsort(-c_wp, axis=1)
        seeds_5_7 = c_teams[wc_ord_all[:, :3]]
        wc_wp_top4 = c_wp[sim_idx[:, None], wc_ord_all[:, :4]]
        # Need exact tiebreak if any tie within top 3 OR between 3rd and 4th wildcard contender
        wc_has_tie = np.any(np.abs(np.diff(wc_wp_top4, axis=1)) < 1e-12, axis=1)
        for s in np.where(wc_has_tie)[0]:
            dw_set = set(d_winners[s].tolist())
            rem_conf = [t for t in all_conf_teams if t not in dw_set]
            seeds_5_7[s] = _pick_top_k_seeds(int(s), rem_conf, 3, apply_div_first=True)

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


def build_causal_season_team_ratings(
    games: pd.DataFrame,
    mdf_all: pd.DataFrame,
    ridge_ratings: pd.DataFrame,
    match_model: Any,
    *,
    target_season: int,
    asof_week: int | None = None,
    player_week: pd.DataFrame | None = None,
    bu_w_max: float = 0.40,
    bu_w_mid: float = 5.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Build strictly causal Match-v7 neutral team ratings & epistemic SDs for any season stage.

    Unifies Preseason (Week 1), Early Season (Weeks 1-6), Mid/Late Season, and Playoff entry:
      1. Top-Down neutral core: ``ridge_mgn_pure_slow + epa_net_slow + epa_net_fast + qb_epa``
         weighted by the fitted Match v7 coefficients (``mgn_coef / mgn_sd``).
      2. Starting-QB hygiene:
         - Preseason / early Weeks 1-2 (< 2 completed starts in ``target_season``): uses each team's
           actual projected Week ``asof_week`` starting QB (``h_qb_epa``/``a_qb_epa``, including
           Draft-Capital Cold-Start Prior & depth-chart QB1 fallback — capturing offseason trades/retirements).
         - In-season Weeks 3+ & Playoffs: uses each team's healthy primary QB in ``target_season``
           (causal two-horizon EWMA strictly ``<= min(asof_week - 1, 17)``) so a 1-week backup injury
           start or Week 18 rest game never poisons multi-week / playoff ratings.
      3. Smooth W1-6 Bottom-Up 22-Man Active Roster ``xRAPM`` Blend: blends Match v7's trained
         Bottom-Up roster rating (``bu_qb + bu_nonqb + qb_epa``) using the exact Match v6/v7
         sigmoid ``wb = bu_w_max / (1 + exp((wk - bu_w_mid)))`` for ``wk <= 8`` (and ``0.0``
         from Week 9 through Playoffs).
    """
    from .match_model import BU_MARGIN_FEATS, MARGIN_FEATS

    reg_s = games[(games["season"] == target_season) & (games["game_type"].astype(str).str.upper() == "REG")]
    if asof_week is None:
        rem = reg_s[reg_s["home_score"].isna()]
        wk_cut = int(rem["week"].min()) if not rem.empty else 19
    else:
        wk_cut = int(asof_week)

    coef_w = {
        f: float(match_model.mgn_coef[i] / max(1e-9, match_model.mgn_sd[i]))
        for i, f in enumerate(MARGIN_FEATS)
    }
    has_bu_model = (
        getattr(match_model, "bu_mgn_coef", None) is not None
        and getattr(match_model, "bu_mgn_sd", None) is not None
    )
    bu_w = (
        {
            f: float(match_model.bu_mgn_coef[i] / max(1e-9, match_model.bu_mgn_sd[i]))
            for i, f in enumerate(BU_MARGIN_FEATS)
        }
        if has_bu_model
        else {}
    )

    # Merge causal Ridge ratings + Match v7 per-team QB & 22-man Bottom-Up roster columns
    rr_cols = [
        "game_id", "h_ridge_mgn_slow", "a_ridge_mgn_slow",
        "h_ridge_epa_off_slow", "h_ridge_epa_def_slow", "a_ridge_epa_off_slow", "a_ridge_epa_def_slow",
        "h_ridge_epa_off_fast", "h_ridge_epa_def_fast", "a_ridge_epa_off_fast", "a_ridge_epa_def_fast",
        "ridge_epistemic_sd",
    ]
    gm = games[["game_id", "season", "week", "gameday", "home_team", "away_team"]].merge(
        ridge_ratings[[c for c in rr_cols if c in ridge_ratings.columns]],
        on="game_id",
        how="inner",
    )
    m_extra = [c for c in ("h_qb_epa", "a_qb_epa", "h_bu_qb", "a_bu_qb", "h_bu_nonqb", "a_bu_nonqb") if c in mdf_all.columns]
    if m_extra:
        gm = gm.merge(mdf_all[["game_id", *m_extra]], on="game_id", how="left")
    gm["gameday_dt"] = pd.to_datetime(gm["gameday"]).dt.normalize()

    def _side_df(prefix: str, tm_col: str) -> pd.DataFrame:
        return pd.DataFrame({
            "gameday_dt": gm["gameday_dt"],
            "game_id": gm["game_id"],
            "season": gm["season"],
            "week": gm["week"],
            "team": gm[tm_col].astype(str).replace(TEAM_MAP),
            "r_slow": gm[f"{prefix}_ridge_mgn_slow"],
            "epa_slow": gm[f"{prefix}_ridge_epa_off_slow"] - gm[f"{prefix}_ridge_epa_def_slow"],
            "epa_fast": gm[f"{prefix}_ridge_epa_off_fast"] - gm[f"{prefix}_ridge_epa_def_fast"],
            "ep_sd": gm["ridge_epistemic_sd"],
            "qb_epa": pd.to_numeric(gm.get(f"{prefix}_qb_epa", 0.0), errors="coerce").fillna(0.0),
            "bu_qb": pd.to_numeric(gm.get(f"{prefix}_bu_qb", 0.0), errors="coerce").fillna(0.0),
            "bu_nq": pd.to_numeric(gm.get(f"{prefix}_bu_nonqb", 0.0), errors="coerce").fillna(0.0),
        })

    t_hist = pd.concat([_side_df("h", "home_team"), _side_df("a", "away_team")], ignore_index=True)
    t_hist = t_hist.sort_values(["gameday_dt", "game_id"])

    # Strictly causal pre-game snapshot: exclude Week 18 clinched-seed rest outcomes when entering playoffs (wk_cut >= 19)
    max_pre_wk = min(wk_cut, 18)
    sub = t_hist[(t_hist["season"] < target_season) | ((t_hist["season"] == target_season) & (t_hist["week"] <= max_pre_wk))]
    if sub.empty:
        sub = t_hist
    latest = sub.groupby("team").tail(1).set_index("team")

    # Healthy season-primary QB EWMA strictly from completed games <= min(wk_cut - 1, 17) (used once wk_cut >= 3)
    qb_prim_by_tm: dict[str, float] = {}
    max_comp_wk = min(wk_cut - 1, 17)
    if wk_cut >= 3 and player_week is not None and not player_week.empty and max_comp_wk >= 1:
        qpw = player_week[
            (player_week["position"] == "QB")
            & (pd.to_numeric(player_week["attempts"], errors="coerce").fillna(0) >= 8)
            & (
                (player_week["season"] < target_season)
                | ((player_week["season"] == target_season) & (player_week["week"] <= max_comp_wk))
            )
        ].copy()
        if not qpw.empty:
            tm_col = "team" if "team" in qpw.columns else "recent_team"
            qpw["tm_c"] = qpw[tm_col].astype(str).replace(TEAM_MAP)
            sacks_s = pd.to_numeric(qpw.get("sacks_suffered", qpw.get("sacks", 0.0)), errors="coerce").fillna(0.0)
            qpw["epa_db"] = pd.to_numeric(qpw["passing_epa"], errors="coerce").fillna(0.0) / np.maximum(
                1.0, pd.to_numeric(qpw["attempts"], errors="coerce").fillna(0.0) + sacks_s
            )
            qpw = qpw.sort_values(["season", "week"])
            qb_ewma: dict[str, float] = {}
            for pid_q, gq in qpw.groupby("player_id"):
                vals = gq["epa_db"].to_numpy(float)
                wf = np.power(0.5, np.arange(len(vals) - 1, -1, -1, dtype=float) / 10.0)
                ws = np.power(0.5, np.arange(len(vals) - 1, -1, -1, dtype=float) / 36.0)
                ef = float((np.sum(wf * vals) + 4.0 * (-0.09)) / (np.sum(wf) + 4.0))
                es = float((np.sum(ws * vals) + 6.0 * (-0.09)) / (np.sum(ws) + 6.0))
                qb_ewma[str(pid_q)] = 0.45 * ef + 0.55 * es
            cur_q = qpw[qpw["season"] == target_season]
            for tm_k, gtm in cur_q.groupby("tm_c"):
                if len(gtm) >= 2:
                    prim_pid = str(gtm["player_id"].value_counts().index[0])
                    qb_prim_by_tm[str(tm_k)] = qb_ewma.get(prim_pid, -0.04)

    # Assemble per-team QB EPA (current projected Week 1-2 QB, or healthy season-primary QB in Weeks 3+)
    qb_eff: dict[str, float] = {}
    for tm, r in latest.iterrows():
        tm_k = str(tm)
        if tm_k in qb_prim_by_tm:
            qb_eff[tm_k] = qb_prim_by_tm[tm_k]
        else:
            qb_eff[tm_k] = float(r["qb_epa"])
    mean_qb = float(np.mean(list(qb_eff.values()))) if qb_eff else 0.0
    mean_bu_qb = float(latest["bu_qb"].mean()) if not latest.empty else 0.0
    mean_bu_nq = float(latest["bu_nq"].mean()) if not latest.empty else 0.0

    # Smooth W1-6 Bottom-Up 22-Man Active Roster sigmoid weight (exact Match v6/v7 schedule; 0.0 from Wk 9+)
    wb_stage = (
        float(bu_w_max / (1.0 + math.exp((float(wk_cut) - bu_w_mid) / 1.0)))
        if (has_bu_model and bu_w_max > 0.0 and wk_cut <= 8)
        else 0.0
    )

    ratings_out: dict[str, float] = {}
    sd_out: dict[str, float] = {}
    for tm, r in latest.iterrows():
        tm_k = str(tm)
        qb_rel = qb_eff.get(tm_k, mean_qb) - mean_qb
        r_td = float(
            coef_w.get("ridge_mgn_pure_slow", 0.0) * float(r["r_slow"])
            + coef_w.get("epa_net_slow", 0.0) * float(r["epa_slow"])
            + coef_w.get("epa_net_fast", 0.0) * float(r["epa_fast"])
            + coef_w.get("qb_epa_diff", 0.0) * qb_rel
        )
        has_bu_tm = (abs(float(r["bu_qb"])) > 1e-9) or (abs(float(r["bu_nq"])) > 1e-9)
        if wb_stage > 0.0 and has_bu_tm:
            r_bu = float(
                bu_w.get("bu_qb_diff", 0.0) * (float(r["bu_qb"]) - mean_bu_qb)
                + bu_w.get("bu_nonqb_diff", 0.0) * (float(r["bu_nq"]) - mean_bu_nq)
                + bu_w.get("qb_epa_diff", 0.0) * qb_rel
            )
            ratings_out[tm_k] = (1.0 - wb_stage) * r_td + wb_stage * r_bu
        else:
            ratings_out[tm_k] = r_td
        sd_out[tm_k] = float(np.clip(float(r["ep_sd"]) / np.sqrt(2.0), 0.9, 3.2)) if pd.notna(r["ep_sd"]) else 1.6

    if ratings_out:
        mu_r = float(np.mean(list(ratings_out.values())))
        ratings_out = {k: v - mu_r for k, v in ratings_out.items()}
    return ratings_out, sd_out
