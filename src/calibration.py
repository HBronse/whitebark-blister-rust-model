"""Weighted binomial loss after six years of spatial simulation."""
from __future__ import annotations
import numpy as np
import model, solver, time
from dataclasses import replace
from scipy.special import expit, logit


def eval_train_nll(
    beta_max_bar: float,
    kappa_R: float,
    p_init_2013: np.ndarray,
    tr_df,
    delta_r1: float,
    sol_template,
) -> dict[str, float]:
    t0 = time.time()
    P_try = replace(model.P, beta_max_bar=float(beta_max_bar), kappa_R=float(kappa_R), eta_R=1.0)
    sol = solver.Solver(params=P_try, Mt=24, mode="hybrid", a_split=40.0, spatial=True)
    sol.k_ffts = sol_template.k_ffts
    st0 = sol.init_from_empirical_field(p_init_2013)
    res = sol.run(st0, years=6, record_monthly_last_k_years=1, record_annual_snapshots=True)
    prev_mat = np.array([sn["prev_i_a20"] for sn in res["annual_snapshots"]], dtype=np.float64)

    p_raw = prev_mat[tr_df["year"].values - 2013, tr_df["pidx"].values]
    p_obs = expit(logit(np.clip(p_raw, 1e-5, 1.0 - 1e-5)) - delta_r1 * tr_df["is_fia"].values)
    p_c = np.clip(p_obs, 1e-6, 1.0 - 1e-6)

    y = tr_df["y"].values
    m = tr_df["m"].values
    w = tr_df["deff_wt"].values
    nll = float(-np.sum(w * (y * np.log(p_c) + (m - y) * np.log(1.0 - p_c))))
    return {
        "beta_max_bar": float(beta_max_bar),
        "kappa_R": float(kappa_R),
        "nll_train": nll,
        "mean_prev_2018": float(prev_mat[-1].mean()),
        "runtime_s": round(time.time() - t0, 2),
    }
