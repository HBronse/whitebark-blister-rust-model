"""Visit-level likelihood, detection and survey-protocol adjustment."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
ZONES = [
    ("Z1_NW_MT_NID_Maritime", "Z1: NW MT / N ID"),
    ("Z2_W_MT_Bitterroot", "Z2: W MT Bitterroot"),
    ("Z3_CE_MT_DivideEast", "Z3: C/E MT Islands"),
    ("Z4_CS_ID_Salmon_Sawtooth", "Z4: C/S ID Salmon"),
    ("Z5_GYE_Core", "Z5: GYE Federal Core"),
]
ZONE_KEYS = [z[0] for z in ZONES]
ZONE_LABELS = dict(ZONES)


def assign_5zones(lat, lon):
    """Partition [-117.5, -108.5] x [43.0, 49.0] into 5 balanced geo-ecological provinces."""
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    z = np.full(lat.shape, "Z4_CS_ID_Salmon_Sawtooth", dtype=object)
    m1 = lat >= 46.90
    m3 = (~m1) & (lat >= 45.75) & (lon >= -112.70)
    m2 = (~m1) & (~m3) & (lat >= 45.75)
    m5 = (lat < 45.75) & (lon >= -112.40)
    z[m1] = "Z1_NW_MT_NID_Maritime"
    z[m3] = "Z3_CE_MT_DivideEast"
    z[m2] = "Z2_W_MT_Bitterroot"
    z[m5] = "Z5_GYE_Core"
    return z


def cluster_ratio_stats(y_vec, m_vec, min_clusters_floor=4):
    """Cluster-robust binomial proportion, logit estimate, and effective sample size with small-K guard."""
    k = len(y_vec)
    m_tot = float(np.sum(m_vec))
    y_tot = float(np.sum(y_vec))
    if k == 0 or m_tot == 0:
        return dict(k=0, m=0, y=0, p=np.nan, se_p=np.nan, eta=np.nan, var_eta=np.inf, n_eff=0.0)

    p_raw = y_tot / m_tot
    p_reg = np.clip((y_tot + 0.5) / (m_tot + 1.0), 1e-4, 1.0 - 1e-4)

    if k >= 2:
        res = y_vec - p_raw * m_vec
        df_infl = max(1.0, min_clusters_floor / max(1, k - 1)) if k <= min_clusters_floor else 1.0
        var_cl = df_infl * (k / (k - 1.0)) * np.sum(res ** 2) / (m_tot ** 2)
    else:
        var_cl = p_reg * (1.0 - p_reg) / max(1.0, m_tot)

    var_bin = p_reg * (1.0 - p_reg) / max(1.0, m_tot)
    deff_floor = 2.5 if k < 10 else 1.0
    var_p = max(var_cl, deff_floor * var_bin)

    se_p = float(np.sqrt(var_p))
    eta = float(logit(p_reg))
    var_eta = float(var_p / ((p_reg * (1.0 - p_reg)) ** 2))
    n_eff = float(p_reg * (1.0 - p_reg) / var_p)
    return dict(k=k, m=int(m_tot), y=int(y_tot), p=p_raw, p_reg=p_reg, se_p=se_p, eta=eta, var_eta=var_eta, n_eff=n_eff)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def fit_detection_exponent(p_tree_train: np.ndarray, N_train: np.ndarray, y_det_train: np.ndarray) -> float:
    p_clip = np.clip(p_tree_train, 1e-6, 1.0 - 1e-6)
    log1mp = np.log1p(-p_clip)

    def nll(nu_arr: np.ndarray) -> float:
        nu = float(np.clip(nu_arr[0], 0.05, 1.0))
        eff = (N_train ** nu) * log1mp
        m_det = np.clip(-np.expm1(eff), 1e-8, 1.0 - 1e-8)
        return float(-np.sum(y_det_train * np.log(m_det) + (1.0 - y_det_train) * np.log(1.0 - m_det)))

    opt = minimize(nll, np.array([0.80]), bounds=[(0.05, 1.0)], method="L-BFGS-B")
    return float(opt.x[0])


def eval_detection_metrics(
    p_obs: np.ndarray,
    N_trees: np.ndarray,
    y_rust: np.ndarray,
    y_det: np.ndarray,
    nu: float,
) -> tuple[dict[str, float], np.ndarray]:
    p_c = np.clip(p_obs, 1e-6, 1.0 - 1e-6)
    m_det = np.clip(-np.expm1((N_trees ** nu) * np.log1p(-p_c)), 1e-8, 1.0 - 1e-8)
    bs_det = float(np.mean((y_det - m_det) ** 2))
    ll_det = float(np.mean(y_det * np.log(m_det) + (1.0 - y_det) * np.log(1.0 - m_det)))
    auc_det = compute_roc_auc(y_det, m_det)
    obs_p = y_rust / np.maximum(N_trees, 1.0)
    bs_tree = float(np.sum(N_trees * (obs_p - p_c) ** 2) / np.sum(N_trees))
    return {
        "det_brier_score": bs_det,
        "det_roc_auc": auc_det,
        "det_loglik_per_site": ll_det,
        "tree_weighted_brier": bs_tree,
    }, m_det


def initial_component(net, obs_df: pd.DataFrame, delta_r1: float, bandwidth_km: float = 55.0, prior_weight: float = 8.0, *, adjustment=False) -> np.ndarray:
    """Return the prior logit or, with source coordinates, its spatial adjustment."""
    p_lat, p_lon, p_qe = net["patch_lat"], net["patch_lon"], net["patch_qe"]
    p_obs_raw = np.clip((obs_df["y"].values + 0.35) / (obs_df["m"].values + 1.0), 0.01, 0.95)
    eta_obs_cal = logit(p_obs_raw) + delta_r1 * obs_df["is_fia"].values
    wt_obs = obs_df["m"].values * obs_df["deff_wt"].values
    qe_obs = p_qe[obs_df["pidx"].values]
    X_p = np.column_stack([np.ones(len(obs_df)), qe_obs])
    y_p = obs_df["y"].values * obs_df["deff_wt"].values
    m_p = obs_df["m"].values * obs_df["deff_wt"].values
    off_p = -delta_r1 * obs_df["is_fia"].values

    def nll_prior(b):
        eta = X_p @ b + off_p
        return float(-np.sum(y_p * eta - m_p * np.logaddexp(0.0, eta)) + 0.05 * np.sum(b ** 2))

    b_prior = minimize(nll_prior, np.array([-1.5, 1.5]), method="BFGS").x
    p_prior_all = np.where(p_qe > 0.0, expit(b_prior[0] + b_prior[1] * p_qe), 0.0)
    eta_prior = logit(np.clip(p_prior_all, 1e-4, 1.0 - 1e-4))
    if not adjustment:
        return eta_prior
    d_lat_km = (p_lat[:, None] - obs_df["lat"].values[None, :]) * 111.0
    d_lon_km = (p_lon[:, None] - obs_df["lon"].values[None, :]) * 111.0 * np.cos(np.deg2rad(46.0))
    W_ker = np.exp(-0.5 * (d_lat_km ** 2 + d_lon_km ** 2) / (bandwidth_km ** 2)) * wt_obs[None, :]
    return (W_ker @ (eta_obs_cal - eta_prior[obs_df["pidx"].values])) / (W_ker.sum(axis=1) + prior_weight)
