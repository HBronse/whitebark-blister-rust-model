"""Baseline parameters, dispersal kernels, demographic integrals and single-patch thresholds."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import i0 as bessel_i0

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
REF = ROOT / 'reference'
OUT = ROOT / 'output'
LON_MIN, LON_MAX = -117.5, -108.5
LAT_STUDY_MIN, LAT_STUDY_MAX = 43.0, 49.0
LAT_MAX_FULL = 49.5
DLON_RAW = 0.01
CELL_BLOCK = 5
STEP_DEG = CELL_BLOCK * DLON_RAW
REF_LAT_DEG = 46.0
COS_REF_LAT = float(np.cos(np.deg2rad(REF_LAT_DEG)))
DX_KM = STEP_DEG * COS_REF_LAT * 111.0
DY_KM = STEP_DEG * 111.0
PATCH_AREA_KM2 = DX_KM * DY_KM

MIN_SUBALPINE_FRAC = 0.10
QH_PATCH_CUTOFF = 0.10
QZ_REFUGIA_CUTOFF = 0.25


@dataclass(frozen=True)
class Parameters:
    T: float
    tau_m: float
    a_max: float

    mu_0: float
    delta_mu_J: float
    a_mu: float
    gamma_0_bar: float
    s_j: float
    K_max: float
    theta_J: float
    phi_0: float
    a_phi: float
    b_0: float
    C_crit: float
    n_H: float
    theta_0: float
    delta_s_0: float
    delta_s_slope: float

    delta_mu_e: float
    delta_mu_i: float
    delta_mu_i_J: float
    a_mu_i: float
    gamma_rate: float
    beta_max_bar: float
    a_beta_half: float
    alpha_max: float
    a_alpha_half: float
    kappa_e: float
    kappa_i: float
    delta_p_0: float
    delta_p_slope: float

    u_s: float
    p_s: float
    u_a: float
    p_a: float
    u_b: float
    p_b: float

    eps_0: float
    kappa_win_a: float
    t_peak_a: float
    kappa_win_b: float
    t_peak_b: float
    mu_R: float
    eta_R: float
    kappa_R: float

    amp_gamma0: float
    t_peak_gamma0: float
    amp_deltas: float
    t_peak_deltas: float
    amp_beta: float
    t_peak_beta: float
    amp_deltap: float
    t_peak_deltap: float
    amp_mu_J: float
    t_peak_mu_J: float

    a_beta_pos: float
    a_gamma_pos: float
    a_alpha_pos: float
    a1_phi: float


P = Parameters(**json.loads((DATA / 'parameters.json').read_text(encoding='utf8')))


def von_mises_window(t: np.ndarray, t_peak: float, kappa: float, eps_0: float) -> np.ndarray:
    return eps_0 + (1.0 - eps_0) * np.exp(kappa * np.cos(2.0 * np.pi * (t - t_peak))) / float(bessel_i0(kappa))


def cos_forcing(t: np.ndarray, mean_val: np.ndarray | float, amp: float, t_peak: float) -> np.ndarray:
    return np.asarray(mean_val) * (1.0 + amp * np.cos(2.0 * np.pi * (t - t_peak)))


def delta_mu_i_age(a: np.ndarray | float, params: Parameters = P) -> np.ndarray | float:
    return params.delta_mu_i + params.delta_mu_i_J / (1.0 + (np.asarray(a) / params.a_mu_i) ** 2)


def phi1_scalar_or_arr(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    small = np.abs(z) < 1e-5
    z_safe = np.where(small, 1.0, z)
    return np.where(small, 1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0)), np.expm1(z_safe) / z_safe)


def phi1_divdiff(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = y - x
    close = np.abs(d) < 1e-4
    m = 0.5 * (x + y)

    msmall = np.abs(m) < 1e-3
    m_safe = np.where(msmall, 1.0, m)
    dphi1 = np.where(
        msmall,
        0.5 + m * (1.0 / 3.0 + m * (0.125 + m / 30.0)),
        (np.expm1(m_safe) * (m_safe - 1.0) + m_safe) / (m_safe * m_safe),
    )
    d_safe = np.where(close, 1.0, d)
    raw = (phi1_scalar_or_arr(y) - phi1_scalar_or_arr(x)) / d_safe
    return np.where(close, np.maximum(dphi1, 0.0), np.maximum(raw, 0.0))


def make_toeplitz_fft(Ny: int, Nx: int, u_km2: float, p_exp: float) -> tuple[np.ndarray, float, float]:
    Fy, Fx = 2 * Ny, 2 * Nx
    ky = (np.fft.fftfreq(Fy) * Fy) * DY_KM
    kx = (np.fft.fftfreq(Fx) * Fx) * DX_KM
    KX, KY = np.meshgrid(kx, ky)
    off = np.linspace(-0.4545, 0.4545, 11)
    norm = (p_exp - 1.0) / (np.pi * u_km2)
    ker = np.zeros((Fy, Fx), dtype=np.float64)
    for oy in off * DY_KM:
        for ox in off * DX_KM:
            r2 = (KX + ox) ** 2 + (KY + oy) ** 2
            ker += norm * (1.0 + r2 / u_km2) ** (-p_exp)
    ker *= PATCH_AREA_KM2 / (len(off) ** 2)
    raw_sum = float(ker.sum())
    ker /= max(1.0, raw_sum)
    self_ret = float(ker[0, 0])
    return np.fft.rfft2(ker), raw_sum, self_ret


def apply_toeplitz(ker_fft: np.ndarray, field: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    Ny, Nx = field.shape
    pad = np.zeros((2 * Ny, 2 * Nx), dtype=np.float64)
    pad[:Ny, :Nx] = np.where(active_mask, field, 0.0)
    out = np.fft.irfft2(ker_fft * np.fft.rfft2(pad), s=(2 * Ny, 2 * Nx))[:Ny, :Nx]
    return np.where(active_mask, np.maximum(out, 0.0), 0.0)


def check_kernels_and_bounds(net: dict[str, object]) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    act = net["active_mask"]
    Ny, Nx = act.shape
    ones = np.where(act, 1.0, 0.0)
    k_stats: dict[str, dict[str, float]] = {}
    k_ffts: dict[str, np.ndarray] = {}
    for name, u, p_exp in [("K_s", P.u_s, P.p_s), ("K_a", P.u_a, P.p_a), ("K_b", P.u_b, P.p_b)]:
        kfft, raw_sum, self_ret = make_toeplitz_fft(Ny, Nx, u, p_exp)
        k_ffts[name] = kfft

        col_sums = apply_toeplitz(kfft, ones, act)[act]
        F = lambda r: 1.0 - (1.0 + (r * r) / u) ** (1.0 - p_exp)
        r_med = float(np.sqrt(u * (0.5 ** (1.0 / (1.0 - p_exp)) - 1.0)))
        r_95 = float(np.sqrt(u * (0.05 ** (1.0 / (1.0 - p_exp)) - 1.0)))
        k_stats[name] = {
            "u_km2": u,
            "p_exp": p_exp,
            "r_med_km": r_med,
            "r_95_km": r_95,
            "P_0_1km": float(F(1.0)),
            "P_1_5km": float(F(5.0) - F(1.0)),
            "P_0_5km": float(F(5.0)),
            "plane_raw_sum": raw_sum,
            "self_retention_Kxx": self_ret,
            "colsum_min": float(col_sums.min()),
            "colsum_median": float(np.median(col_sums)),
            "colsum_max": float(col_sums.max()),
        }
    return k_stats, k_ffts


def verify_phenology_and_H_bounds(net: dict[str, object]) -> dict[str, float]:
    act = net["active_mask"]
    core = net["core_mask"]
    qh_vals = net["qh_grid"][act]
    qe_core = net["qe_grid"][core]

    t = np.linspace(0.0, P.T, 4096, endpoint=False)
    dt = P.T / len(t)
    wa = von_mises_window(t, P.t_peak_a, P.kappa_win_a, P.eps_0)
    wb = von_mises_window(t, P.t_peak_b, P.kappa_win_b, P.eps_0)
    ker_R = P.mu_R / (1.0 - np.exp(-P.mu_R * P.T)) * np.exp(-P.mu_R * t) * dt
    twa = np.real(np.fft.ifft(np.fft.fft(ker_R) * np.fft.fft(wa)))
    wP = wb * twa

    gam0_t = cos_forcing(t, P.gamma_0_bar, P.amp_gamma0, P.t_peak_gamma0)
    tgam0_t = P.s_j * gam0_t
    beta_fac_t = cos_forcing(t, 1.0, P.amp_beta, P.t_peak_beta)
    ds_fac_t = cos_forcing(t, 1.0, P.amp_deltas, P.t_peak_deltas)
    dp_fac_t = cos_forcing(t, 1.0, P.amp_deltap, P.t_peak_deltap)
    muJ_fac_t = cos_forcing(t, 1.0, P.amp_mu_J, P.t_peak_mu_J)

    ds_base_vec = P.delta_s_0 + P.delta_s_slope * (1.0 - qh_vals)

    ds_tx = ds_base_vec[:, None] * ds_fac_t[None, :]
    g0q_tx = qh_vals[:, None] * gam0_t[None, :]
    h5_margin = float((ds_tx - g0q_tx).min())
    eps_gamma = float(g0q_tx.min() * P.s_j)

    dp_base_core = P.delta_p_0 + P.delta_p_slope * (1.0 - qe_core)
    delta_s_min = float(ds_base_vec.min())
    delta_p_min_e = float(dp_base_core.min())
    mu_inf_star = float(min(P.mu_0 + P.delta_mu_e + P.gamma_rate, P.mu_0 + P.delta_mu_i))
    lambda_c_h = float(min(P.mu_0, delta_s_min))
    lambda_c_p = float(min(mu_inf_star, delta_p_min_e))

    ds_norm_inf = float((P.delta_s_0 + P.delta_s_slope * (1.0 - qh_vals.min())) * ds_fac_t.max())
    dp_norm_inf = float((P.delta_p_0 + P.delta_p_slope) * dp_fac_t.max())

    beta_star = float(P.beta_max_bar * (P.a_beta_pos / (P.a_beta_pos + P.a_beta_half)) * beta_fac_t.min())
    alpha_star = float(P.alpha_max * (P.a_alpha_pos ** 2) / (P.a_alpha_pos ** 2 + P.a_alpha_half ** 2))
    phi_1 = float(P.phi_0 * (P.a1_phi - P.tau_m) / (P.a1_phi + P.a_phi))

    return {
        "wa_min": float(wa.min()),
        "wa_max": float(wa.max()),
        "wb_min": float(wb.min()),
        "wb_max": float(wb.max()),
        "twa_min": float(twa.min()),
        "twa_max": float(twa.max()),
        "wP_mean": float(wP.mean()),
        "wP_min": float(wP.min()),
        "wP_max": float(wP.max()),
        "c0_conversion": 1.0 / (100.0 * P.b_0),
        "tilde_gamma_0_bar": P.gamma_0_bar * P.s_j,
        "tau_R_yr": 1.0 / P.mu_R,
        "K_min_trees_km2": float(P.K_max * qh_vals.min()),
        "h5_margin_min": h5_margin,
        "eps_gamma": eps_gamma,
        "delta_s_0_floor": float(ds_tx.min()),
        "delta_p_0_floor": float((dp_base_core.min()) * dp_fac_t.min()),
        "delta_s_min_bar": delta_s_min,
        "delta_p_min_e_bar": delta_p_min_e,
        "mu_inf_star": mu_inf_star,
        "lambda_c_h": lambda_c_h,
        "lambda_c_p": lambda_c_p,
        "c_Phi_s": float(np.exp(2.0 * P.T * ds_norm_inf)),
        "c_Phi_p": float(np.exp(2.0 * P.T * dp_norm_inf)),
        "beta_star": beta_star,
        "alpha_star": alpha_star,
        "gamma_star": P.gamma_rate,
        "phi_1": phi_1,
        "a_pos_yr": max(P.a_beta_pos, P.a_gamma_pos, P.a_alpha_pos),
        "theta_J_crit": float(np.exp(-P.mu_0 * P.tau_m) / (1.0 + np.exp(-P.mu_0 * P.tau_m))),
        "mu_s_t_floor": float(P.mu_0 + (P.delta_mu_J / (1.0 + P.a_max / P.a_mu)) * muJ_fac_t.min()),
    }


def single_patch_spectra() -> dict[str, float]:
    ag = np.linspace(0.0, P.a_max, int(P.a_max * 20) + 1)
    da = ag[1] - ag[0]
    pi0 = np.exp(-P.mu_0 * ag) * (1.0 + ag / P.a_mu) ** (-P.delta_mu_J * P.a_mu)
    phi = np.where(ag >= P.tau_m, P.phi_0 * (ag - P.tau_m) / (ag + P.a_phi), 0.0)
    beta = P.beta_max_bar * ag / (ag + P.a_beta_half)
    alpha = P.alpha_max * (ag ** 2) / (ag ** 2 + P.a_alpha_half ** 2)
    mu_s = P.mu_0 + P.delta_mu_J / (1.0 + ag / P.a_mu)
    mu_e = mu_s + P.delta_mu_e
    mu_i = mu_s + delta_mu_i_age(ag, P)

    tail_pi = float(pi0[-1] / P.mu_0)
    tail_phi = float(P.phi_0 * pi0[-1] / P.mu_0)
    jm = ag <= P.tau_m
    am = ag >= P.tau_m
    I_J = float(np.trapezoid(pi0[jm], ag[jm]))
    I_A_tr = float(np.trapezoid(pi0[am], ag[am]))
    I_A = I_A_tr + tail_pi
    I_phi_tr = float(np.trapezoid(phi[am] * pi0[am], ag[am]))
    I_phi = I_phi_tr + tail_phi
    I_c = I_A + P.theta_J * I_J

    ge = np.zeros_like(ag)
    gi = np.zeros_like(ag)
    for k in range(len(ag) - 1):
        re_k = 0.5 * (mu_e[k] + mu_e[k + 1]) + P.gamma_rate
        se_k = 0.5 * (beta[k] * pi0[k] + beta[k + 1] * pi0[k + 1])
        ee = np.exp(-re_k * da)
        ge[k + 1] = ge[k] * ee + se_k * (1.0 - ee) / re_k
        ri_k = 0.5 * (mu_i[k] + mu_i[k + 1])
        si_k = P.gamma_rate * 0.5 * (ge[k] + ge[k + 1])
        ei = np.exp(-ri_k * da)
        gi[k + 1] = gi[k] * ei + si_k * (1.0 - ei) / ri_k
    A0 = float(np.trapezoid(alpha * gi, ag)) + float(P.alpha_max * gi[-1] / (P.mu_0 + P.delta_mu_i))

    ge_inf = np.zeros_like(ag)
    gi_inf = np.zeros_like(ag)
    ge_inf[0] = 1.0
    for k in range(len(ag) - 1):
        re_k = 0.5 * (mu_e[k] + mu_e[k + 1]) + P.gamma_rate
        ge_inf[k + 1] = ge_inf[k] * np.exp(-re_k * da)
        ri_k = 0.5 * (mu_i[k] + mu_i[k + 1])
        si_k = P.gamma_rate * 0.5 * (ge_inf[k] + ge_inf[k + 1])
        ei = np.exp(-ri_k * da)
        gi_inf[k + 1] = gi_inf[k] * ei + si_k * (1.0 - ei) / ri_k
    sigma_inf = float(np.trapezoid(phi * (P.kappa_e * ge_inf + P.kappa_i * gi_inf), ag)) / I_phi

    c0 = 1.0 / (100.0 * P.b_0)
    gtilde = P.gamma_0_bar * P.s_j
    T0_hom = P.theta_0 * P.b_0 * gtilde * I_phi / P.delta_s_0
    z_max_hom = c0 * P.b_0 * I_phi * P.K_max / (I_c * P.C_crit)
    sigma_sp_hom = P.theta_0 / T0_hom

    w_grid = np.linspace(1e-9, 1.0 - 1e-9, 250000)
    lo, hi = 1e-8, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        val = np.max(mid * (T0_hom / P.theta_0) * ((P.theta_0 + (mid * z_max_hom * w_grid) ** P.n_H) / (1.0 + (mid * z_max_hom * w_grid) ** P.n_H)) * (1.0 - w_grid))
        if val < 1.0:
            lo = mid
        else:
            hi = mid
    sigma_hom = 0.5 * (lo + hi)
    Phi1 = (T0_hom / P.theta_0) * ((P.theta_0 + (z_max_hom * w_grid) ** P.n_H) / (1.0 + (z_max_hom * w_grid) ** P.n_H)) * (1.0 - w_grid)
    r_idx = np.flatnonzero(np.signbit(Phi1[:-1] - 1.0) != np.signbit(Phi1[1:] - 1.0))
    w_plus_hom = float(w_grid[r_idx[-1]])
    bJ_hom = P.K_max * w_plus_hom / I_c
    R0_aut_hom = (P.eta_R / P.delta_p_0) * bJ_hom * A0
    P_max_hom = P.eta_R / (P.kappa_R * P.delta_p_0)

    Mt = 24
    dt_p = P.T / Mt
    t_sub = np.arange(Mt, dtype=np.float64) * dt_p
    age_p = np.arange(0.0, P.a_max + 0.5 * dt_p, dt_p)
    n_ages = len(age_p)

    wa_s = von_mises_window(t_sub, P.t_peak_a, P.kappa_win_a, P.eps_0)
    wb_s = von_mises_window(t_sub, P.t_peak_b, P.kappa_win_b, P.eps_0)
    t_fine = np.linspace(0.0, P.T, 2400, endpoint=False)
    ker_fine = P.mu_R / (1.0 - np.exp(-P.mu_R * P.T)) * np.exp(-P.mu_R * t_fine) * (P.T / 2400)
    wa_fine = von_mises_window(t_fine, P.t_peak_a, P.kappa_win_a, P.eps_0)
    twa_fine = np.real(np.fft.ifft(np.fft.fft(ker_fine) * np.fft.fft(wa_fine)))
    twa_s = twa_fine[::100]
    wP_s = wb_s * twa_s

    gam0_s = cos_forcing(t_sub, P.gamma_0_bar, P.amp_gamma0, P.t_peak_gamma0)
    tgam0_s = P.s_j * gam0_s
    ds_fac_s = cos_forcing(t_sub, 1.0, P.amp_deltas, P.t_peak_deltas)
    dp_fac_s = cos_forcing(t_sub, 1.0, P.amp_deltap, P.t_peak_deltap)
    beta_fac_s = cos_forcing(t_sub, 1.0, P.amp_beta, P.t_peak_beta)
    muJ_fac_s = cos_forcing(t_sub, 1.0, P.amp_mu_J, P.t_peak_mu_J)

    mu_a_part = P.delta_mu_J / (1.0 + age_p / P.a_mu)
    pi_s_mat = np.ones((Mt, n_ages), dtype=np.float64)
    for k in range(n_ages - 1):
        m_idx = (np.arange(Mt) + k) % Mt
        m_next = (np.arange(Mt) + k + 1) % Mt
        mu_mid = P.mu_0 + 0.5 * (
            mu_a_part[k] * muJ_fac_s[m_idx] + mu_a_part[k + 1] * muJ_fac_s[m_next]
        )
        pi_s_mat[:, k + 1] = pi_s_mat[:, k] * np.exp(-mu_mid * dt_p)

    phi_p = np.where(age_p >= P.tau_m, P.phi_0 * (age_p - P.tau_m) / (age_p + P.a_phi), 0.0)
    beta_p = P.beta_max_bar * age_p / (age_p + P.a_beta_half)
    alpha_p = P.alpha_max * (age_p ** 2) / (age_p ** 2 + P.a_alpha_half ** 2)


    W_phi_mat = np.zeros((Mt, Mt), dtype=np.float64)
    W_J_mat = np.zeros((Mt, Mt), dtype=np.float64)
    W_A_mat = np.zeros((Mt, Mt), dtype=np.float64)
    for mb in range(Mt):
        for mo in range(Mt):
            ks = np.arange((mo - mb) % Mt, n_ages, Mt)

            w_k = np.full(len(ks), dt_p)
            if ks[0] == 0:
                w_k[0] = 0.5 * dt_p
            vals_pi = pi_s_mat[mb, ks]
            vals_phi = phi_p[ks] * vals_pi

            tail_share = (pi_s_mat[mb, -1] / (P.mu_0 * Mt))
            W_phi_mat[mb, mo] = float(np.dot(w_k, vals_phi)) + P.phi_0 * tail_share
            W_J_mat[mb, mo] = float(np.dot(w_k[age_p[ks] < P.tau_m], vals_pi[age_p[ks] < P.tau_m]))
            W_A_mat[mb, mo] = float(np.dot(w_k[age_p[ks] >= P.tau_m], vals_pi[age_p[ks] >= P.tau_m])) + tail_share

    assert abs(W_phi_mat.sum(axis=0).mean() - I_phi) / I_phi < 0.01, f"W_phi check failed: {W_phi_mat.sum(axis=0).mean()} vs {I_phi}"

    V_e = np.zeros((Mt, Mt, n_ages), dtype=np.float64)
    V_i = np.zeros((Mt, Mt, n_ages), dtype=np.float64)
    dmu_i_p = delta_mu_i_age(age_p, P)
    m_all = np.arange(Mt)
    m1_all = (m_all + 1) % Mt
    r_eye = np.eye(Mt, dtype=np.float64)
    for k in range(n_ages - 2, -1, -1):
        r_in = alpha_p[k + 1] * dt_p * r_eye[:, m1_all]
        mu_s_mid = P.mu_0 + 0.5 * (mu_a_part[k] * muJ_fac_s[m_all] + mu_a_part[k + 1] * muJ_fac_s[m1_all])
        me = mu_s_mid + P.delta_mu_e + P.gamma_rate
        mi = mu_s_mid + 0.5 * (dmu_i_p[k] + dmu_i_p[k + 1])
        ee = np.exp(-me * dt_p)[None, :]
        ei = np.exp(-mi * dt_p)[None, :]
        tr = (P.gamma_rate * dt_p * ee[0] * phi1_scalar_or_arr((me - mi) * dt_p))[None, :]
        Vi_next = V_i[:, m1_all, k + 1] + r_in
        V_i[:, :, k] = ei * Vi_next
        V_e[:, :, k] = ee * V_e[:, m1_all, k + 1] + tr * Vi_next

    W_inf_tensor = np.zeros((Mt, Mt, Mt), dtype=np.float64)
    for mb in range(Mt):
        for m_inf in range(Mt):
            ks = np.arange((m_inf - mb) % Mt, n_ages, Mt)
            w_k = np.full(len(ks), dt_p)
            if ks[0] == 0:
                w_k[0] = 0.5 * dt_p
            b_vals = beta_p[ks] * beta_fac_s[m_inf] * pi_s_mat[mb, ks]

            W_inf_tensor[mb, m_inf, :] = (V_e[:, m_inf, ks] @ (w_k * b_vals))


    mean_mo_sum = float(W_inf_tensor.sum(axis=(0, 1)).mean())
    rel_A0 = abs(mean_mo_sum - A0) / A0


    def solve_1p_ode(forcing_mt: np.ndarray, r_base: float, r_fac: np.ndarray) -> np.ndarray:
        a_s = np.zeros(Mt)
        b_s = np.zeros(Mt)
        for m in range(Mt):
            rm = r_base * 0.5 * (r_fac[m] + r_fac[(m + 1) % Mt])
            a_s[m] = np.exp(-rm * dt_p)
            b_s[m] = (1.0 - a_s[m]) / rm
        cur = 0.0
        for m in range(Mt):
            cur = a_s[m] * cur + b_s[m] * 0.5 * (forcing_mt[m] + forcing_mt[(m + 1) % Mt])
        y = np.zeros(Mt)
        y[0] = cur / (1.0 - np.prod(a_s))
        for m in range(Mt - 1):
            y[m + 1] = a_s[m] * y[m] + b_s[m] * 0.5 * (forcing_mt[m] + forcing_mt[m + 1])
        return y

    bJ_1p = np.full(Mt, bJ_hom)
    E0_hom_res = 1.0
    for it_1p in range(500):
        NJ_1 = W_J_mat.T @ bJ_1p
        NA_1 = W_A_mat.T @ bJ_1p
        Nc_1 = NA_1 + P.theta_J * NJ_1
        B_1 = P.b_0 * (W_phi_mat.T @ bJ_1p)
        Th_1 = (P.theta_0 * P.C_crit ** P.n_H + (c0 * B_1) ** P.n_H) / (P.C_crit ** P.n_H + (c0 * B_1) ** P.n_H)
        S_1 = solve_1p_ode(Th_1 * B_1, P.delta_s_0, ds_fac_s)
        H_1 = np.maximum(0.0, 1.0 - Nc_1 / P.K_max)
        Lam_1 = tgam0_s * S_1
        bJ_1p_pic = Lam_1 * H_1
        E0_hom_res = float(np.max(np.abs(bJ_1p_pic - bJ_1p)))
        ratio_1 = Nc_1 / np.maximum(bJ_1p, 1e-12)
        bJ_1p_semi = Lam_1 / (1.0 + (Lam_1 / P.K_max) * ratio_1)
        bJ_1p = 0.5 * bJ_1p_semi + 0.5 * bJ_1p
        if it_1p > 25 and E0_hom_res < 1e-8:
            break

    psi_1p = np.ones(Mt)
    R0_per_hom = 0.0
    for _ in range(40):
        F_1 = np.einsum("bio,b,i->o", W_inf_tensor, bJ_1p, psi_1p)
        nv_1 = solve_1p_ode(P.eta_R * wP_s * F_1, P.delta_p_0, dp_fac_s)
        R0_per_hom = float(np.linalg.norm(nv_1))
        psi_1p = nv_1 / R0_per_hom

    vh_1 = np.ones(Mt)
    T0_per_hom = 0.0
    for _ in range(40):
        nv_h1 = solve_1p_ode(P.theta_0 * P.b_0 * (W_phi_mat.T @ (tgam0_s * vh_1)), P.delta_s_0, ds_fac_s)
        T0_per_hom = float(np.linalg.norm(nv_h1))
        vh_1 = nv_h1 / T0_per_hom

    qh_c, qe_c = 0.80, 0.50
    ds_c = P.delta_s_0 + P.delta_s_slope * (1.0 - qh_c)
    dp_c = P.delta_p_0 + P.delta_p_slope * (1.0 - qe_c)
    KA_c = P.K_max * qh_c
    vh_c = np.ones(Mt)
    T0_core_per = 0.0
    for _ in range(40):
        nv_hc = solve_1p_ode(P.theta_0 * P.b_0 * (W_phi_mat.T @ (tgam0_s * qh_c * vh_c)), ds_c, ds_fac_s)
        T0_core_per = float(np.linalg.norm(nv_hc))
        vh_c = nv_hc / T0_core_per
    bJ_c = np.full(Mt, 0.5 * KA_c / I_c)
    for it_c in range(600):
        Nc_c = (W_A_mat.T @ bJ_c) + P.theta_J * (W_J_mat.T @ bJ_c)
        B_c = P.b_0 * (W_phi_mat.T @ bJ_c)
        Th_c = (P.theta_0 * P.C_crit ** P.n_H + (c0 * B_c) ** P.n_H) / (P.C_crit ** P.n_H + (c0 * B_c) ** P.n_H)
        S_c = solve_1p_ode(Th_c * B_c, ds_c, ds_fac_s)
        Lam_c = tgam0_s * qh_c * S_c
        ratio_c = Nc_c / np.maximum(bJ_c, 1e-12)
        bJ_c = 0.5 * (Lam_c / (1.0 + (Lam_c / KA_c) * ratio_c)) + 0.5 * bJ_c
        if it_c > 25 and float(np.max(np.abs(Lam_c * np.maximum(0.0, 1.0 - Nc_c / KA_c) - bJ_c))) < 1e-10:
            break
    psi_c = np.ones(Mt)
    R0_core_per = 0.0
    for _ in range(45):
        F_c = np.einsum("bio,b,i->o", W_inf_tensor, bJ_c, psi_c) * qe_c
        nv_c = solve_1p_ode(P.eta_R * wP_s * qe_c * F_c, dp_c, dp_fac_s)
        R0_core_per = float(np.linalg.norm(nv_c))
        psi_c = nv_c / R0_core_per
    eta_R_star_core_per = float(1.0 / R0_core_per)


    return {
        "I_J_quad": I_J,
        "I_A_quad": I_A,
        "I_tot_quad": I_J + I_A,
        "I_c_baseline": I_c,
        "I_phi_quad": I_phi,
        "A0_quad": A0,
        "W_inf_A0_rel_err": rel_A0,
        "sigma_inf": sigma_inf,
        "z_max_hom": z_max_hom,
        "T0_hom_aut": T0_hom,
        "T0_hom_per": T0_per_hom,
        "sigma_min_spatial_hom": sigma_sp_hom,
        "sigma_min_hom": sigma_hom,
        "w_plus_hom": w_plus_hom,
        "bJ_star_hom": bJ_hom,
        "bJ_hom_per_mean": float(bJ_1p.mean()),
        "E0_hom_res": E0_hom_res,
        "R0_hom_aut": R0_aut_hom,
        "R0_hom_per": R0_per_hom,
        "T0_core_per": T0_core_per,
        "R0_core_per": R0_core_per,
        "eta_R_star_core_per": eta_R_star_core_per,
        "P_max_hom": P_max_hom,
    }
