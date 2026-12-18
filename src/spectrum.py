"""Network reproduction operators and disease-free periodic solution."""
from __future__ import annotations
import numpy as np
from model import OUT
import model
P = model.P


def compute_network_spectra_mt(
    net: dict[str, object],
    k_ffts: dict[str, np.ndarray],
    Mt: int = 24,
    save_orbit: bool = False,
) -> dict[str, float | int]:
    act = net["active_mask"]
    core = net["core_mask"]
    qh = net["qh_grid"]
    qe = net["qe_grid"]
    Ny, Nx = act.shape

    dt_p = P.T / Mt
    t_sub = (np.arange(Mt, dtype=np.float64) + 0.5) * dt_p
    age_p = np.arange(0.0, P.a_max + 0.5 * dt_p, dt_p)
    n_ages = len(age_p)

    wb_s = model.von_mises_window(t_sub, P.t_peak_b, P.kappa_win_b, P.eps_0)
    t_fine = np.linspace(0.0, P.T, Mt * 100, endpoint=False)
    ker_fine = P.mu_R / (1.0 - np.exp(-P.mu_R * P.T)) * np.exp(-P.mu_R * t_fine) * (P.T / (Mt * 100))
    wa_fine = model.von_mises_window(t_fine, P.t_peak_a, P.kappa_win_a, P.eps_0)
    twa_fine = np.real(np.fft.ifft(np.fft.fft(ker_fine) * np.fft.fft(wa_fine)))
    wP_s = wb_s * twa_fine[50::100]

    gam0_s = model.cos_forcing(t_sub, P.gamma_0_bar, P.amp_gamma0, P.t_peak_gamma0)
    tgam0_s = P.s_j * gam0_s
    ds_fac_s = model.cos_forcing(t_sub, 1.0, P.amp_deltas, P.t_peak_deltas)
    dp_fac_s = model.cos_forcing(t_sub, 1.0, P.amp_deltap, P.t_peak_deltap)
    beta_fac_s = model.cos_forcing(t_sub, 1.0, P.amp_beta, P.t_peak_beta)
    muJ_fac_s = model.cos_forcing(t_sub, 1.0, P.amp_mu_J, P.t_peak_mu_J)

    mu_a_part = P.delta_mu_J / (1.0 + age_p / P.a_mu)
    dmu_i_p = model.delta_mu_i_age(age_p, P)
    pi_s_mat = np.ones((Mt, n_ages), dtype=np.float64)
    m_all = np.arange(Mt)
    m1_all = (m_all + 1) % Mt
    for k in range(n_ages - 1):
        m_idx = (m_all + k) % Mt
        m_next = (m_all + k + 1) % Mt
        mu_mid = P.mu_0 + 0.5 * (mu_a_part[k] * muJ_fac_s[m_idx] + mu_a_part[k + 1] * muJ_fac_s[m_next])
        pi_s_mat[:, k + 1] = pi_s_mat[:, k] * np.exp(-mu_mid * dt_p)

    phi_p = np.where(age_p >= P.tau_m, P.phi_0 * (age_p - P.tau_m) / (age_p + P.a_phi), 0.0)
    beta_p = P.beta_max_bar * age_p / (age_p + P.a_beta_half)
    alpha_p = P.alpha_max * (age_p ** 2) / (age_p ** 2 + P.a_alpha_half ** 2)

    W_phi = np.zeros((Mt, Mt), dtype=np.float64)
    W_J = np.zeros((Mt, Mt), dtype=np.float64)
    W_A = np.zeros((Mt, Mt), dtype=np.float64)
    for mb in range(Mt):
        for mo in range(Mt):
            ks = np.arange((mo - mb) % Mt, n_ages, Mt)
            w_k = np.full(len(ks), dt_p)
            if ks[0] == 0:
                w_k[0] = 0.5 * dt_p
            vals_pi = pi_s_mat[mb, ks]
            tail_share = pi_s_mat[mb, -1] / (P.mu_0 * Mt)
            W_phi[mb, mo] = float(np.dot(w_k, phi_p[ks] * vals_pi)) + P.phi_0 * tail_share
            W_J[mb, mo] = float(np.dot(w_k[age_p[ks] < P.tau_m], vals_pi[age_p[ks] < P.tau_m]))
            W_A[mb, mo] = float(np.dot(w_k[age_p[ks] >= P.tau_m], vals_pi[age_p[ks] >= P.tau_m])) + tail_share

    ds_base = np.where(act, P.delta_s_0 + P.delta_s_slope * (1.0 - qh), 1.0)
    dp_base = np.where(act, P.delta_p_0 + P.delta_p_slope * (1.0 - qe), 1.0)

    def solve_circle(f_mt: np.ndarray, r_base: np.ndarray, r_fac: np.ndarray) -> np.ndarray:
        a_s = np.zeros((Mt, Ny, Nx), dtype=np.float64)
        b_s = np.zeros((Mt, Ny, Nx), dtype=np.float64)
        for m in range(Mt):
            rm = r_base * r_fac[m]
            a_s[m] = np.exp(-rm * dt_p)
            b_s[m] = (1.0 - a_s[m]) / np.maximum(rm, 1e-12)
        cur = np.zeros((Ny, Nx), dtype=np.float64)
        for m in range(Mt):
            cur = a_s[m] * cur + b_s[m] * f_mt[m]
        y = np.zeros((Mt, Ny, Nx), dtype=np.float64)
        y[0] = cur / np.maximum(1.0 - np.prod(a_s, axis=0), 1e-15)
        for m in range(Mt - 1):
            y[m + 1] = a_s[m] * y[m] + b_s[m] * f_mt[m]
        return y

    # Fixed iteration counts reproduce the reported discretized estimates.
    v_h = np.where(act, 1.0, 0.0)[None, :, :] * np.ones((Mt, 1, 1))
    v_h /= np.linalg.norm(v_h)
    T0_net = 0.0
    for _ in range(40):
        bJ_l = tgam0_s[:, None, None] * qh[None, :, :] * v_h
        B_l = P.theta_0 * P.b_0 * np.einsum("bo,bxy->oxy", W_phi, bJ_l)
        src_h = np.array([model.apply_toeplitz(k_ffts["K_s"], B_l[m], act) for m in range(Mt)])
        nv_h = solve_circle(src_h, ds_base, ds_fac_s)
        T0_net = float(np.linalg.norm(nv_h))
        v_h = nv_h / T0_net

    c0 = 1.0 / (100.0 * P.b_0)
    # Only the initial iterate uses the rounded autonomous competition integral.
    I_c_approx = round(model.single_patch_spectra()['I_c_baseline'], 5)
    bJ_star = np.where(act, 0.5 * P.K_max * qh / I_c_approx, 0.0)[None, :, :] * np.ones((Mt, 1, 1))
    K_A_grid = np.maximum(P.K_max * qh[None, :, :], 1e-12)
    S_p = np.zeros_like(bJ_star)
    Nc_p = np.zeros_like(bJ_star)
    B_p = np.zeros_like(bJ_star)
    res = 1.0
    for it in range(1500):
        Nc_p = np.einsum("bo,bxy->oxy", W_A, bJ_star) + P.theta_J * np.einsum("bo,bxy->oxy", W_J, bJ_star)
        B_p = P.b_0 * np.einsum("bo,bxy->oxy", W_phi, bJ_star)
        Th_p = (P.theta_0 * P.C_crit ** P.n_H + (c0 * B_p) ** P.n_H) / (P.C_crit ** P.n_H + (c0 * B_p) ** P.n_H)
        src_S = np.array([model.apply_toeplitz(k_ffts["K_s"], Th_p[m] * B_p[m], act) for m in range(Mt)])
        S_p = solve_circle(src_S, ds_base, ds_fac_s)
        Lam_p = tgam0_s[:, None, None] * qh[None, :, :] * S_p
        H_p = np.maximum(0.0, 1.0 - Nc_p / K_A_grid)
        res = float(np.max(np.abs(Lam_p * H_p - bJ_star)))
        if it > 25 and res < 1e-10:
            break
        ratio = np.where(bJ_star > 1e-8, Nc_p / np.maximum(bJ_star, 1e-12), I_c_approx)
        bJ_star = 0.5 * np.where(act[None, :, :], Lam_p / (1.0 + (Lam_p / K_A_grid) * ratio), 0.0) + 0.5 * bJ_star

    V_e = np.zeros((n_ages, Mt, Mt), dtype=np.float64)
    V_i = np.zeros((n_ages, Mt, Mt), dtype=np.float64)
    r_eye = np.eye(Mt, dtype=np.float64)
    for k in range(n_ages - 2, -1, -1):
        r_in = alpha_p[k + 1] * dt_p * r_eye[:, m1_all]
        mu_s_mid = P.mu_0 + 0.5 * (mu_a_part[k] * muJ_fac_s[m_all] + mu_a_part[k + 1] * muJ_fac_s[m1_all])
        me = mu_s_mid + P.delta_mu_e + P.gamma_rate
        mi = mu_s_mid + 0.5 * (dmu_i_p[k] + dmu_i_p[k + 1])
        ee = np.exp(-me * dt_p)[None, :]
        ei = np.exp(-mi * dt_p)[None, :]
        tr = (P.gamma_rate * dt_p * ee[0] * model.phi1_scalar_or_arr((me - mi) * dt_p))[None, :]
        Vi_next = V_i[k + 1][:, m1_all] + r_in
        V_i[k] = ei * Vi_next
        V_e[k] = ee * V_e[k + 1][:, m1_all] + tr * Vi_next

    W_inf = np.zeros((Mt, Mt, Mt), dtype=np.float64)
    for mb in range(Mt):
        for mi_f in range(Mt):
            ks = np.arange((mi_f - mb) % Mt, n_ages, Mt)
            w_k = np.full(len(ks), dt_p)
            if ks[0] == 0:
                w_k[0] = 0.5 * dt_p
            W_inf[mb, mi_f, :] = (w_k * beta_p[ks] * beta_fac_s[mi_f] * pi_s_mat[mb, ks]) @ V_e[ks, :, mi_f]

    def eval_R0_with_bJ(bJ_arr: np.ndarray) -> float:
        vp = np.where(core, 1.0, 0.0)[None, :, :] * np.ones((Mt, 1, 1))
        vp /= np.linalg.norm(vp)
        r0_val = 0.0
        for _ in range(45):
            F_a = np.einsum("bio,byx,iyx->oyx", W_inf, bJ_arr, vp, optimize=True) * qe[None, :, :]
            src_p = np.array([
                P.eta_R * wP_s[m] * model.apply_toeplitz(k_ffts["K_b"], qe * model.apply_toeplitz(k_ffts["K_a"], F_a[m], act), act)
                for m in range(Mt)
            ])
            nv_p = solve_circle(src_p, dp_base, dp_fac_s)
            r0_val = float(np.linalg.norm(nv_p))
            vp = nv_p / r0_val
        return r0_val

    R0_net = eval_R0_with_bJ(bJ_star)
    bJ_env_min = np.broadcast_to(bJ_star.min(axis=0, keepdims=True), bJ_star.shape).copy()
    R0_env_min_E0 = eval_R0_with_bJ(bJ_env_min)

    B_max = P.b_0 * P.phi_0 * (P.K_max * qh / P.theta_J)
    src_up = np.broadcast_to(model.apply_toeplitz(k_ffts["K_s"], B_max, act)[None, :, :], (Mt, Ny, Nx))
    S_abs = solve_circle(src_up, ds_base, ds_fac_s)
    bJ_abs = tgam0_s[:, None, None] * qh[None, :, :] * S_abs
    R0_upper_net = eval_R0_with_bJ(bJ_abs)

    dp_1 = P.delta_p_0 * dp_fac_s
    a_1 = np.exp(-dp_1 * dt_p)
    b_1 = (1.0 - a_1) / dp_1
    cur1 = 0.0
    for m in range(Mt):
        cur1 = a_1[m] * cur1 + b_1[m] * wP_s[m]
    P_cyc1 = np.zeros(Mt)
    P_cyc1[0] = cur1 / (1.0 - np.prod(a_1))
    for m in range(Mt - 1):
        P_cyc1[m + 1] = a_1[m] * P_cyc1[m] + b_1[m] * wP_s[m]
    inf_flux1 = beta_fac_s * P_cyc1
    winter_mask = (t_sub >= 10.0 / 12.0) | (t_sub < 4.0 / 12.0)
    summer_mask = (t_sub >= 6.0 / 12.0) & (t_sub < 10.0 / 12.0)

    Ntot_p = np.einsum("bo,bxy->oxy", W_A + W_J, bJ_star).mean(axis=0)[act]
    bJ_mean_act = bJ_star.mean(axis=0)[act]
    if save_orbit:
        np.savez_compressed(
            OUT / "orbit.npz",
            Mt=np.int32(Mt),
            bJ_star=bJ_star.astype(np.float64),
            S_star=S_p.astype(np.float64),
            Nc_star=Nc_p.astype(np.float64),
            B_star=B_p.astype(np.float64),
            W_phi=W_phi.astype(np.float64),
            W_J=W_J.astype(np.float64),
            W_A=W_A.astype(np.float64),
            W_inf_tensor=W_inf.astype(np.float64),
        )

    return {
        "Mt": Mt,
        "T0_net_per": T0_net,
        "sigma_min_spatial_net": float(P.theta_0 / T0_net),
        "R0_net_per_E0plus": R0_net,
        "R0_net_per_E0plus_env_min": R0_env_min_E0,
        "R0_net_per_upper": R0_upper_net,
        "E0_net_res": res,
        "E0_net_iters": it + 1,
        "E0_strict_pos_patches": int((bJ_mean_act > 0.0).sum()),
        "E0_core_gt1_patches": int((bJ_mean_act > 1.0).sum()),
        "E0_Ntot_median": float(np.median(Ntot_p)),
        "E0_Ntot_mean": float(np.mean(Ntot_p)),
        "E0_sparse_lt500_pct": float(100.0 * np.mean(Ntot_p < 500.0)),
        "E0_bJ_mean_min": float(bJ_mean_act.min()),
        "E0_bJ_mean_median": float(np.median(bJ_mean_act)),
        "E0_bJ_mean_max": float(bJ_mean_act.max()),
        "E0_max_bJ": float(bJ_star.max()),
        "seasonal_P_peak_trough_ratio": float(P_cyc1.max() / P_cyc1.min()),
        "seasonal_P_peak_time": float(t_sub[int(np.argmax(P_cyc1))]),
        "seasonal_winter_inf_share_pct": float(100.0 * inf_flux1[winter_mask].sum() / inf_flux1.sum()),
        "seasonal_jul_oct_inf_share_pct": float(100.0 * inf_flux1[summer_mask].sum() / inf_flux1.sum()),
    }
