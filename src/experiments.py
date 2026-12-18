"""Relay-gain scans, rank sensitivity and management counterfactuals."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from model import DATA, OUT, REF
from dataclasses import replace
import time
import model, solver, survey
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation
from scipy.stats import qmc, rankdata, t as t_dist
from equilibria import equilibrium_curve, plot_equilibria


def folds(cfg: dict) -> dict[str, object]:
    P = model.P
    spec = cfg["level2_spectra_and_thresholds"]
    T0_hom = float(spec["T0_hom_aut"])
    z_max_hom = float(spec["z_max_hom"])
    T0_net = float(spec["T0_net_per"])

    qh_edge = 0.40
    ds_edge = P.delta_s_0 + P.delta_s_slope * (1.0 - qh_edge)
    T0_edge = T0_hom * qh_edge * (P.delta_s_0 / ds_edge)
    z_max_edge = z_max_hom * qh_edge

    _, hom_fold_pt, second = equilibrium_curve(T0_hom, z_max_hom, P.theta_0, P.n_H)
    _, edge_fold_pt, _ = equilibrium_curve(T0_edge, z_max_edge, P.theta_0, P.n_H)
    print(f"    Core folds: {hom_fold_pt}, {second}; edge fold: {edge_fold_pt}")
    return {
        "theta_0": float(P.theta_0), "n_H": int(P.n_H), "z_max_hom": z_max_hom,
        "hom_second_fold_point": list(second),
        "hom_fold_point": list(hom_fold_pt),
        "edge_qh": qh_edge,
        "T0_edge": float(T0_edge),
        "z_max_edge": float(z_max_edge),
        "edge_fold_sigma": edge_fold_pt[0],
        "edge_fold_point": list(edge_fold_pt),
        "T0_hom_aut": T0_hom,
        "sigma_min_hom": float(spec["sigma_min_hom"]),
        "sigma_min_spatial_hom": float(spec["sigma_min_spatial_hom"]),
        "sigma_min_spatial_net": float(spec["sigma_min_spatial_net"]),
        "sigma_inf": float(spec["sigma_inf"]),
        "T0_net_per": T0_net,
    }


def _converged_core_e0_state(q_hom: tuple[float, float] = (0.80, 0.50)) -> tuple[dict[str, np.ndarray], float]:
    sol0 = solver.Solver(params=model.P, Mt=24, mode="hybrid", a_split=40.0, spatial=False, q_hom=q_hom)
    st0 = sol0.init_from_E0_plus(spore_seed_core=0.0, inf_frac_seed=0.0)
    res0 = sol0.run(st0, years=400, record_monthly_last_k_years=1)
    N0_core = float(res0["annual_stats"][-1]["mean_Ntot"])
    return res0["final_state"], N0_core


def _seed_from_core_e0(
    e0_state: dict[str, np.ndarray],
    q_e: float = 0.50,
    spore_seed_core: float = 1.0e7,
    inf_frac_seed: float = 0.05,
) -> dict[str, np.ndarray]:
    st = {k: v.copy() for k, v in e0_state.items()}
    st["i"] = st["s"] * (0.5 * inf_frac_seed)
    st["e"] = st["s"] * (0.5 * inf_frac_seed)
    st["s"] = st["s"] * (1.0 - inf_frac_seed)
    st["i_t"] = st["s_t"] * (0.5 * inf_frac_seed)
    st["e_t"] = st["s_t"] * (0.5 * inf_frac_seed)
    st["s_t"] = st["s_t"] * (1.0 - inf_frac_seed)
    st["P"] = np.array([spore_seed_core * q_e], dtype=np.float64)
    return st


def patch_scan(cfg: dict) -> tuple[float, list[dict], dict[str, dict]]:
    spec = cfg["level2_spectra_and_thresholds"]
    eta_star_core = float(spec["eta_R_star_core_per"])
    T0_core = float(spec["T0_core_per"])
    R0_core = float(spec["R0_core_per"])
    print(f"  Core patch (0.80, 0.50) eta_R Scan (T0_core={T0_core:.3f}, R0_core={R0_core:.2f}, eta_star_core={eta_star_core:.4f})...")

    e0_state, N0_core = _converged_core_e0_state((0.80, 0.50))
    print(f"    Core state after 400 years: N0_core = {N0_core:.1f} trees/km^2")

    raw_etas = [
        0.012, 0.020, 0.025, 0.028, 0.032, 0.045, 0.070, 0.10,
        0.15, 0.22, 0.30, 0.38, 0.45, 0.65, 1.00, 1.50,
    ]
    etas_1p = sorted(set([e for e in raw_etas if e > 0.0]))
    save_traj_etas = {0.30: "0.30", 0.45: "0.45", 1.00: "1.00"}

    rows_1p = []
    trajs_1p = {}
    for eta in etas_1p:
        P_e = replace(model.P, eta_R=eta)
        sol = solver.Solver(params=P_e, Mt=24, mode="hybrid", a_split=40.0, spatial=False, q_hom=(0.80, 0.50))
        st = _seed_from_core_e0(e0_state, q_e=0.50, spore_seed_core=1.0e7, inf_frac_seed=0.05)
        res = sol.run(st, years=600, record_monthly_last_k_years=1)
        ann = res["annual_stats"]
        all_N = np.array([x["mean_Ntot"] for x in ann], dtype=np.float64)
        all_pr = np.array([x["mean_prev_i"] for x in ann], dtype=np.float64)
        tail = ann[-50:]
        ns = np.array([x["mean_Ntot"] for x in tail])
        pr = np.array([x["mean_prev_i"] for x in tail])
        ps = np.array([x["mean_P"] for x in tail])
        ipk = int(np.argmax(all_pr))
        rows_1p.append({
            "eta_R": float(eta),
            "N_mean": float(ns.mean()), "N_min": float(ns.min()), "N_max": float(ns.max()),
            "N_yr600": float(all_N[-1]),
            "prev_mean": float(pr.mean()), "prev_yr600": float(all_pr[-1]),
            "prev_peak": float(all_pr[ipk]), "prev_peak_yr": int(ipk + 1),
            "P_mean": float(ps.mean()),
        })
        if eta in save_traj_etas:
            key = save_traj_etas[eta]
            trajs_1p[key] = {
                "eta_R": float(eta),
                "years": list(range(1, 601)),
                "N_tot": [round(float(v), 2) for v in all_N],
                "prev_i": [round(float(v), 6) for v in all_pr],
                "prev_peak": float(all_pr[ipk]),
                "prev_peak_yr": int(ipk + 1),
            }
        print(f"    1-patch eta_R={eta:7.4f}: N(551-600)={ns.mean():8.1f}, prev(551-600)={pr.mean()*100:6.2f}%, "
              f"peak={all_pr[ipk]*100:5.2f}%@yr{ipk+1}")
    return N0_core, rows_1p, trajs_1p


def relay_scan(cfg: dict) -> dict[str, object]:
    spec = cfg["level2_spectra_and_thresholds"]
    eta_star_core = float(spec["eta_R_star_core_per"])
    T0_core = float(spec["T0_core_per"])
    R0_core = float(spec["R0_core_per"])
    R0_net = float(spec["R0_net_per_E0plus"])
    eta_star_net = float(1.0 / R0_net)
    N0_core, rows_1p, trajs_1p = patch_scan(cfg)

    eta_sub = round(0.50 * eta_star_net, 4)
    print(f"  Full 7,104-Patch 2013-2050 Network Scan (eta_star_net={eta_star_net:.4f}, runs: {eta_sub}, 0.35, 1.00 [reference], 4.00)...")
    sim50 = np.load(REF / "baseline.npz")
    p_init_2013 = sim50["p_init_2013"]

    net_runs = {
        "1.00": {
            "eta_R": 1.00,
            "years": sim50["years"].astype(int).tolist(),
            "mean_Ntot": sim50["snap_N_tot"].mean(axis=1).tolist(),
            "mean_I": sim50["snap_I_tot"].mean(axis=1).tolist(),
            "mean_prev_i": sim50["snap_prev_i"].mean(axis=1).tolist(),
            "mean_prev_a20": sim50["snap_prev_i_a20"].mean(axis=1).tolist(),
            "mean_P": sim50["snap_P"].mean(axis=1).tolist(),
        }
    }

    sol_template = solver.Solver(params=model.P, Mt=24, mode="hybrid", a_split=40.0, spatial=True)
    for key_lbl, eta in [("sub", eta_sub), ("0.35", 0.35), ("4.00", 4.00)]:
        t0 = time.time()
        P_e = replace(model.P, eta_R=eta)
        sol_e = solver.Solver(params=P_e, Mt=24, mode="hybrid", a_split=40.0, spatial=True)
        sol_e.k_ffts = sol_template.k_ffts
        st0 = sol_e.init_from_empirical_field(p_init_2013)
        res_e = sol_e.run(st0, years=38, record_monthly_last_k_years=1, record_annual_snapshots=True)
        sn = res_e["annual_snapshots"]
        net_runs[key_lbl] = {
            "eta_R": float(eta),
            "years": np.arange(2013, 2051, dtype=int).tolist(),
            "mean_Ntot": [float(x["N_tot"].mean()) for x in sn],
            "mean_I": [float(x["I_tot"].mean()) for x in sn],
            "mean_prev_i": [float(x["prev_i"].mean()) for x in sn],
            "mean_prev_a20": [float(x["prev_i_a20"].mean()) for x in sn],
            "mean_P": [float(x["P"].mean()) for x in sn],
        }
        print(f"    Network eta_R={eta:.4f} (2013-2050, {time.time()-t0:.1f}s): "
              f"2050 N={net_runs[key_lbl]['mean_Ntot'][-1]:.1f}, prev_a20={net_runs[key_lbl]['mean_prev_a20'][-1]*100:.2f}%")

    return {
        "T0_core_per": T0_core,
        "R0_core_per": R0_core,
        "N0_core_e0": N0_core,
        "eta_star_core_per": eta_star_core,
        "R0_net_per": R0_net,
        "eta_star_net": eta_star_net,
        "eta_sub_run": eta_sub,
        "single_patch_scan": rows_1p,
        "single_patch_trajectories_600yr": trajs_1p,
        "network_runs_2013_2050": net_runs,
    }


def partial_rank_corr(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, p = X.shape
    Xr = np.column_stack([rankdata(X[:, j]) for j in range(p)])
    yr = rankdata(y)
    prcc = np.zeros(p, dtype=np.float64)
    pvals = np.zeros(p, dtype=np.float64)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        Z = np.column_stack([np.ones(n), Xr[:, others]])
        bx, *_ = np.linalg.lstsq(Z, Xr[:, j], rcond=None)
        by, *_ = np.linalg.lstsq(Z, yr, rcond=None)
        rx = Xr[:, j] - Z @ bx
        ry = yr - Z @ by
        denom = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
        r = float(np.sum(rx * ry) / max(denom, 1e-12))
        prcc[j] = r
        df = n - p - 1
        t_stat = r * np.sqrt(df / max(1.0 - r * r, 1e-12))
        pvals[j] = float(2.0 * t_dist.sf(abs(t_stat), df))
    return prcc, pvals


def _run_prcc_batch_worker(
    args: tuple[list[str], np.ndarray, float, dict[str, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    names, mults_batch, N0_ref, e0_core = args
    nb = mults_batch.shape[0]
    out_prev = np.zeros(nb, dtype=np.float64)
    out_Nret = np.zeros(nb, dtype=np.float64)
    out_logP = np.zeros(nb, dtype=np.float64)
    for s_idx in range(nb):
        kw = {}
        for j, nm in enumerate(names):
            fac = float(mults_batch[s_idx, j])
            if nm == "delta_mu_i_scale":
                kw["delta_mu_i"] = float(model.P.delta_mu_i * fac)
                kw["delta_mu_i_J"] = float(model.P.delta_mu_i_J * fac)
            elif nm == "delta_p_scale":
                kw["delta_p_0"] = float(model.P.delta_p_0 * fac)
                kw["delta_p_slope"] = float(model.P.delta_p_slope * fac)
            else:
                kw[nm] = float(getattr(model.P, nm) * fac)
        P_s = replace(model.P, **kw)
        sol_s = solver.Solver(params=P_s, Mt=24, mode="hybrid", a_split=40.0, spatial=False, q_hom=(0.80, 0.50))
        st_s = sol_s.init_from_empirical_field(np.array([0.25], dtype=np.float64), base_e0_state=e0_core)
        res_s = sol_s.run(st_s, years=26, record_monthly_last_k_years=1, record_annual_snapshots=True, use_torch=False)
        sn_end = res_s["annual_snapshots"][-1]
        out_prev[s_idx] = float(sn_end["prev_i_a20"][0])
        out_Nret[s_idx] = float(sn_end["N_tot"][0]) / N0_ref
        out_logP[s_idx] = np.log10(max(float(sn_end["P"][0]), 1.0))
    return out_prev, out_Nret, out_logP


def _compute_spatial_kernel_R0_sensitivity() -> dict[str, object]:
    t0 = time.time()
    net = np.load(DATA / "network.npz")
    e0 = np.load(DATA / "orbit.npz")
    act = net["active_mask"].astype(bool)
    qe_2d = net["qe_grid"].astype(np.float64)
    bJ_star = e0["bJ_star"].astype(np.float64)
    Ny, Nx = act.shape
    Mt = bJ_star.shape[0]
    P0 = model.P
    dt_p = P0.T / Mt
    t_sub = np.arange(Mt, dtype=np.float64) * dt_p
    age_p = np.arange(0.0, P0.a_max + 0.5 * dt_p, dt_p)
    n_ages = len(age_p)

    wb_s = model.von_mises_window(t_sub, P0.t_peak_b, P0.kappa_win_b, P0.eps_0)
    t_fine = np.linspace(0.0, P0.T, 2400, endpoint=False)
    ker_fine = P0.mu_R / (1.0 - np.exp(-P0.mu_R * P0.T)) * np.exp(-P0.mu_R * t_fine) * (P0.T / 2400)
    wa_fine = model.von_mises_window(t_fine, P0.t_peak_a, P0.kappa_win_a, P0.eps_0)
    twa_s = np.real(np.fft.ifft(np.fft.fft(ker_fine) * np.fft.fft(wa_fine)))[::100]
    wP_s = wb_s * twa_s
    dp_fac_s = model.cos_forcing(t_sub, 1.0, P0.amp_deltap, P0.t_peak_deltap)
    beta_fac_s = model.cos_forcing(t_sub, 1.0, P0.amp_beta, P0.t_peak_beta)
    muJ_fac_s = model.cos_forcing(t_sub, 1.0, P0.amp_mu_J, P0.t_peak_mu_J)
    mu_a_part = P0.delta_mu_J / (1.0 + age_p / P0.a_mu)
    alpha_p = P0.alpha_max * (age_p ** 2) / (age_p ** 2 + P0.a_alpha_half ** 2)
    beta_p = P0.beta_max_bar * age_p / (age_p + P0.a_beta_half)
    dmu_i_p = model.delta_mu_i_age(age_p, P0)

    pi_s_mat = np.ones((Mt, n_ages), dtype=np.float64)
    for k in range(n_ages - 1):
        m_idx = (np.arange(Mt) + k) % Mt
        m_next = (np.arange(Mt) + k + 1) % Mt
        mu_mid = P0.mu_0 + 0.5 * (mu_a_part[k] * muJ_fac_s[m_idx] + mu_a_part[k + 1] * muJ_fac_s[m_next])
        pi_s_mat[:, k + 1] = pi_s_mat[:, k] * np.exp(-mu_mid * dt_p)

    V_e = np.zeros((Mt, Mt, n_ages), dtype=np.float64)
    V_i = np.zeros((Mt, Mt, n_ages), dtype=np.float64)
    m_all = np.arange(Mt)
    m1_all = (m_all + 1) % Mt
    r_eye = np.eye(Mt, dtype=np.float64)
    for k in range(n_ages - 2, -1, -1):
        r_in = alpha_p[k + 1] * dt_p * r_eye[:, m1_all]
        mu_s_mid = P0.mu_0 + 0.5 * (mu_a_part[k] * muJ_fac_s[m_all] + mu_a_part[k + 1] * muJ_fac_s[m1_all])
        me = mu_s_mid + P0.delta_mu_e + P0.gamma_rate
        mi = mu_s_mid + 0.5 * (dmu_i_p[k] + dmu_i_p[k + 1])
        ee = np.exp(-me * dt_p)[None, :]
        ei = np.exp(-mi * dt_p)[None, :]
        tr = (P0.gamma_rate * dt_p * ee[0] * model.phi1_scalar_or_arr((me - mi) * dt_p))[None, :]
        Vi_next = V_i[:, m1_all, k + 1] + r_in
        V_i[:, :, k] = ei * Vi_next
        V_e[:, :, k] = ee * V_e[:, m1_all, k + 1] + tr * Vi_next
    W = np.zeros((Mt, Mt, Mt), dtype=np.float64)
    for mb in range(Mt):
        for m_inf in range(Mt):
            ks = np.arange((m_inf - mb) % Mt, n_ages, Mt)
            w_k = np.full(len(ks), dt_p)
            if ks[0] == 0:
                w_k[0] = 0.5 * dt_p
            b_vals = beta_p[ks] * beta_fac_s[m_inf] * pi_s_mat[mb, ks]
            W[mb, m_inf, :] = (V_e[:, m_inf, ks] @ (w_k * b_vals))

    dp_base = np.where(act, P0.delta_p_0 + P0.delta_p_slope * (1.0 - qe_2d), 1.0)
    a_step = np.zeros((Mt, Ny, Nx), dtype=np.float64)
    b_step = np.zeros((Mt, Ny, Nx), dtype=np.float64)
    for m in range(Mt):
        m1 = (m + 1) % Mt
        r_mid = dp_base * 0.5 * (dp_fac_s[m] + dp_fac_s[m1])
        a_step[m] = np.exp(-r_mid * dt_p)
        b_step[m] = (1.0 - a_step[m]) / np.maximum(r_mid, 1e-12)
    prod_a = np.prod(a_step, axis=0)
    mask_e = act & (qe_2d > 0.0)

    def eval_r0(u_a_val: float, u_b_val: float) -> float:
        ka_fft = model.make_toeplitz_fft(Ny, Nx, u_a_val, P0.p_a)[0]
        kb_fft = model.make_toeplitz_fft(Ny, Nx, u_b_val, P0.p_b)[0]
        vp = np.where(mask_e, 1.0, 0.0)[None, :, :] * np.ones((Mt, 1, 1))
        vp /= np.linalg.norm(vp)
        R0 = 0.0
        for _ in range(50):
            F_a = np.einsum("bio,byx,iyx->oyx", W, bJ_star, vp, optimize=True) * qe_2d[None, :, :]
            src_p = np.zeros_like(F_a)
            for m in range(Mt):
                ka_f = model.apply_toeplitz(ka_fft, F_a[m], act)
                src_p[m] = wP_s[m] * model.apply_toeplitz(kb_fft, P0.eta_R * qe_2d * ka_f, act)
            cur = np.zeros((Ny, Nx), dtype=np.float64)
            for m in range(Mt):
                f_mid = 0.5 * (src_p[m] + src_p[(m + 1) % Mt])
                cur = a_step[m] * cur + b_step[m] * f_mid
            y = np.zeros((Mt, Ny, Nx), dtype=np.float64)
            y[0] = cur / np.maximum(1.0 - prod_a, 1e-15)
            for m in range(Mt - 1):
                f_mid = 0.5 * (src_p[m] + src_p[m + 1])
                y[m + 1] = a_step[m] * y[m] + b_step[m] * f_mid
            nvp = np.where(mask_e[None, :, :], y, 0.0)
            R0 = float(np.linalg.norm(nvp))
            vp = nvp / max(R0, 1e-15)
        return R0

    r0_base = eval_r0(P0.u_a, P0.u_b)
    res = {
        "R0_baseline": r0_base,
        "u_a_minus20": eval_r0(P0.u_a * 0.80, P0.u_b),
        "u_a_plus20": eval_r0(P0.u_a * 1.20, P0.u_b),
        "u_b_minus20": eval_r0(P0.u_a, P0.u_b * 0.80),
        "u_b_plus20": eval_r0(P0.u_a, P0.u_b * 1.20),
    }
    res["u_a_pct_range"] = [
        round((res["u_a_minus20"] / r0_base - 1.0) * 100.0, 2),
        round((res["u_a_plus20"] / r0_base - 1.0) * 100.0, 2),
    ]
    res["u_b_pct_range"] = [
        round((res["u_b_minus20"] / r0_base - 1.0) * 100.0, 2),
        round((res["u_b_plus20"] / r0_base - 1.0) * 100.0, 2),
    ]
    print(
        f"    [Kernel R0 Sensitivity] base={r0_base:.2f} | "
        f"u_a(+-20%): {res['u_a_minus20']:.2f}..{res['u_a_plus20']:.2f} ({res['u_a_pct_range']}%) | "
        f"u_b(+-20%): {res['u_b_minus20']:.2f}..{res['u_b_plus20']:.2f} ({res['u_b_pct_range']}%) "
        f"in {time.time()-t0:.1f}s"
    )
    return res


def sensitivity(n_samples: int = 500) -> dict[str, object]:
    print(f"  Global LHS/PRCC Sensitivity Analysis (N={n_samples} samples, +-20%, 11 params, 26-yr 2025-2050 horizon)...")
    names = [
        "gamma_0_bar", "eta_R", "beta_max_bar", "alpha_max",
        "delta_mu_i_scale", "kappa_i", "kappa_R", "C_crit",
        "gamma_rate", "delta_p_scale", "tau_m",
    ]
    labels = [
        r"Germination $\bar{\gamma}_0$", r"Relay gain $\eta_R$", r"Infection rate $\bar{\beta}_{\max}$",
        r"Spore release $\alpha_{\max}$", r"Sympt. removal $\Delta\mu_i(a)$", r"Fecundity ret. $\kappa_i$",
        r"Relay sat. $\kappa_R$", r"Allee $C_{\mathrm{crit}}$",
        r"Latent prog. $\gamma$", r"Spore decay $\delta_p$", r"Maturation $\tau_m$",
    ]
    sampler = qmc.LatinHypercube(d=len(names), seed=2026)
    mults = 0.80 + 0.40 * sampler.random(n=n_samples)

    e0_core, _ = _converged_core_e0_state((0.80, 0.50))
    N0_ref = float(e0_core["s"].sum() + e0_core["s_t"][0])

    t0 = time.time()
    out_prev, out_Nret, out_logP = _run_prcc_batch_worker((names, mults, N0_ref, e0_core))
    np.savez_compressed(OUT / 'lhs.npz', multipliers=mults, prevalence=out_prev,
                        retention=out_Nret, logP=out_logP)

    pr_prev, pv_prev = partial_rank_corr(mults, out_prev)
    pr_Nret, pv_Nret = partial_rank_corr(mults, out_Nret)
    pr_logP, pv_logP = partial_rank_corr(mults, out_logP)
    df = n_samples - len(names) - 1
    t_crit_01 = float(t_dist.ppf(0.995, df))
    r_crit_01 = float(t_crit_01 / np.sqrt(t_crit_01 * t_crit_01 + df))
    print(f"    LHS {n_samples} runs (26 yr) completed in {time.time()-t0:.1f}s (p<0.01 |PRCC| > {r_crit_01:.3f})")
    for j, nm in enumerate(names):
        print(f"    PRCC[{nm:16s}]: prev_a20={pr_prev[j]:+.3f}(p={pv_prev[j]:.2e}) | N_ret={pr_Nret[j]:+.3f}(p={pv_Nret[j]:.2e})")

    ker_sens = _compute_spatial_kernel_R0_sensitivity()
    return {
        "param_names": names,
        "param_labels": labels,
        "n_samples": n_samples,
        "horizon_years": "2025-2050 (26 yr)",
        "N0_ref_core": N0_ref,
        "r_crit_p001": r_crit_01,
        "prcc_prev": pr_prev.tolist(), "p_prev": pv_prev.tolist(),
        "prcc_N_ret": pr_Nret.tolist(), "p_N_ret": pv_Nret.tolist(),
        "prcc_logP": pr_logP.tolist(), "p_logP": pv_logP.tolist(),
        "spatial_kernel_R0_sensitivity": ker_sens,
    }


def _build_control_masks(net: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    act = net["active_mask"].astype(bool)
    ref_2d = net["refugia_mask"].astype(bool)
    qe_2d = net["qe_grid"].astype(np.float64)
    masks_2d: dict[str, np.ndarray] = {
        "ref_ring0": ref_2d.copy(),
        "core_ge0p45": act & (qe_2d >= 0.45),
        "low_le0p25": act & (qe_2d <= 0.25),
    }
    cur = ref_2d.copy()
    for k in range(1, 6):
        cur = binary_dilation(cur) & act
        masks_2d[f"ref_ring{k}"] = cur.copy()
    return masks_2d


def _compute_controlled_R0_map(jobs: list[dict]) -> dict[str, float]:
    t0 = time.time()
    net = np.load(DATA / "network.npz")
    e0 = np.load(DATA / "orbit.npz")
    act = net["active_mask"].astype(bool)
    qe_base = net["qe_grid"].astype(np.float64)
    bJ_star = e0["bJ_star"].astype(np.float64)
    Ny, Nx = act.shape
    Mt = bJ_star.shape[0]
    P0 = model.P
    dt_p = P0.T / Mt
    t_sub = np.arange(Mt, dtype=np.float64) * dt_p
    age_p = np.arange(0.0, P0.a_max + 0.5 * dt_p, dt_p)
    n_ages = len(age_p)
    masks_2d = _build_control_masks(net)

    k_ffts = {
        nm: model.make_toeplitz_fft(Ny, Nx, u, p)[0]
        for nm, u, p in [("K_a", P0.u_a, P0.p_a), ("K_b", P0.u_b, P0.p_b)]
    }
    wb_s = model.von_mises_window(t_sub, P0.t_peak_b, P0.kappa_win_b, P0.eps_0)
    t_fine = np.linspace(0.0, P0.T, 2400, endpoint=False)
    ker_fine = P0.mu_R / (1.0 - np.exp(-P0.mu_R * P0.T)) * np.exp(-P0.mu_R * t_fine) * (P0.T / 2400)
    wa_fine = model.von_mises_window(t_fine, P0.t_peak_a, P0.kappa_win_a, P0.eps_0)
    twa_s = np.real(np.fft.ifft(np.fft.fft(ker_fine) * np.fft.fft(wa_fine)))[::100]
    wP_s = wb_s * twa_s
    dp_fac_s = model.cos_forcing(t_sub, 1.0, P0.amp_deltap, P0.t_peak_deltap)
    beta_fac_s = model.cos_forcing(t_sub, 1.0, P0.amp_beta, P0.t_peak_beta)
    muJ_fac_s = model.cos_forcing(t_sub, 1.0, P0.amp_mu_J, P0.t_peak_mu_J)
    mu_a_part = P0.delta_mu_J / (1.0 + age_p / P0.a_mu)
    alpha_p = P0.alpha_max * (age_p ** 2) / (age_p ** 2 + P0.a_alpha_half ** 2)

    pi_s_mat = np.ones((Mt, n_ages), dtype=np.float64)
    for k in range(n_ages - 1):
        m_idx = (np.arange(Mt) + k) % Mt
        m_next = (np.arange(Mt) + k + 1) % Mt
        mu_mid = P0.mu_0 + 0.5 * (mu_a_part[k] * muJ_fac_s[m_idx] + mu_a_part[k + 1] * muJ_fac_s[m_next])
        pi_s_mat[:, k + 1] = pi_s_mat[:, k] * np.exp(-mu_mid * dt_p)

    W_cache: dict[tuple[bool, float], np.ndarray] = {}

    def get_W(use_s2: bool, u_rog: float) -> np.ndarray:
        key = (bool(use_s2), round(float(u_rog), 6))
        if key in W_cache:
            return W_cache[key]
        Pm = replace(
            P0,
            beta_max_bar=P0.beta_max_bar * 0.55,
            delta_mu_i=P0.delta_mu_i * 0.70,
            delta_mu_i_J=P0.delta_mu_i_J * 0.70,
            kappa_i=0.35,
        ) if use_s2 else P0
        beta_p = Pm.beta_max_bar * age_p / (age_p + Pm.a_beta_half)
        dmu_i_p = model.delta_mu_i_age(age_p, Pm) + np.where(age_p >= 20.0, u_rog, 0.0)
        V_e = np.zeros((Mt, Mt, n_ages), dtype=np.float64)
        V_i = np.zeros((Mt, Mt, n_ages), dtype=np.float64)
        m_all = np.arange(Mt)
        m1_all = (m_all + 1) % Mt
        r_eye = np.eye(Mt, dtype=np.float64)
        for k in range(n_ages - 2, -1, -1):
            r_in = alpha_p[k + 1] * dt_p * r_eye[:, m1_all]
            mu_s_mid = Pm.mu_0 + 0.5 * (mu_a_part[k] * muJ_fac_s[m_all] + mu_a_part[k + 1] * muJ_fac_s[m1_all])
            me = mu_s_mid + Pm.delta_mu_e + Pm.gamma_rate
            mi = mu_s_mid + 0.5 * (dmu_i_p[k] + dmu_i_p[k + 1])
            ee = np.exp(-me * dt_p)[None, :]
            ei = np.exp(-mi * dt_p)[None, :]
            tr = (Pm.gamma_rate * dt_p * ee[0] * model.phi1_scalar_or_arr((me - mi) * dt_p))[None, :]
            Vi_next = V_i[:, m1_all, k + 1] + r_in
            V_i[:, :, k] = ei * Vi_next
            V_e[:, :, k] = ee * V_e[:, m1_all, k + 1] + tr * Vi_next
        W = np.zeros((Mt, Mt, Mt), dtype=np.float64)
        for mb in range(Mt):
            for m_inf in range(Mt):
                ks = np.arange((m_inf - mb) % Mt, n_ages, Mt)
                w_k = np.full(len(ks), dt_p)
                if ks[0] == 0:
                    w_k[0] = 0.5 * dt_p
                b_vals = beta_p[ks] * beta_fac_s[m_inf] * pi_s_mat[mb, ks]
                W[mb, m_inf, :] = (V_e[:, m_inf, ks] @ (w_k * b_vals))
        W_cache[key] = W
        return W

    def solve_ode_circle(forcing_mt: np.ndarray, rate_base: np.ndarray) -> np.ndarray:
        a_step = np.zeros((Mt, Ny, Nx), dtype=np.float64)
        b_step = np.zeros((Mt, Ny, Nx), dtype=np.float64)
        for m in range(Mt):
            m1 = (m + 1) % Mt
            r_mid = rate_base * 0.5 * (dp_fac_s[m] + dp_fac_s[m1])
            a_step[m] = np.exp(-r_mid * dt_p)
            b_step[m] = (1.0 - a_step[m]) / np.maximum(r_mid, 1e-12)
        prod_a = np.prod(a_step, axis=0)
        y = np.zeros((Mt, Ny, Nx), dtype=np.float64)
        cur = np.zeros((Ny, Nx), dtype=np.float64)
        for m in range(Mt):
            f_mid = 0.5 * (forcing_mt[m] + forcing_mt[(m + 1) % Mt])
            cur = a_step[m] * cur + b_step[m] * f_mid
        y[0] = cur / np.maximum(1.0 - prod_a, 1e-15)
        for m in range(Mt - 1):
            f_mid = 0.5 * (forcing_mt[m] + forcing_mt[m + 1])
            y[m + 1] = a_step[m] * y[m] + b_step[m] * f_mid
        return y

    out_r0: dict[str, float] = {}
    for jb in jobs:
        W = get_W(jb["use_s2"], jb["u_rog"])
        qe_2d = qe_base.copy()
        eta_2d = np.full((Ny, Nx), P0.eta_R, dtype=np.float64)
        if jb["eta_mask"] is not None:
            eta_2d = np.where(masks_2d[jb["eta_mask"]], P0.eta_R * jb["eta_factor"], eta_2d)
        if jb["qe_zero_mask"] is not None:
            qe_2d = np.where(masks_2d[jb["qe_zero_mask"]], 0.0, qe_2d)
        dp_base = np.where(act, P0.delta_p_0 + P0.delta_p_slope * (1.0 - qe_2d), 1.0)
        mask_e = act & (qe_2d > 0.0)
        vp = np.where(mask_e, 1.0, 0.0)[None, :, :] * np.ones((Mt, 1, 1))
        vp /= np.linalg.norm(vp)
        R0 = 0.0
        for _ in range(50):
            F_a = np.einsum("bio,byx,iyx->oyx", W, bJ_star, vp, optimize=True) * qe_2d[None, :, :]
            src_p = np.zeros_like(F_a)
            for m in range(Mt):
                ka_f = model.apply_toeplitz(k_ffts["K_a"], F_a[m], act)
                src_p[m] = wP_s[m] * model.apply_toeplitz(k_ffts["K_b"], eta_2d * qe_2d * ka_f, act)
            nvp = solve_ode_circle(src_p, dp_base)
            nvp = np.where(mask_e[None, :, :], nvp, 0.0)
            R0 = float(np.linalg.norm(nvp))
            vp = nvp / max(R0, 1e-15)
        out_r0[jb["name"]] = R0
    print(f"    Computed {len(out_r0)} controlled R_0^per[E_0^+] values (50 iters) in {time.time()-t0:.1f}s")
    return out_r0


def _run_single_control_worker(job: dict) -> tuple[str, dict]:
    t0 = time.time()

    ck24 = np.load(OUT / "checkpoint.npz")
    net = np.load(DATA / "network.npz")
    act = net["active_mask"].astype(bool)
    refugia = net["refugia_mask"].astype(bool)[act]
    zones = survey.assign_5zones(net["patch_lat"], net["patch_lon"])
    z4_mask = zones == "Z4_CS_ID_Salmon_Sawtooth"
    z5_mask = zones == "Z5_GYE_Core"
    masks_2d = _build_control_masks(net)

    st24 = {
        "s": ck24["final_s"], "e": ck24["final_e"], "i": ck24["final_i"],
        "s_t": ck24["final_s_t"], "e_t": ck24["final_e_t"], "i_t": ck24["final_i_t"],
        "S": ck24["final_S"], "P": ck24["final_P"],
    }

    P_mod = model.P
    if job["use_s2"]:
        P_mod = replace(
            P_mod,
            beta_max_bar=P_mod.beta_max_bar * 0.55,
            delta_mu_i=P_mod.delta_mu_i * 0.70,
            delta_mu_i_J=P_mod.delta_mu_i_J * 0.70,
            kappa_i=0.35,
        )
    u_rog = float(job["u_rog"])
    if u_rog > 0.0:
        P_mod = replace(P_mod, delta_mu_i=P_mod.delta_mu_i + u_rog)

    sol_c = solver.Solver(params=P_mod, Mt=24, mode="hybrid", a_split=40.0, spatial=True)
    if u_rog > 0.0:
        sol_c.dmu_i_v = sol_c.dmu_i_v + np.where(sol_c.is_ge20, 0.0, -u_rog)

    # This count describes the local mask only, not network-wide interventions.
    n_treated = 0
    if job["eta_mask"] is not None:
        m1d = masks_2d[job["eta_mask"]][act]
        sol_c.eta_R_vec = np.where(m1d, P_mod.eta_R * float(job["eta_factor"]), sol_c.eta_R_vec)
        n_treated = int((m1d & (~refugia)).sum()) if job["eta_mask"].startswith("ref_ring") else int(m1d.sum())
    if job["qe_zero_mask"] is not None:
        m1d = masks_2d[job["qe_zero_mask"]][act]
        sol_c.qe = np.where(m1d, 0.0, sol_c.qe)
        sol_c.dp_vec = P_mod.delta_p_0 + P_mod.delta_p_slope * (1.0 - sol_c.qe)
        n_treated = int((m1d & (~refugia)).sum()) if job["qe_zero_mask"].startswith("ref_ring") else int(m1d.sum())

    res_c = sol_c.run(st24, years=26, record_monthly_last_k_years=1, record_annual_snapshots=True)
    sn = res_c["annual_snapshots"]
    Nc = np.array([x["N_tot"] for x in sn])
    Sc = np.array([x["S_tot"] for x in sn])
    Ic = np.array([x["I_tot"] for x in sn])
    Prc = np.array([x["prev_i_a20"] for x in sn])
    Thc = np.array([x["Theta"] for x in sn])
    regen_series = (Thc >= 0.5).mean(axis=1) * 100.0

    rec = {
        "years": list(range(2025, 2051)),
        "u_rog_ge20": u_rog,
        "ring_k": job.get("ring_k"),
        "width_km": job.get("width_km"),
        "local_mask_count": n_treated,
        "n_isolated_total": int(masks_2d[job["eta_mask"]].sum()) if (job["eta_mask"] and job["eta_factor"] == 0.0)
        else (int(masks_2d[job["qe_zero_mask"]].sum()) if job["qe_zero_mask"] else int(refugia.sum())),
        "local_mask_pct": round(100.0 * n_treated / float(act.sum()), 2),
        "mean_Ntot": Nc.mean(axis=1).tolist(),
        "mean_Stot": Sc.mean(axis=1).tolist(),
        "mean_I": Ic.mean(axis=1).tolist(),
        "mean_prev_a20": Prc.mean(axis=1).tolist(),
        "regen_pct": regen_series.tolist(),
        "refugia_Ntot": Nc[:, refugia].mean(axis=1).tolist(),
        "refugia_prev_a20": Prc[:, refugia].mean(axis=1).tolist(),
        "Z4_Ntot": Nc[:, z4_mask].mean(axis=1).tolist(),
        "Z4_prev_a20": Prc[:, z4_mask].mean(axis=1).tolist(),
        "Z5_Ntot": Nc[:, z5_mask].mean(axis=1).tolist(),
        "Z5_prev_a20": Prc[:, z5_mask].mean(axis=1).tolist(),
        "end_mean_Ntot": float(Nc[-1].mean()),
        "end_mean_Stot": float(Sc[-1].mean()),
        "end_mean_I": float(Ic[-1].mean()),
        "end_mean_prev_a20": float(Prc[-1].mean()),
        "end_regen_pct": float(regen_series[-1]),
        "end_refugia_Ntot": float(Nc[-1, refugia].mean()),
        "end_refugia_prev_a20": float(Prc[-1, refugia].mean()),
        "end_Z4_Ntot": float(Nc[-1, z4_mask].mean()),
        "end_Z4_prev_a20": float(Prc[-1, z4_mask].mean()),
        "end_Z5_Ntot": float(Nc[-1, z5_mask].mean()),
        "end_Z5_prev_a20": float(Prc[-1, z5_mask].mean()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return job["name"], rec


def management() -> dict[str, object]:
    ck24 = np.load(OUT / "checkpoint.npz")
    net = np.load(DATA / "network.npz")
    act = net["active_mask"].astype(bool)
    refugia = net["refugia_mask"].astype(bool)[act]
    zones = survey.assign_5zones(net["patch_lat"], net["patch_lon"])
    z4_mask = zones == "Z4_CS_ID_Salmon_Sawtooth"
    z5_mask = zones == "Z5_GYE_Core"

    sol0 = solver.Solver(params=model.P, Mt=24, mode="hybrid", a_split=40.0, spatial=True)
    s24, e24, i24 = ck24["final_s"], ck24["final_e"], ck24["final_i"]
    st_s24, st_e24, st_i24 = ck24["final_s_t"], ck24["final_e_t"], ck24["final_i_t"]
    S24_tree = s24.sum(axis=0) + st_s24
    I24_tree = i24.sum(axis=0) + st_i24
    N24_tree = S24_tree + (e24.sum(axis=0) + st_e24) + I24_tree
    m20 = sol0.is_ge20
    n20_24 = (s24[m20] + e24[m20] + i24[m20]).sum(axis=0) + st_s24 + st_e24 + st_i24
    i20_24 = i24[m20].sum(axis=0) + st_i24
    prev20_24 = np.where(n20_24 > 1e-8, i20_24 / np.maximum(n20_24, 1e-8), 0.0)
    raw_f24 = sol0.phi_v @ (s24 + model.P.kappa_e * e24 + model.P.kappa_i * i24) + model.P.phi_0 * (
        st_s24 + model.P.kappa_e * st_e24 + model.P.kappa_i * st_i24
    )
    C24 = sol0.c0 * model.P.b_0 * raw_f24
    Cn24 = C24 ** model.P.n_H
    Cnc = model.P.C_crit ** model.P.n_H
    Th24 = (model.P.theta_0 * Cnc + Cn24) / (Cnc + Cn24)
    start_2024 = {
        "mean_Ntot": float(N24_tree.mean()),
        "mean_Stot": float(S24_tree.mean()),
        "mean_I": float(I24_tree.mean()),
        "mean_prev_a20": float(prev20_24.mean()),
        "regen_pct": float((Th24 >= 0.5).mean() * 100.0),
        "refugia_Ntot": float(N24_tree[refugia].mean()),
        "refugia_prev_a20": float(prev20_24[refugia].mean()),
        "Z4_Ntot": float(N24_tree[z4_mask].mean()),
        "Z4_prev_a20": float(prev20_24[z4_mask].mean()),
        "Z5_Ntot": float(N24_tree[z5_mask].mean()),
        "Z5_prev_a20": float(prev20_24[z5_mask].mean()),
    }

    patch_step_km = 0.5 * (model.DX_KM + model.DY_KM)

    def mk_job(name, use_s2=False, u_rog=0.0, eta_mask=None, eta_factor=1.0, qe_zero_mask=None, ring_k=None):
        return {
            "name": name,
            "use_s2": use_s2,
            "u_rog": u_rog,
            "eta_mask": eta_mask,
            "eta_factor": eta_factor,
            "qe_zero_mask": qe_zero_mask,
            "ring_k": ring_k,
            "width_km": round(ring_k * patch_step_km, 1) if ring_k is not None else None,
        }

    jobs = [
        mk_job("S0_StatusQuo", ring_k=0),
        mk_job("S1_RibesSuppression", eta_mask="core_ge0p45", eta_factor=0.30),
        mk_job("S2_GeneticResistance", use_s2=True),
        mk_job("S3a_RoguingMod", u_rog=0.25),
        mk_job("S3b_RoguingHigh", u_rog=0.50),
        mk_job("S4a_RefugiaBuffer3", eta_mask="ref_ring3", eta_factor=0.0, ring_k=3),
        mk_job("S4b_CoreIsolation", eta_mask="core_ge0p45", eta_factor=0.0),
        mk_job("S5a_Integrated_S1_S2", use_s2=True, eta_mask="core_ge0p45", eta_factor=0.30),
        mk_job("S5b_Integrated_S2_S3a", use_s2=True, u_rog=0.25),

        mk_job("Rog_u0p10", u_rog=0.10),
        mk_job("Rog_u0p18", u_rog=0.18),
        mk_job("Rog_u0p38", u_rog=0.38),

        mk_job("Buf_RefRing1", eta_mask="ref_ring1", eta_factor=0.0, ring_k=1),
        mk_job("Buf_RefRing2", eta_mask="ref_ring2", eta_factor=0.0, ring_k=2),
        mk_job("Buf_RefRing5", eta_mask="ref_ring5", eta_factor=0.0, ring_k=5),
        mk_job("Buf_RefRing3_qe0", qe_zero_mask="ref_ring3", ring_k=3),
        mk_job("Buf_LowHaz_Scattered", eta_mask="low_le0p25", eta_factor=0.0),
    ]

    r0_map = _compute_controlled_R0_map(jobs)

    scen: dict[str, object] = {"_start_2024": start_2024, "_patch_step_km": round(patch_step_km, 2)}
    # Run serially so the spatial simulations do not compete for memory.
    results_by_name = {}
    for job in jobs:
        nm, rec = _run_single_control_worker(job)
        rec['R0_ctrl_per'] = float(r0_map[nm])
        results_by_name[nm] = rec
        print('Completed', nm, flush=True)

    for jb in jobs:
        scen[jb["name"]] = results_by_name[jb["name"]]

    scen["_roguing_sweep_keys"] = ["S0_StatusQuo", "Rog_u0p10", "Rog_u0p18", "S3a_RoguingMod", "Rog_u0p38", "S3b_RoguingHigh"]
    scen["_buffer_ring_keys"] = ["S0_StatusQuo", "Buf_RefRing1", "Buf_RefRing2", "S4a_RefugiaBuffer3", "Buf_RefRing5"]
    return scen


def _run_delayed_control_worker(job: dict) -> tuple[str, dict]:
    t0 = time.time()

    net = np.load(DATA / "network.npz")
    act = net["active_mask"].astype(bool)
    masks_2d = _build_control_masks(net)

    P_mod = model.P
    if job["use_s2"]:
        P_mod = replace(
            P_mod,
            beta_max_bar=P_mod.beta_max_bar * 0.55,
            delta_mu_i=P_mod.delta_mu_i * 0.70,
            delta_mu_i_J=P_mod.delta_mu_i_J * 0.70,
            kappa_i=0.35,
        )
    u_rog = float(job["u_rog"])
    if u_rog > 0.0:
        P_mod = replace(P_mod, delta_mu_i=P_mod.delta_mu_i + u_rog)
    sol_c = solver.Solver(params=P_mod, Mt=24, mode="hybrid", a_split=40.0, spatial=True)
    if u_rog > 0.0:
        sol_c.dmu_i_v = sol_c.dmu_i_v + np.where(sol_c.is_ge20, 0.0, -u_rog)
    if job["eta_mask"] is not None:
        m1d = masks_2d[job["eta_mask"]][act]
        sol_c.eta_R_vec = np.where(m1d, P_mod.eta_R * float(job["eta_factor"]), sol_c.eta_R_vec)

    res_c = sol_c.run(job["state_2034"], years=16, record_monthly_last_k_years=1, record_annual_snapshots=True)
    sn = res_c["annual_snapshots"]
    Nc = np.array([x["N_tot"] for x in sn])
    Sc = np.array([x["S_tot"] for x in sn])
    Prc = np.array([x["prev_i_a20"] for x in sn])
    Thc = np.array([x["Theta"] for x in sn])
    regen_series = (Thc >= 0.5).mean(axis=1) * 100.0
    return job["name"], {
        "start_year": 2035,
        "end_mean_Ntot": float(Nc[-1].mean()),
        "end_mean_Stot": float(Sc[-1].mean()),
        "end_mean_prev_a20": float(Prc[-1].mean()),
        "end_regen_pct": float(regen_series[-1]),
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_delayed_start_sensitivity() -> dict[str, dict]:
    print("  Running 10-yr delayed-start (2035-2050) sensitivity for S3a, S4b, S5a...")
    t0 = time.time()
    ck24 = np.load(OUT / "checkpoint.npz")
    st24 = {
        "s": ck24["final_s"], "e": ck24["final_e"], "i": ck24["final_i"],
        "s_t": ck24["final_s_t"], "e_t": ck24["final_e_t"], "i_t": ck24["final_i_t"],
        "S": ck24["final_S"], "P": ck24["final_P"],
    }
    sol0 = solver.Solver(params=model.P, Mt=24, mode="hybrid", a_split=40.0, spatial=True)
    res10 = sol0.run(st24, years=10, record_monthly_last_k_years=1, record_annual_snapshots=True)
    st34 = res10["final_state"]
    sn34 = res10["annual_snapshots"][-1]
    out: dict[str, dict] = {
        "_state_2034_summary": {
            "mean_Ntot": float(sn34["N_tot"].mean()),
            "mean_Stot": float(sn34["S_tot"].mean()),
            "mean_prev_a20": float(sn34["prev_i_a20"].mean()),
            "regen_pct": float((sn34["Theta"] >= 0.5).mean() * 100.0),
        }
    }
    print(
        f"    2034 baseline checkpoint ({time.time()-t0:.1f}s): N={out['_state_2034_summary']['mean_Ntot']:.1f}, "
        f"prev={out['_state_2034_summary']['mean_prev_a20']*100:.2f}%, regen={out['_state_2034_summary']['regen_pct']:.1f}%"
    )
    jobs = [
        {"name": "S3a_Delay10", "use_s2": False, "u_rog": 0.25, "eta_mask": None, "eta_factor": 1.0, "state_2034": st34},
        {"name": "S4b_Delay10", "use_s2": False, "u_rog": 0.0, "eta_mask": "core_ge0p45", "eta_factor": 0.0, "state_2034": st34},
        {"name": "S5a_Delay10", "use_s2": True, "u_rog": 0.0, "eta_mask": "core_ge0p45", "eta_factor": 0.30, "state_2034": st34},
    ]
    for job in jobs:
        nm, rec = _run_delayed_control_worker(job)
        out[nm] = rec
    return out


def figure4(exp2: dict, exp3: dict) -> Path:
    plt.rcParams.update({
        "axes.titlesize": 11.8,
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6), dpi=300)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    plot_equilibria(ax_a, exp2)

    df1 = exp3["single_patch_scan"]
    etas = np.array([r["eta_R"] for r in df1])
    prevs = np.array([r["prev_mean"] * 100.0 for r in df1])
    ns_k = np.array([r["N_mean"] / 1000.0 for r in df1])
    eta_star_c = float(exp3["eta_star_core_per"])
    ax_b2 = ax_b.twinx()
    ax_b2.tick_params(axis="y", labelsize=9.8)
    l1, = ax_b.plot(etas, prevs, color="#dc2626", marker="o", ms=4.2, lw=2.1, label=r"$I/N$ (551–600 yr, %)")
    l2, = ax_b2.plot(etas, ns_k, color="#0f766e", marker="s", ms=4.0, ls="--", lw=1.9, label=r"Host $N$ ($10^3\mathrm{km}^{-2}$)")
    l3 = ax_b.axvline(eta_star_c, color="#1e3a8a", ls=":", lw=2.0, label=rf"$\eta_{{R,\mathrm{{per}}}}^{{*,\mathrm{{core}}}} = {eta_star_c:.4f}$")
    l4 = ax_b.axvline(1.0, color="#64748b", ls="-.", lw=1.5, label=r"Baseline $\eta_R = 1.0$")
    ax_b.axvspan(0.40, 1.70, color="#fee2e2", alpha=0.45)
    ax_b.text(0.84, 4.3, "Low host\ndensity", ha="center", va="center", fontsize=8.6, color="#991b1b", fontweight="bold")
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.010, 1.70)
    ax_b.set_ylim(-0.30, 7.60)
    ax_b2.set_ylim(-0.30 * 34.0 / 7.60, 34.0)
    ax_b.set_xlabel(r"Relay gain $\eta_R$ (log)")
    ax_b.set_ylabel("551–600 yr Mean $I/N$ (%)", color="#b91c1c")
    ax_b2.set_ylabel(r"551–600 yr Mean $N$ ($10^3\;\mathrm{km^{-2}}$)", color="#0f766e")
    ax_b.set_title("(b) Single-patch means (years 551–600)", fontweight="bold", pad=6)
    ax_b.grid(True, which="both", alpha=0.22)
    ax_b.legend([l1, l2, l3, l4], [l1.get_label(), l2.get_label(), l3.get_label(), l4.get_label()],
                loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=8.3, labelspacing=0.28, borderpad=0.30, frameon=True, facecolor="white")

    trajs = exp3["single_patch_trajectories_600yr"]
    tr_end = trajs["0.30"]
    tr_col = trajs["1.00"]
    yrs_600 = np.array(tr_col["years"])
    ax_c2 = ax_c.twinx()
    ax_c2.tick_params(axis="y", labelsize=9.8)
    c1, = ax_c.plot(yrs_600, np.array(tr_col["prev_i"]) * 100.0, color="#dc2626", ls="-", lw=2.2,
                    label=r"$I/N$: $\eta_R=1.0$")
    c2, = ax_c.plot(yrs_600, np.array(tr_end["prev_i"]) * 100.0, color="#dc2626", ls="--", lw=1.9,
                    label=r"$I/N$: $\eta_R=0.30$")
    c3, = ax_c2.plot(yrs_600, np.array(tr_col["N_tot"]) / 1000.0, color="#0f766e", ls="-", lw=2.1,
                     label=r"Host $N$: $\eta_R=1.0$")
    c4, = ax_c2.plot(yrs_600, np.array(tr_end["N_tot"]) / 1000.0, color="#0f766e", ls="--", lw=1.9,
                     label=r"Host $N$: $\eta_R=0.30$")
    ax_c.axvspan(551, 600, color="#cbd5e1", alpha=0.45)
    ax_c.text(575.5, 19.0, "551–600 yr\nwindow", rotation=90, ha="center", va="center", fontsize=8.0, color="#334155", fontweight="bold")
    pk_yr = int(tr_col["prev_peak_yr"])
    pk_val = float(tr_col["prev_peak"]) * 100.0
    ax_c.annotate(f"Peak {pk_val:.1f}% (yr {pk_yr})", xy=(pk_yr, pk_val), xytext=(pk_yr + 72, pk_val + 1.2),
                  fontsize=8.4, color="#991b1b", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.2))
    ax_c.set_xlim(0, 600)
    ax_c.set_ylim(-1.6, 45.0)
    ax_c2.set_ylim(-1.6 * 36.0 / 45.0, 36.0)
    ax_c.set_xlabel("Simulation time (yr)")
    ax_c.set_ylabel(r"Prevalence $I(t)/N(t)$ (%)", color="#b91c1c")
    ax_c2.set_ylabel(r"Host density $N(t)$ ($10^3\;\mathrm{km^{-2}}$)", color="#0f766e")
    ax_c.set_title("(c) Single-patch trajectories", fontweight="bold", pad=8)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend([c1, c2, c3, c4], [c1.get_label(), c2.get_label(), c3.get_label(), c4.get_label()],
                loc="center", bbox_to_anchor=(0.62, 0.43), fontsize=8.0, labelspacing=0.26, borderpad=0.30, frameon=True, facecolor="white")

    nruns = exp3["network_runs_2013_2050"]
    eta_sub = float(exp3["eta_sub_run"])
    eta_net = float(exp3["eta_star_net"])
    R0_net = float(exp3["R0_net_per"])
    style_n = [
        ("sub", "#64748b", "--", rf"$\eta_R={eta_sub:.4f} < \eta_R^{{*,\mathrm{{net}}}}$"),
        ("0.35", "#0284c7", "-", r"$\eta_R=0.35 > \eta_R^{*,\mathrm{net}}$"),
        ("1.00", "#ea580c", "-", rf"$\eta_R=1.00$ Baseline ($R_0={R0_net:.1f}$)"),
        ("4.00", "#b91c1c", "-.", r"$\eta_R=4.00$"),
    ]
    for key, col, ls, lbl in style_n:
        nr = nruns[key]
        ax_d.plot(nr["years"], np.array(nr["mean_prev_a20"]) * 100.0, color=col, ls=ls, lw=2.3, label=lbl)
    ax_d.set_xlim(2013, 2050)
    ax_d.set_ylim(0.0, 68.0)
    ax_d.set_xlabel("Year")
    ax_d.set_ylabel(r"Prevalence $p_{a\geq 20}^{\mathrm{mod}}$ (%)")
    ax_d.set_title(rf"(d) Network trajectories ($\eta_R^{{*,\mathrm{{net}}}}={eta_net:.4f}$)", fontweight="bold", pad=6)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="upper left", fontsize=8.2, labelspacing=0.28, borderpad=0.30, frameon=True, facecolor="white")

    fig.subplots_adjust(left=0.068, right=0.932, top=0.955, bottom=0.068, hspace=0.32, wspace=0.36)
    out_fig = OUT / "figure04.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=300, facecolor="white")
    plt.close(fig)

    return out_fig


def figure10(exp4: dict, exp5: dict) -> Path:
    plt.rcParams.update({
        "axes.titlesize": 10.6,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.9), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes.flatten()

    labels = exp4["param_labels"]
    pr_p = np.array(exp4["prcc_prev"])
    pr_n = np.array(exp4["prcc_N_ret"])
    n_lhs = int(exp4.get("n_samples", 500))
    r_crit = float(exp4.get("r_crit_p001", 0.116))
    order = np.argsort(np.abs(pr_p))
    y_pos = np.arange(len(labels))
    ax_a.barh(y_pos - 0.18, pr_p[order], height=0.35, color="#dc2626", edgecolor="#7f1d1d", label=r"PRCC: 2050 Prev. $p_{a\geq 20}$")
    ax_a.barh(y_pos + 0.18, pr_n[order], height=0.35, color="#0d9488", edgecolor="#134e4a", label=r"PRCC: 2050 Host $N/N_0^*$")
    ax_a.axvline(0.0, color="#0f172a", lw=1.0)
    ax_a.axvline(r_crit, color="#64748b", ls="--", lw=1.0, alpha=0.85)
    ax_a.axvline(-r_crit, color="#64748b", ls="--", lw=1.0, alpha=0.85)
    ax_a.text(-r_crit - 0.04, 0.15, rf"$|r|={r_crit:.3f}$ ($p<0.01$)", fontsize=7.6, color="#475569", ha="right", va="center")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([labels[i] for i in order], fontsize=8.4)
    ax_a.set_xlim(-1.05, 1.05)
    ax_a.set_ylim(-0.65, len(labels) - 0.35)
    ax_a.set_xlabel(rf"Partial Rank Correlation Coefficient (PRCC, $N={n_lhs}$ LHS, 26 yr)", fontsize=9.2)
    ax_a.set_title("(a) Global Sensitivity PRCC at 2050 Horizon (Core Patch)", fontsize=10.2, fontweight="bold", pad=6)
    ax_a.grid(True, axis="x", alpha=0.25)
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=7.9, frameon=True, facecolor="white", framealpha=0.95)

    yrs = exp5["S0_StatusQuo"]["years"]
    st_b = [
        ("S0_StatusQuo", "#475569", "--", 2.2, "S0: Baseline (no added control)"),
        ("S2_GeneticResistance", "#059669", "-", 2.2, "S2: Idealized all-age resistance & tolerance"),
        ("S1_RibesSuppression", "#0284c7", "-", 2.2, r"S1: Core relay suppression ($-70\%\,\eta_R$)"),
        ("S5a_Integrated_S1_S2", "#1e3a8a", "-.", 2.3, "S5a: Combined strategy 1 (S1 + S2)"),
        ("S4b_CoreIsolation", "#7c3aed", "-", 2.2, r"S4b: High-risk core buffer ($q_e\geq 0.45,\,\eta_R=0$)"),
        ("S3a_RoguingMod", "#ea580c", "-", 2.2, r"S3a: Moderate roguing ($u_{\mathrm{rog}}=0.25\,\mathrm{yr}^{-1}$)"),
        ("S5b_Integrated_S2_S3a", "#b91c1c", ":", 2.3, "S5b: Combined strategy 2 (S2 + S3a)"),
    ]
    for skey, col, ls, lw, lbl in st_b:
        ax_b.plot(yrs, np.array(exp5[skey]["mean_prev_a20"]) * 100.0, color=col, ls=ls, lw=lw, label=lbl)
    ax_b.set_xlim(2025, 2050)
    ax_b.set_ylim(0.0, 29.0)
    ax_b.set_xlabel("Calendar Year (2025–2050)", fontsize=9.3)
    ax_b.set_ylabel(r"Network Mean Observable Prev. $p_{a\geq 20}^{\mathrm{mod}}$ (%)", fontsize=9.3)
    ax_b.set_title("(b) 2025–2050 Prevalence Under Management Scenarios", fontsize=10.2, fontweight="bold", pad=6)
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), fontsize=7.6, labelspacing=0.24, borderpad=0.32, frameon=True, facecolor="white", framealpha=0.95)

    rog_keys = exp5["_roguing_sweep_keys"]
    u_vals = np.array([float(exp5[k]["u_rog_ge20"]) for k in rog_keys])
    N_rog = np.array([float(exp5[k]["end_mean_Ntot"]) for k in rog_keys])
    S_rog = np.array([float(exp5[k]["end_mean_Stot"]) for k in rog_keys])
    P_rog = np.array([float(exp5[k]["end_mean_prev_a20"]) * 100.0 for k in rog_keys])
    R0_rog = np.array([float(exp5[k]["R0_ctrl_per"]) for k in rog_keys])

    ax_c2 = ax_c.twinx()
    l_n, = ax_c.plot(u_vals, N_rog / 1000.0, color="#1e3a8a", marker="o", ms=5.0, lw=2.3, label=r"Total stand density $\bar{N}_{\mathrm{tot}}$")
    l_s, = ax_c.plot(u_vals, S_rog / 1000.0, color="#0d9488", marker="s", ms=4.8, ls="--", lw=2.2, label=r"Susceptible density $\bar{N}_s$")
    ax_c.axhline(N_rog[0] / 1000.0, color="#64748b", ls=":", lw=1.3)
    ax_c.text(0.18, N_rog[0] / 1000.0 + 0.055, "S0 baseline", fontsize=7.8, color="#475569", ha="center")
    l_p, = ax_c2.plot(u_vals, P_rog, color="#dc2626", marker="^", ms=5.0, ls="-.", lw=2.1, label=r"Observable prev. $p_{a\geq 20}^{\mathrm{mod}}$ (%)")

    for idx_a, (dx, dy) in [(0, (0.042, 1.8)), (3, (0.015, 4.3)), (5, (-0.115, 4.4))]:
        ax_c2.annotate(
            rf"$R_0^{{\mathrm{{ctrl}}}}={R0_rog[idx_a]:.1f}$",
            xy=(u_vals[idx_a], P_rog[idx_a]),
            xytext=(u_vals[idx_a] + dx, P_rog[idx_a] + dy),
            fontsize=8.2, color="#991b1b", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0),
        )
    ax_c.set_xlim(-0.02, 0.53)
    ax_c.set_ylim(2.9, 5.95)
    ax_c2.set_ylim(-1.2, 31.5)
    ax_c.set_xlabel(r"Roguing rate $u_{\mathrm{rog}}$ ($\mathrm{yr}^{-1}$, $a \geq 20\;\mathrm{yr}$)", fontsize=9.3)
    ax_c.set_ylabel(r"2050 Network Mean Density ($10^3\;\mathrm{trees\cdot km^{-2}}$)", color="#1e3a8a", fontsize=9.3)
    ax_c2.set_ylabel(r"2050 Observable Prev. $p_{a\geq 20}^{\mathrm{mod}}$ (%)", color="#b91c1c", fontsize=9.3)
    ax_c.set_title("(c) Roguing rate, host density and prevalence", fontsize=10.2, fontweight="bold", pad=6)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend([l_n, l_s, l_p], [l_n.get_label(), l_s.get_label(), l_p.get_label()],
                loc="upper right", bbox_to_anchor=(0.99, 0.985), fontsize=7.9, frameon=True, facecolor="white", framealpha=0.95)

    buf_keys = exp5["_buffer_ring_keys"]
    w_km = np.array([float(exp5[k]["width_km"]) for k in buf_keys])
    rings = [int(exp5[k]["ring_k"]) for k in buf_keys]
    n_iso = [int(exp5[k]["n_isolated_total"]) for k in buf_keys]
    ref_N = np.array([float(exp5[k]["end_refugia_Ntot"]) for k in buf_keys])
    z4_prev = np.array([float(exp5[k]["end_Z4_prev_a20"]) * 100.0 for k in buf_keys])
    qe0_bound = float(exp5["Buf_RefRing3_qe0"]["end_refugia_Ntot"])

    ax_d2 = ax_d.twinx()
    ax_d.axvspan(9.0, 15.0, color="#dcfce7", alpha=0.55, zorder=0)
    ax_d.text(12.0, 2363.0, "2–3 rings (10–15 km)", ha="center", va="center", fontsize=8.0, color="#166534", fontweight="bold")
    d1, = ax_d.plot(w_km, ref_N, color="#059669", marker="o", ms=5.2, lw=2.3, label=r"184 transmission-free patches $\bar{N}_{\mathrm{ref}}$ ($\eta_R=0$)")
    d2 = ax_d.axhline(qe0_bound, color="#047857", ls=":", lw=1.6, label=rf"Three-ring comparison ($q_e=0$: {qe0_bound:.1f})")
    d3, = ax_d2.plot(w_km, z4_prev, color="#ea580c", marker="s", ms=4.8, ls="--", lw=2.2, label=r"Z4 observable prev. $p_{a\geq 20}^{\mathrm{Z4}}$ (%)")

    offsets = [(1.9, -4.5), (-1.9, 6.0), (-0.7, 9.0), (0.6, 9.5), (-1.6, 8.5)]
    for i_p, (wk, rn, ni) in enumerate(zip(w_km, ref_N, n_iso)):
        dx_p, dy_p = offsets[i_p]
        ax_d.text(wk + dx_p, rn + dy_p, f"R{rings[i_p]} ({ni})", ha="center", fontsize=7.8, color="#065f46", fontweight="bold")

    ax_d.set_xlim(-1.4, 25.5)
    ax_d.set_ylim(2205.0, 2376.0)
    ax_d2.set_ylim(6.8, 19.6)
    ax_d.set_xlabel(r"Buffer width around transmission-free patches ($\mathrm{km}$, $\eta_R=0$)", fontsize=9.3)
    ax_d.set_ylabel(r"2050 density in transmission-free patches $\bar{N}_{\mathrm{ref}}$ ($\mathrm{trees\cdot km^{-2}}$)", color="#047857", fontsize=9.1)
    ax_d2.set_ylabel(r"2050 Z4 Observable Prev. (%)", color="#c2410c", fontsize=9.3)
    ax_d.set_title("(d) Buffer width, host density and Z4 prevalence", fontsize=10.2, fontweight="bold", pad=6)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend([d1, d2, d3], [d1.get_label(), d2.get_label(), d3.get_label()],
                loc="lower right", bbox_to_anchor=(0.99, 0.015), fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    fig.subplots_adjust(left=0.132, right=0.935, top=0.945, bottom=0.075, hspace=0.32, wspace=0.35)
    out_fig = OUT / "figure10.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=300, facecolor="white")
    plt.close(fig)

    return out_fig
