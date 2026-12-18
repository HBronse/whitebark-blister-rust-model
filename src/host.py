"""Geographic indexing and the disease-free restriction of the host equations."""
from __future__ import annotations
import numpy as np
import solver


def build_patch_indexer(net):
    act = net["active_mask"].astype(bool)
    Ny, Nx = act.shape
    lat_c, lon_c = net["lat_centers"], net["lon_centers"]
    dlat, dlon = float(abs(lat_c[1] - lat_c[0])), float(abs(lon_c[1] - lon_c[0]))
    lat_max, lon_min = float(lat_c[0] + 0.5 * dlat), float(lon_c[0] - 0.5 * dlon)
    pid_grid = np.full((Ny, Nx), -1, dtype=int)
    pid_grid[act] = np.arange(int(act.sum()))

    def to_pid(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        lat, lon = np.broadcast_arrays(np.asarray(lats, dtype=float), np.asarray(lons, dtype=float))
        lat_min = float(lat_c[-1] - 0.5 * dlat)
        lon_max = float(lon_c[-1] + 0.5 * dlon)
        inside = (lat >= lat_min) & (lat <= lat_max) & (lon >= lon_min) & (lon <= lon_max)
        result = np.full(lat.shape, -1, dtype=int)
        ri = np.floor((lat_max - lat[inside]) / dlat).astype(int)
        ci = np.floor((lon[inside] - lon_min) / dlon).astype(int)
        result[inside] = pid_grid[np.clip(ri, 0, Ny - 1), np.clip(ci, 0, Nx - 1)]
        return result

    return to_pid


def extract_host_fields_from_state(sol: solver.Solver, st: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    P = sol.P
    s, e, i = st["s"], st["e"], st["i"]
    s_t, e_t, i_t = st["s_t"], st["e_t"], st["i_t"]

    N_tot = (s + e + i).sum(axis=0) + s_t + e_t + i_t
    S_healthy = s.sum(axis=0) + s_t
    N_asymp = (s + e).sum(axis=0) + s_t + e_t
    I_tot = i.sum(axis=0) + i_t

    is_adu = sol.is_adu
    N_adu = (s[is_adu] + e[is_adu] + i[is_adu]).sum(axis=0) + s_t + e_t + i_t
    S_adu = s[is_adu].sum(axis=0) + s_t

    is_ge20 = sol.is_ge20
    N_ge20 = (s[is_ge20] + e[is_ge20] + i[is_ge20]).sum(axis=0) + s_t + e_t + i_t
    I_ge20 = i[is_ge20].sum(axis=0) + i_t
    prev_a20 = np.where(N_ge20 > 1e-8, I_ge20 / np.maximum(N_ge20, 1e-8), 0.0)

    raw_fert = sol.phi_v @ (s + P.kappa_e * e + P.kappa_i * i) + P.phi_0 * (
        s_t + P.kappa_e * e_t + P.kappa_i * i_t
    )
    unred_fert = sol.phi_v @ (s + e + i) + P.phi_0 * (s_t + e_t + i_t)
    B = P.b_0 * raw_fert
    C_cones = sol.c0 * B
    Cn = C_cones ** P.n_H
    Cn_crit = P.C_crit ** P.n_H
    Theta = (P.theta_0 * Cn_crit + Cn) / (Cn_crit + Cn)
    sigma_eff = np.where(unred_fert > 1e-12, raw_fert / np.maximum(unred_fert, 1e-12), 1.0)

    return {
        "N_tot": N_tot.astype(np.float32),
        "S_healthy": S_healthy.astype(np.float32),
        "N_asymp": N_asymp.astype(np.float32),
        "N_adu": N_adu.astype(np.float32),
        "S_adu": S_adu.astype(np.float32),
        "I_tot": I_tot.astype(np.float32),
        "prev_a20": prev_a20.astype(np.float32),
        "C_cones": C_cones.astype(np.float32),
        "Theta": Theta.astype(np.float32),
        "sigma_eff": sigma_eff.astype(np.float32),
        "S_seed": st["S"].astype(np.float32),
    }


def disease_free(
    sol: solver.Solver,
    state0: dict[str, np.ndarray],
    years: int,
) -> dict[str, object]:
    import torch

    P = sol.P
    dt = sol.dt
    Mt = sol.Mt
    nf, nc, nb, n_p = sol.nf, sol.nc, sol.nb, sol.n_patches
    Cn_crit = P.C_crit ** P.n_H

    muJ_v = sol.mu_a[:, None] * sol.muJ_fac_m[None, :]
    mu_s_ma = (P.mu_0 + muJ_v).T.copy()
    es0_ma = torch.from_numpy(np.exp(-mu_s_ma * dt)).unsqueeze(2)

    W_obs = np.zeros((4, nb), dtype=np.float64)
    W_obs[0, sol.is_juv] = 1.0
    W_obs[1, sol.is_adu] = 1.0
    W_obs[2] = sol.phi_v
    W_obs[3, sol.is_ge20] = 1.0
    W_obs_t = torch.from_numpy(W_obs)

    s = torch.from_numpy(state0["s"].copy())
    s_u = torch.empty_like(s)
    s_t = state0["s_t"].copy()
    S = state0["S"].copy()
    s_acc = np.zeros(n_p, dtype=np.float64)

    max_box_ratio = 0.0
    min_state_val = float("inf")
    snaps = []
    es_tail = float(np.exp(-P.mu_0 * dt))

    for yr in range(years):
        if nc > 0:
            s_acc.fill(0.0)

        for m in range(Mt):
            tgam0 = sol.tgam0_m[m]
            ds = sol.ds_vec * sol.ds_fac_m[m]
            muf = sol.muJ_fac_m[m]

            Ms = torch.matmul(W_obs_t, s).numpy()
            juv_tot = Ms[0]
            adu_tot = Ms[1] + s_t + s_acc
            N_tot = juv_tot + adu_tot
            N_c = adu_tot + P.theta_J * juv_tot

            box_ratio = float(np.max(N_tot / (sol.K_A / P.theta_J)))
            if box_ratio > max_box_ratio:
                max_box_ratio = box_ratio

            H = np.maximum(0.0, 1.0 - N_c / sol.K_A)
            b_J = tgam0 * sol.qh * S * H

            raw_fert = Ms[2] + P.phi_0 * s_t
            if nc > 0:
                raw_fert = raw_fert + sol.phi_v[nf] * s_acc
            B = P.b_0 * raw_fert
            C = sol.c0 * B
            C_n = C ** P.n_H
            Th = (P.theta_0 * Cn_crit + C_n) / (Cn_crit + C_n)

            src_S = sol._convolve("K_s", Th * B)
            ed = np.exp(-ds * dt)
            S = S * ed + src_S * (1.0 - ed) / ds

            torch.mul(s, es0_ma[m], out=s_u)
            s_t = s_t * es_tail

            if nc > 0:
                es_acc = float(np.exp(-(P.mu_0 + muf * sol.mu_a[nf]) * dt))
                s_acc = s_acc * es_acc + s_u[nf - 1].numpy()
                s[1:nf].copy_(s_u[: nf - 1])
                s[nf:].copy_(s_u[nf:])
            else:
                s_t = s_t + s_u[-1].numpy()
                s[1:].copy_(s_u[:-1])

            s[0].copy_(torch.from_numpy(b_J * dt * np.exp(-0.5 * (P.mu_0 + muf * P.delta_mu_J) * dt)))

            min_step = float(min(s.min().item(), float(S.min()), float(s_t.min())))
            if min_step < min_state_val:
                min_state_val = min_step

        if nc > 0:
            s_t = s_t + s[-1].numpy()
            s_u[nf + 1 :].copy_(s[nf:-1])
            s[nf + 1 :].copy_(s_u[nf + 1 :])
            s[nf].copy_(torch.from_numpy(s_acc))

        Mtot_s = torch.matmul(W_obs_t, s).numpy()
        N_tot_end = Mtot_s[0] + Mtot_s[1] + s_t
        N_adu_end = Mtot_s[1] + s_t
        N_ge20_end = Mtot_s[3] + s_t
        raw_fert_end = Mtot_s[2] + P.phi_0 * s_t
        C_end = sol.c0 * P.b_0 * raw_fert_end
        Cn_end = C_end ** P.n_H
        Th_end = (P.theta_0 * Cn_crit + Cn_end) / (Cn_crit + Cn_end)

        snaps.append({
            "year": yr + 1,
            "N_tot": N_tot_end.astype(np.float32),
            "N_adu": N_adu_end.astype(np.float32),
            "N_ge20": N_ge20_end.astype(np.float32),
            "C_cones": C_end.astype(np.float32),
            "Theta": Th_end.astype(np.float32),
            "S_seed": S.astype(np.float32),
        })

    return {
        "final_state": {
            "s": s.numpy(),
            "e": np.zeros_like(s.numpy()),
            "i": np.zeros_like(s.numpy()),
            "s_t": s_t,
            "e_t": np.zeros_like(s_t),
            "i_t": np.zeros_like(s_t),
            "S": S,
            "P": np.zeros_like(S),
        },
        "max_box_ratio": max_box_ratio,
        "min_state_val": min_state_val,
        "annual_snapshots": snaps,
    }
