"""Characteristic age transport, reaction splitting and seasonal spatial coupling."""
from __future__ import annotations
import numpy as np
from model import DATA
import model
try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


class Solver:
    """Use fine age bins up to a_split and annual bins thereafter in hybrid mode.

    The keys s, e and i hold age-bin masses; suffix _t denotes the age tail.
    S denotes the seed bank and P the infectious spore compartment.
    """

    def __init__(
        self,
        params: model.Parameters = model.P,
        Mt: int = 24,
        mode: str = "hybrid",
        a_split: float = 40.0,
        spatial: bool = True,
        q_hom: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        self.P = params
        self.Mt = int(Mt)
        self.dt = self.P.T / self.Mt
        self.mode = mode
        self.a_split = float(a_split)
        self.spatial = bool(spatial)

        if self.spatial:
            net = np.load(DATA / "network.npz")
            self.active_mask = net["active_mask"].astype(bool)
            self.core_mask = net["core_mask"].astype(bool)
            self.Ny, self.Nx = self.active_mask.shape
            self.act_idx = np.nonzero(self.active_mask)
            self.n_patches = int(self.active_mask.sum())
            self.qh_2d = net["qh_grid"].astype(np.float64)
            self.qe_2d = net["qe_grid"].astype(np.float64)
            self.qh = self.qh_2d[self.act_idx]
            self.qe = self.qe_2d[self.act_idx]
            self.k_ffts = {
                name: model.make_toeplitz_fft(self.Ny, self.Nx, u, p)[0]
                for name, u, p in [
                    ("K_s", self.P.u_s, self.P.p_s),
                    ("K_a", self.P.u_a, self.P.p_a),
                    ("K_b", self.P.u_b, self.P.p_b),
                ]
            }
        else:
            self.active_mask = np.ones((1, 1), dtype=bool)
            self.core_mask = np.ones((1, 1), dtype=bool)
            self.Ny, self.Nx = 1, 1
            self.act_idx = (np.array([0]), np.array([0]))
            self.n_patches = 1
            self.qh = np.array([float(q_hom[0])], dtype=np.float64)
            self.qe = np.array([float(q_hom[1])], dtype=np.float64)
            self.qh_2d = self.qh.reshape(1, 1)
            self.qe_2d = self.qe.reshape(1, 1)
            self.k_ffts = None

        self.K_A = self.P.K_max * self.qh
        self.c0 = 1.0 / (100.0 * self.P.b_0)

        if self.mode == "uniform":
            self.nf = int(round(self.P.a_max / self.dt))
            self.nc = 0
            self.a_mid = (np.arange(self.nf) + 0.5) * self.dt
        elif self.mode == "hybrid":
            self.nf = int(round(self.a_split / self.dt))
            self.nc = int(round(self.P.a_max - self.a_split))
            af_mid = (np.arange(self.nf) + 0.5) * self.dt
            ac_mid = self.a_split + np.arange(self.nc) + 0.5
            self.a_mid = np.concatenate([af_mid, ac_mid])
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        self.nb = self.nf + self.nc
        self.is_juv = self.a_mid < self.P.tau_m
        self.is_adu = ~self.is_juv
        self.bin_widths = np.empty(self.nb, dtype=np.float64)
        self.bin_widths[: self.nf] = self.dt
        if self.nc > 0:
            self.bin_widths[self.nf :] = 1.0

        self.phi_v = np.where(
            self.a_mid >= self.P.tau_m,
            self.P.phi_0 * (self.a_mid - self.P.tau_m) / (self.a_mid + self.P.a_phi),
            0.0,
        )
        self.beta_v = self.P.beta_max_bar * self.a_mid / (self.a_mid + self.P.a_beta_half)
        self.alpha_v = self.P.alpha_max * (self.a_mid ** 2) / (self.a_mid ** 2 + self.P.a_alpha_half ** 2)
        self.mu_a = self.P.delta_mu_J / (1.0 + self.a_mid / self.P.a_mu)
        self.dmu_i_v = model.delta_mu_i_age(self.a_mid, self.P)
        self.is_ge20 = self.a_mid >= 20.0
        self.is_ge45 = self.a_mid >= 45.0

        t_mid_arr = (np.arange(self.Mt) + 0.5) * self.dt
        self.gam0_m = model.cos_forcing(t_mid_arr, self.P.gamma_0_bar, self.P.amp_gamma0, self.P.t_peak_gamma0)
        self.tgam0_m = self.P.s_j * self.gam0_m
        self.ds_fac_m = model.cos_forcing(t_mid_arr, 1.0, self.P.amp_deltas, self.P.t_peak_deltas)
        self.dp_fac_m = model.cos_forcing(t_mid_arr, 1.0, self.P.amp_deltap, self.P.t_peak_deltap)
        self.beta_fac_m = model.cos_forcing(t_mid_arr, 1.0, self.P.amp_beta, self.P.t_peak_beta)
        self.muJ_fac_m = model.cos_forcing(t_mid_arr, 1.0, self.P.amp_mu_J, self.P.t_peak_mu_J)

        self.ds_vec = self.P.delta_s_0 + self.P.delta_s_slope * (1.0 - self.qh)
        self.dp_vec = self.P.delta_p_0 + self.P.delta_p_slope * (1.0 - self.qe)
        self.eta_R_vec = np.full(self.n_patches, float(self.P.eta_R), dtype=np.float64)

        n_fine = self.Mt * 100
        t_f = np.linspace(0.0, self.P.T, n_fine, endpoint=False)
        ker_f = (
            self.P.mu_R / (1.0 - np.exp(-self.P.mu_R * self.P.T))
            * np.exp(-self.P.mu_R * t_f) * (self.P.T / n_fine)
        )
        wa_f = model.von_mises_window(t_f, self.P.t_peak_a, self.P.kappa_win_a, self.P.eps_0)
        twa_f = np.real(np.fft.ifft(np.fft.fft(ker_f) * np.fft.fft(wa_f)))
        wb_m = model.von_mises_window(t_mid_arr, self.P.t_peak_b, self.P.kappa_win_b, self.P.eps_0)

        self.twa_m = twa_f[50::100]
        self.wP_m = wb_m * self.twa_m

    def _convolve(self, ker_name: str, vec_1d: np.ndarray) -> np.ndarray:
        if not self.spatial:
            return vec_1d.copy()
        field = np.zeros((self.Ny, self.Nx), dtype=np.float64)
        field[self.act_idx] = vec_1d
        out = model.apply_toeplitz(self.k_ffts[ker_name], field, self.active_mask)
        return out[self.act_idx]

    def init_from_E0_plus(
        self,
        spore_seed_core: float = 1.0e6,
        inf_frac_seed: float = 0.0,
        seed_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        pi0 = np.exp(-self.P.mu_0 * self.a_mid) * (1.0 + self.a_mid / self.P.a_mu) ** (-self.P.delta_mu_J * self.P.a_mu)
        tail_factor_amax = float(
            np.exp(-self.P.mu_0 * self.P.a_max)
            * (1.0 + self.P.a_max / self.P.a_mu) ** (-self.P.delta_mu_J * self.P.a_mu)
        )
        tail_pi = tail_factor_amax / self.P.mu_0

        if self.spatial:
            e0 = np.load(DATA / "orbit.npz")
            bJ0 = e0["bJ_star"][0][self.act_idx]
            S0 = e0["S_star"][0][self.act_idx]

            bJ_hist = e0["bJ_star"]
            Mt_e0 = bJ_hist.shape[0]
            bJ_act_mt = bJ_hist[:, self.act_idx[0], self.act_idx[1]]
            bJ_mean = bJ_act_mt.mean(axis=0)

            s = np.empty((self.nb, self.n_patches), dtype=np.float64)
            for k in range(self.nf):
                age_k = self.a_mid[k]

                ph_idx = int(np.floor((-age_k) * Mt_e0)) % Mt_e0
                s[k] = bJ_act_mt[ph_idx] * pi0[k] * self.dt
            if self.nc > 0:
                s[self.nf :] = (pi0[self.nf :, None] * 1.0) * bJ_mean[None, :]
            s_t = bJ_mean * tail_pi
        else:
            bJ0 = 1144.8
            s = (bJ0 * pi0 * self.bin_widths)[:, None]
            s_t = np.array([bJ0 * tail_pi], dtype=np.float64)
            S0 = np.array([1.5e7], dtype=np.float64)

        e = np.zeros_like(s)
        i = np.zeros_like(s)
        e_t = np.zeros_like(s_t)
        i_t = np.zeros_like(s_t)

        if inf_frac_seed > 0.0:
            if seed_mask is None:
                sm = self.qe > 0.0
            else:
                sm = seed_mask.astype(bool) & (self.qe > 0.0)
            frac = np.where(sm, inf_frac_seed, 0.0)[None, :]
            i = s * (0.5 * frac)
            e = s * (0.5 * frac)
            s = s * (1.0 - frac)
            i_t = s_t * np.where(sm, 0.5 * inf_frac_seed, 0.0)
            e_t = s_t * np.where(sm, 0.5 * inf_frac_seed, 0.0)
            s_t = s_t * np.where(sm, 1.0 - inf_frac_seed, 1.0)

        if seed_mask is None:
            P0 = np.where(self.qe > 0.0, spore_seed_core * self.qe, 0.0)
        else:
            P0 = np.where((self.qe > 0.0) & seed_mask, spore_seed_core * self.qe, 0.0)

        return {
            "s": s, "e": e, "i": i,
            "s_t": s_t, "e_t": e_t, "i_t": i_t,
            "S": S0.copy(), "P": P0.copy(),
        }

    def init_from_empirical_field(
        self,
        prev_adult_init_1d: np.ndarray,
        latent_to_inf_ratio: float = 0.25,
        base_e0_state: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        if base_e0_state is not None:
            st = {k: v.copy() for k, v in base_e0_state.items()}
        else:
            st = self.init_from_E0_plus(spore_seed_core=0.0, inf_frac_seed=0.0)
        p_raw = np.clip(np.asarray(prev_adult_init_1d, dtype=np.float64), 0.0, 0.78)
        p_core = np.where(self.qe > 0.0, p_raw, 0.0)

        age_shape = (self.a_mid / (self.a_mid + self.P.a_beta_half)) ** 1.25

        n0 = st["s"].copy()
        n0_t = st["s_t"].copy()
        m20 = self.is_ge20
        num20 = (age_shape[m20, None] * n0[m20]).sum(axis=0) + 1.0 * n0_t
        den20 = n0[m20].sum(axis=0) + n0_t
        mean_shape20 = np.where(den20 > 1e-12, num20 / np.maximum(den20, 1e-12), 1.0)
        scale_i = p_core / np.maximum(mean_shape20, 1e-6)

        frac_i = np.clip(age_shape[:, None] * scale_i[None, :], 0.0, 0.80)
        frac_e = np.clip(latent_to_inf_ratio * frac_i, 0.0, np.maximum(0.0, 0.92 - frac_i))
        st["i"] = n0 * frac_i
        st["e"] = n0 * frac_e
        st["s"] = np.maximum(0.0, n0 - st["i"] - st["e"])

        frac_i_t = np.clip(scale_i, 0.0, 0.80)
        frac_e_t = np.clip(latent_to_inf_ratio * frac_i_t, 0.0, np.maximum(0.0, 0.92 - frac_i_t))
        st["i_t"] = n0_t * frac_i_t
        st["e_t"] = n0_t * frac_e_t
        st["s_t"] = np.maximum(0.0, n0_t - st["i_t"] - st["e_t"])

        E_aec0 = self.alpha_v @ st["i"] + self.P.alpha_max * st["i_t"]
        A_bar0 = self._convolve("K_a", E_aec0)
        G_P0 = (
            self.eta_R_vec * self.wP_m[0] * self.qe * A_bar0
            / (1.0 + self.P.kappa_R * self.twa_m[0] * self.qe * A_bar0)
        )
        src_P0 = self._convolve("K_b", G_P0)
        dp0 = self.dp_vec * self.dp_fac_m[0]
        st["P"] = src_P0 / np.maximum(dp0, 1e-8)
        return st

    def step_reaction_bins(
        self,
        s: np.ndarray,
        e: np.ndarray,
        i: np.ndarray,
        lam_inf: np.ndarray,
        mu_s_v: np.ndarray,
        dt: float,
        dmu_i_v: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if dmu_i_v is None:
            dmu_i_v = self.dmu_i_v[:, None] if s.shape[0] == self.nb else self.P.delta_mu_i
        mu_e_v = mu_s_v + self.P.delta_mu_e
        mu_i_v = mu_s_v + dmu_i_v
        rs = mu_s_v + lam_inf
        re = mu_e_v + self.P.gamma_rate
        ri = mu_i_v

        es = np.exp(-rs * dt)
        ee = np.exp(-re * dt)
        ei = np.exp(-ri * dt)

        x_se = (rs - re) * dt
        x_si = (rs - ri) * dt
        x_ei = (re - ri) * dt

        e_from_s = s * lam_inf * dt * es * model.phi1_scalar_or_arr(x_se)
        i_from_e = e * self.P.gamma_rate * dt * ee * model.phi1_scalar_or_arr(x_ei)
        i_from_s = s * lam_inf * self.P.gamma_rate * (dt * dt) * es * model.phi1_divdiff(x_se, x_si)

        s_u = s * es
        e_u = e * ee + e_from_s
        i_u = i * ei + i_from_e + i_from_s
        return s_u, e_u, i_u

    def run(
        self,
        state0: dict[str, np.ndarray],
        years: int = 100,
        record_monthly_last_k_years: int = 1,
        record_annual_snapshots: bool = False,
        use_torch: bool | None = None,
    ) -> dict[str, object]:
        # Spatial arrays are age by patch; both backends use double precision.
        if use_torch is None:
            use_torch = HAS_TORCH and (self.n_patches > 100)
        if use_torch and HAS_TORCH:
            return self._run_torch(
                state0,
                years=years,
                record_monthly_last_k_years=record_monthly_last_k_years,
                record_annual_snapshots=record_annual_snapshots,
            )

        s = state0["s"].copy()
        e = state0["e"].copy()
        i = state0["i"].copy()
        s_t = state0["s_t"].copy()
        e_t = state0["e_t"].copy()
        i_t = state0["i_t"].copy()
        S = state0["S"].copy()
        P_sp = state0["P"].copy()

        dt = self.dt
        nf = self.nf
        nc = self.nc
        n_p = self.n_patches

        s_acc = np.zeros(n_p, dtype=np.float64)
        e_acc = np.zeros(n_p, dtype=np.float64)
        i_acc = np.zeros(n_p, dtype=np.float64)

        max_box_ratio = 0.0
        min_state_val = float("inf")
        annual_stats = []
        annual_snapshots = []

        rec_start = max(0, years - record_monthly_last_k_years)
        trace_Ntot = []
        trace_I = []
        trace_P = []
        trace_S = []
        trace_bJ = []
        trace_B = []
        trace_Nc = []
        last_year_bJ = np.zeros((self.Mt, n_p), dtype=np.float64)
        last_year_S = np.zeros((self.Mt, n_p), dtype=np.float64)
        last_year_P = np.zeros((self.Mt, n_p), dtype=np.float64)
        last_year_sigma = np.zeros((self.Mt, n_p), dtype=np.float64)
        last_year_Theta = np.zeros((self.Mt, n_p), dtype=np.float64)
        last_year_H = np.zeros((self.Mt, n_p), dtype=np.float64)

        prev_year_vec = None
        poincare_rel_diff = 1.0

        for yr in range(years):
            if nc > 0:
                s_acc.fill(0.0)
                e_acc.fill(0.0)
                i_acc.fill(0.0)

            for m in range(self.Mt):
                tgam0 = self.tgam0_m[m]
                ds = self.ds_vec * self.ds_fac_m[m]
                dp = self.dp_vec * self.dp_fac_m[m]
                bfac = self.beta_fac_m[m]
                muf = self.muJ_fac_m[m]

                juv_tot = s[self.is_juv].sum(axis=0) + e[self.is_juv].sum(axis=0) + i[self.is_juv].sum(axis=0)
                adu_tot = (
                    s[self.is_adu].sum(axis=0) + e[self.is_adu].sum(axis=0) + i[self.is_adu].sum(axis=0)
                    + s_t + e_t + i_t + s_acc + e_acc + i_acc
                )
                N_tot = juv_tot + adu_tot
                N_c = adu_tot + self.P.theta_J * juv_tot

                box_ratio = float(np.max(N_tot / (self.K_A / self.P.theta_J)))
                if box_ratio > max_box_ratio:
                    max_box_ratio = box_ratio

                H = np.maximum(0.0, 1.0 - N_c / self.K_A)
                b_J = tgam0 * self.qh * S * H

                raw_fert = self.phi_v @ (s + self.P.kappa_e * e + self.P.kappa_i * i) + self.P.phi_0 * (
                    s_t + self.P.kappa_e * e_t + self.P.kappa_i * i_t
                )
                unreduced_fert = self.phi_v @ (s + e + i) + self.P.phi_0 * (s_t + e_t + i_t)
                if nc > 0:
                    raw_fert = raw_fert + self.phi_v[nf] * (s_acc + self.P.kappa_e * e_acc + self.P.kappa_i * i_acc)
                    unreduced_fert = unreduced_fert + self.phi_v[nf] * (s_acc + e_acc + i_acc)

                B = self.P.b_0 * raw_fert
                C = self.c0 * B
                C_n = C ** self.P.n_H
                Cn_crit = self.P.C_crit ** self.P.n_H
                Th = (self.P.theta_0 * Cn_crit + C_n) / (Cn_crit + C_n)

                E_aec = self.alpha_v @ i + self.P.alpha_max * i_t
                if nc > 0:
                    E_aec = E_aec + self.alpha_v[nf] * i_acc
                A_bar = self._convolve("K_a", E_aec)
                G_P = (
                    self.eta_R_vec * self.wP_m[m] * self.qe * A_bar
                    / (1.0 + self.P.kappa_R * self.twa_m[m] * self.qe * A_bar)
                )
                src_P = self._convolve("K_b", G_P)
                src_S = self._convolve("K_s", Th * B)

                if yr >= rec_start:
                    I_all = i.sum(axis=0) + i_t + i_acc
                    trace_Ntot.append(float(N_tot.mean()))
                    trace_I.append(float(I_all.mean()))
                    trace_P.append(float(P_sp.mean()))
                    trace_S.append(float(S.mean()))
                    trace_bJ.append(float(b_J.mean()))
                    trace_B.append(float(B.mean()))
                    trace_Nc.append(float(N_c.mean()))
                if yr == years - 1:
                    last_year_bJ[m] = b_J
                    last_year_S[m] = S
                    last_year_P[m] = P_sp
                    last_year_H[m] = H
                    last_year_Theta[m] = Th
                    last_year_sigma[m] = np.where(unreduced_fert > 1e-12, raw_fert / np.maximum(unreduced_fert, 1e-12), 1.0)

                ed = np.exp(-ds * dt)
                S = S * ed + src_S * (1.0 - ed) / ds
                ep = np.exp(-dp * dt)
                P_sp = P_sp * ep + src_P * (1.0 - ep) / dp

                lam_inf = (bfac * (self.qe * P_sp))[None, :] * self.beta_v[:, None]
                mu_s_v = self.P.mu_0 + muf * self.mu_a[:, None]
                s_u, e_u, i_u = self.step_reaction_bins(s, e, i, lam_inf, mu_s_v, dt, dmu_i_v=self.dmu_i_v[:, None])

                li_t = bfac * (self.qe * P_sp) * self.P.beta_max_bar
                ms_t = np.full(n_p, self.P.mu_0)
                st_u, et_u, it_u = self.step_reaction_bins(
                    s_t[None, :], e_t[None, :], i_t[None, :], li_t[None, :], ms_t[None, :], dt, dmu_i_v=self.P.delta_mu_i
                )
                s_t = st_u[0]
                e_t = et_u[0]
                i_t = it_u[0]

                if nc > 0:
                    li_a = bfac * (self.qe * P_sp) * self.beta_v[nf]
                    ms_a = np.full(n_p, self.P.mu_0 + muf * self.mu_a[nf])
                    sa_u, ea_u, ia_u = self.step_reaction_bins(
                        s_acc[None, :], e_acc[None, :], i_acc[None, :], li_a[None, :], ms_a[None, :], dt, dmu_i_v=float(self.dmu_i_v[nf])
                    )
                    s_acc = sa_u[0] + s_u[nf - 1]
                    e_acc = ea_u[0] + e_u[nf - 1]
                    i_acc = ia_u[0] + i_u[nf - 1]

                    s[1:nf] = s_u[: nf - 1]
                    e[1:nf] = e_u[: nf - 1]
                    i[1:nf] = i_u[: nf - 1]
                    s[nf:] = s_u[nf:]
                    e[nf:] = e_u[nf:]
                    i[nf:] = i_u[nf:]
                else:
                    s_t = s_t + s_u[-1]
                    e_t = e_t + e_u[-1]
                    i_t = i_t + i_u[-1]
                    s[1:] = s_u[:-1]
                    e[1:] = e_u[:-1]
                    i[1:] = i_u[:-1]

                s[0] = b_J * dt * np.exp(-0.5 * (self.P.mu_0 + muf * self.P.delta_mu_J) * dt)
                e[0] = 0.0
                i[0] = 0.0

                min_step = float(min(s.min(), e.min(), i.min(), S.min(), P_sp.min(), s_t.min(), e_t.min(), i_t.min()))
                if min_step < min_state_val:
                    min_state_val = min_step

            if nc > 0:
                s_t = s_t + s[-1]
                e_t = e_t + e[-1]
                i_t = i_t + i[-1]
                s[nf + 1 :] = s[nf:-1]
                e[nf + 1 :] = e[nf:-1]
                i[nf + 1 :] = i[nf:-1]
                s[nf] = s_acc
                e[nf] = e_acc
                i[nf] = i_acc

            N_tot_end = (s + e + i).sum(axis=0) + s_t + e_t + i_t
            E_end = e.sum(axis=0) + e_t
            I_end = i.sum(axis=0) + i_t
            prev_end = np.where(N_tot_end > 1e-8, I_end / np.maximum(N_tot_end, 1e-8), 0.0)
            inf_all_end = np.where(N_tot_end > 1e-8, (E_end + I_end) / np.maximum(N_tot_end, 1e-8), 0.0)

            cur_vec = np.concatenate([N_tot_end / self.P.K_max, I_end / self.P.K_max, P_sp / 1e10])
            if prev_year_vec is not None:
                poincare_rel_diff = float(np.linalg.norm(cur_vec - prev_year_vec) / max(np.linalg.norm(cur_vec), 1e-12))
            prev_year_vec = cur_vec

            annual_stats.append({
                "year": yr + 1,
                "mean_Ntot": float(N_tot_end.mean()),
                "mean_I": float(I_end.mean()),
                "mean_prev_i": float(prev_end.mean()),
                "mean_prev_ei": float(inf_all_end.mean()),
                "mean_P": float(P_sp.mean()),
                "mean_S": float(S.mean()),
                "poincare_rel_diff": poincare_rel_diff,
            })

            if record_annual_snapshots:
                m20 = self.is_ge20
                m45 = self.is_ge45
                S_tree_end = s.sum(axis=0) + s_t
                raw_fert_end = self.phi_v @ (s + self.P.kappa_e * e + self.P.kappa_i * i) + self.P.phi_0 * (
                    s_t + self.P.kappa_e * e_t + self.P.kappa_i * i_t
                )
                C_end = self.c0 * self.P.b_0 * raw_fert_end
                Cn_end = C_end ** self.P.n_H
                Cn_c = self.P.C_crit ** self.P.n_H
                Th_end = (self.P.theta_0 * Cn_c + Cn_end) / (Cn_c + Cn_end)
                n20 = (s[m20] + e[m20] + i[m20]).sum(axis=0) + s_t + e_t + i_t
                i20 = i[m20].sum(axis=0) + i_t
                ei20 = (e[m20] + i[m20]).sum(axis=0) + e_t + i_t
                n45 = (s[m45] + e[m45] + i[m45]).sum(axis=0) + s_t + e_t + i_t
                i45 = i[m45].sum(axis=0) + i_t
                ei45 = (e[m45] + i[m45]).sum(axis=0) + e_t + i_t
                annual_snapshots.append({
                    "year": yr + 1,
                    "N_tot": N_tot_end.copy(),
                    "S_tot": S_tree_end.copy(),
                    "I_tot": I_end.copy(),
                    "Theta": Th_end.copy(),
                    "prev_i": prev_end.copy(),
                    "prev_i_a20": np.where(n20 > 1e-8, i20 / np.maximum(n20, 1e-8), 0.0),
                    "prev_ei_a20": np.where(n20 > 1e-8, ei20 / np.maximum(n20, 1e-8), 0.0),
                    "prev_i_a45": np.where(n45 > 1e-8, i45 / np.maximum(n45, 1e-8), 0.0),
                    "prev_ei_a45": np.where(n45 > 1e-8, ei45 / np.maximum(n45, 1e-8), 0.0),
                    "P": P_sp.copy(),
                    "S": S.copy(),
                })

        return {
            "final_state": {
                "s": s, "e": e, "i": i,
                "s_t": s_t, "e_t": e_t, "i_t": i_t,
                "S": S, "P": P_sp,
            },
            "max_box_ratio": max_box_ratio,
            "min_state_val": min_state_val,
            "poincare_rel_diff": poincare_rel_diff,
            "annual_stats": annual_stats,
            "annual_snapshots": annual_snapshots,
            "traces": {
                "N_tot": np.array(trace_Ntot),
                "I": np.array(trace_I),
                "P": np.array(trace_P),
                "S": np.array(trace_S),
                "b_J": np.array(trace_bJ),
                "B": np.array(trace_B),
                "N_c": np.array(trace_Nc),
            },
            "last_year_fields": {
                "bJ": last_year_bJ,
                "S": last_year_S,
                "P": last_year_P,
                "H": last_year_H,
                "Theta": last_year_Theta,
                "sigma": last_year_sigma,
            },
        }

    def _run_torch(
        self,
        state0: dict[str, np.ndarray],
        years: int = 100,
        record_monthly_last_k_years: int = 1,
        record_annual_snapshots: bool = False,
    ) -> dict[str, object]:
        P = self.P
        dt = self.dt
        Mt = self.Mt
        nf, nc, nb, n_p = self.nf, self.nc, self.nb, self.n_patches
        ke, ki, gam = P.kappa_e, P.kappa_i, P.gamma_rate
        Cn_crit = P.C_crit ** P.n_H

        muJ_v = self.mu_a[:, None] * self.muJ_fac_m[None, :]
        mu_s_ma = (P.mu_0 + muJ_v).T.copy()
        re_ma = mu_s_ma + P.delta_mu_e + gam
        ri_ma = mu_s_ma + self.dmu_i_v[None, :]
        es0_ma = torch.from_numpy(np.exp(-mu_s_ma * dt)).unsqueeze(2)
        ee_ma = torch.from_numpy(np.exp(-re_ma * dt)).unsqueeze(2)
        ei_ma = torch.from_numpy(np.exp(-ri_ma * dt)).unsqueeze(2)
        x_se0_ma = torch.from_numpy((mu_s_ma - re_ma) * dt).unsqueeze(2)
        x_si0_ma = torch.from_numpy((mu_s_ma - ri_ma) * dt).unsqueeze(2)

        d_ei_np = (re_ma - ri_ma) * dt
        close_ei_rows = np.abs(d_ei_np) < 1e-4
        inv_d_ei_ma = torch.from_numpy(
            np.where(close_ei_rows, 0.0, 1.0 / np.where(close_ei_rows, 1.0, d_ei_np))
        ).unsqueeze(2)
        close_ei_idx = [np.flatnonzero(close_ei_rows[m]) for m in range(Mt)]

        inv_denom_ei = torch.from_numpy(
            gam * dt * np.exp(-re_ma * dt) * model.phi1_scalar_or_arr(d_ei_np)
        ).unsqueeze(2)

        W_obs = np.zeros((6, nb), dtype=np.float64)
        W_obs[0, self.is_juv] = 1.0
        W_obs[1, self.is_adu] = 1.0
        W_obs[2] = self.phi_v
        W_obs[3] = self.alpha_v
        W_obs[4, self.is_ge20] = 1.0
        W_obs[5, self.is_ge45] = 1.0
        W_obs_t = torch.from_numpy(W_obs)
        beta_t = torch.from_numpy(self.beta_v.copy()).unsqueeze(1)

        s = torch.from_numpy(state0["s"].copy())
        e = torch.from_numpy(state0["e"].copy())
        i = torch.from_numpy(state0["i"].copy())
        s_u = torch.empty_like(s)
        e_u = torch.empty_like(e)
        i_u = torch.empty_like(i)
        s_t = state0["s_t"].copy()
        e_t = state0["e_t"].copy()
        i_t = state0["i_t"].copy()
        S = state0["S"].copy()
        P_sp = state0["P"].copy()

        s_acc = np.zeros(n_p, dtype=np.float64)
        e_acc = np.zeros(n_p, dtype=np.float64)
        i_acc = np.zeros(n_p, dtype=np.float64)

        lam_buf = torch.empty((nb, n_p), dtype=torch.float64)
        es_buf = torch.empty((nb, n_p), dtype=torch.float64)
        x_buf = torch.empty((nb, n_p), dtype=torch.float64)
        p1_se_buf = torch.empty((nb, n_p), dtype=torch.float64)
        p1_si_buf = torch.empty((nb, n_p), dtype=torch.float64)
        efs_buf = torch.empty((nb, n_p), dtype=torch.float64)

        def eval_phi1_into(z_in: torch.Tensor, out_buf: torch.Tensor) -> None:
            torch.expm1(z_in, out=out_buf)
            out_buf.div_(z_in)
            if float(z_in.abs().min().item()) < 1e-5:
                sm = z_in.abs() < 1e-5
                zs = z_in[sm]
                out_buf[sm] = 1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs / 24.0))

        max_box_ratio = 0.0
        min_state_val = float("inf")
        annual_stats = []
        annual_snapshots = []
        rec_start = max(0, years - record_monthly_last_k_years)
        trace_Ntot, trace_I, trace_P, trace_S, trace_bJ, trace_B, trace_Nc = [], [], [], [], [], [], []
        last_year_bJ = np.zeros((Mt, n_p), dtype=np.float64)
        last_year_S = np.zeros((Mt, n_p), dtype=np.float64)
        last_year_P = np.zeros((Mt, n_p), dtype=np.float64)
        last_year_sigma = np.zeros((Mt, n_p), dtype=np.float64)
        last_year_Theta = np.zeros((Mt, n_p), dtype=np.float64)
        last_year_H = np.zeros((Mt, n_p), dtype=np.float64)

        prev_year_vec = None
        poincare_rel_diff = 1.0

        for yr in range(years):
            if nc > 0:
                s_acc.fill(0.0)
                e_acc.fill(0.0)
                i_acc.fill(0.0)

            for m in range(Mt):
                tgam0 = self.tgam0_m[m]
                ds = self.ds_vec * self.ds_fac_m[m]
                dp = self.dp_vec * self.dp_fac_m[m]
                bfac = self.beta_fac_m[m]
                muf = self.muJ_fac_m[m]

                Ms = torch.matmul(W_obs_t, s).numpy()
                Me = torch.matmul(W_obs_t, e).numpy()
                Mi = torch.matmul(W_obs_t, i).numpy()

                juv_tot = Ms[0] + Me[0] + Mi[0]
                adu_tot = Ms[1] + Me[1] + Mi[1] + s_t + e_t + i_t + s_acc + e_acc + i_acc
                N_tot = juv_tot + adu_tot
                N_c = adu_tot + P.theta_J * juv_tot

                box_ratio = float(np.max(N_tot / (self.K_A / P.theta_J)))
                if box_ratio > max_box_ratio:
                    max_box_ratio = box_ratio

                H = np.maximum(0.0, 1.0 - N_c / self.K_A)
                b_J = tgam0 * self.qh * S * H

                raw_fert = Ms[2] + ke * Me[2] + ki * Mi[2] + P.phi_0 * (s_t + ke * e_t + ki * i_t)
                unreduced_fert = Ms[2] + Me[2] + Mi[2] + P.phi_0 * (s_t + e_t + i_t)
                if nc > 0:
                    raw_fert = raw_fert + self.phi_v[nf] * (s_acc + ke * e_acc + ki * i_acc)
                    unreduced_fert = unreduced_fert + self.phi_v[nf] * (s_acc + e_acc + i_acc)

                B = P.b_0 * raw_fert
                C = self.c0 * B
                C_n = C ** P.n_H
                Th = (P.theta_0 * Cn_crit + C_n) / (Cn_crit + C_n)

                E_aec = Mi[3] + P.alpha_max * i_t
                if nc > 0:
                    E_aec = E_aec + self.alpha_v[nf] * i_acc
                A_bar = self._convolve("K_a", E_aec)
                G_P = self.eta_R_vec * self.wP_m[m] * self.qe * A_bar / (1.0 + P.kappa_R * self.twa_m[m] * self.qe * A_bar)
                src_P = self._convolve("K_b", G_P)
                src_S = self._convolve("K_s", Th * B)

                if yr >= rec_start:
                    I_all = Mi[0] + Mi[1] + i_t + i_acc
                    trace_Ntot.append(float(N_tot.mean()))
                    trace_I.append(float(I_all.mean()))
                    trace_P.append(float(P_sp.mean()))
                    trace_S.append(float(S.mean()))
                    trace_bJ.append(float(b_J.mean()))
                    trace_B.append(float(B.mean()))
                    trace_Nc.append(float(N_c.mean()))
                if yr == years - 1:
                    last_year_bJ[m] = b_J
                    last_year_S[m] = S
                    last_year_P[m] = P_sp
                    last_year_H[m] = H
                    last_year_Theta[m] = Th
                    last_year_sigma[m] = np.where(
                        unreduced_fert > 1e-12, raw_fert / np.maximum(unreduced_fert, 1e-12), 1.0
                    )

                ed = np.exp(-ds * dt)
                S = S * ed + src_S * (1.0 - ed) / ds
                ep = np.exp(-dp * dt)
                P_sp = P_sp * ep + src_P * (1.0 - ep) / dp

                inf_row = torch.from_numpy((bfac * (self.qe * P_sp))[None, :])
                torch.matmul(beta_t, inf_row, out=lam_buf)
                torch.mul(lam_buf, -dt, out=es_buf)
                torch.exp_(es_buf)
                es_buf.mul_(es0_ma[m])

                torch.add(x_se0_ma[m], lam_buf, alpha=dt, out=x_buf)
                eval_phi1_into(x_buf, p1_se_buf)
                torch.add(x_si0_ma[m], lam_buf, alpha=dt, out=x_buf)
                eval_phi1_into(x_buf, p1_si_buf)

                p1_si_buf.sub_(p1_se_buf).mul_(inv_d_ei_ma[m]).clamp_min_(0.0)
                if close_ei_idx[m].size > 0:
                    for r_c in close_ei_idx[m]:
                        mid_c = 0.5 * (x_se0_ma[m, r_c] + x_si0_ma[m, r_c]) + dt * lam_buf[r_c]
                        ms_c = mid_c.abs() < 1e-3
                        ms_safe = torch.where(ms_c, torch.ones_like(mid_c), mid_c)
                        dp_c = torch.where(
                            ms_c,
                            0.5 + mid_c * (1.0 / 3.0 + mid_c * (0.125 + mid_c / 30.0)),
                            (torch.expm1(ms_safe) * (ms_safe - 1.0) + ms_safe) / (ms_safe * ms_safe),
                        )
                        p1_si_buf[r_c].copy_(dp_c.clamp_min(0.0))

                torch.mul(s, es_buf, out=s_u)
                torch.mul(s_u, lam_buf, out=efs_buf)

                torch.mul(i, ei_ma[m], out=i_u)
                i_u.addcmul_(e, inv_denom_ei[m])
                i_u.addcmul_(efs_buf, p1_si_buf, value=gam * dt * dt)

                efs_buf.mul_(p1_se_buf).mul_(dt)
                torch.mul(e, ee_ma[m], out=e_u)
                e_u.add_(efs_buf)

                li_t = bfac * (self.qe * P_sp) * P.beta_max_bar
                ms_t = np.full(n_p, P.mu_0)
                st_u, et_u, it_u = self.step_reaction_bins(
                    s_t[None, :], e_t[None, :], i_t[None, :], li_t[None, :], ms_t[None, :], dt, dmu_i_v=P.delta_mu_i
                )
                s_t, e_t, i_t = st_u[0], et_u[0], it_u[0]

                if nc > 0:
                    li_a = bfac * (self.qe * P_sp) * self.beta_v[nf]
                    ms_a = np.full(n_p, P.mu_0 + muf * self.mu_a[nf])
                    sa_u, ea_u, ia_u = self.step_reaction_bins(
                        s_acc[None, :], e_acc[None, :], i_acc[None, :], li_a[None, :], ms_a[None, :], dt, dmu_i_v=float(self.dmu_i_v[nf])
                    )
                    s_acc = sa_u[0] + s_u[nf - 1].numpy()
                    e_acc = ea_u[0] + e_u[nf - 1].numpy()
                    i_acc = ia_u[0] + i_u[nf - 1].numpy()
                    s[1:nf].copy_(s_u[: nf - 1])
                    e[1:nf].copy_(e_u[: nf - 1])
                    i[1:nf].copy_(i_u[: nf - 1])
                    s[nf:].copy_(s_u[nf:])
                    e[nf:].copy_(e_u[nf:])
                    i[nf:].copy_(i_u[nf:])
                else:
                    s_t = s_t + s_u[-1].numpy()
                    e_t = e_t + e_u[-1].numpy()
                    i_t = i_t + i_u[-1].numpy()
                    s[1:].copy_(s_u[:-1])
                    e[1:].copy_(e_u[:-1])
                    i[1:].copy_(i_u[:-1])

                s[0].copy_(torch.from_numpy(b_J * dt * np.exp(-0.5 * (P.mu_0 + muf * P.delta_mu_J) * dt)))
                e[0].zero_()
                i[0].zero_()

                min_step = float(min(
                    s.min().item(), e.min().item(), i.min().item(),
                    float(S.min()), float(P_sp.min()), float(s_t.min()), float(e_t.min()), float(i_t.min())
                ))
                if min_step < min_state_val:
                    min_state_val = min_step

            if nc > 0:
                s_t = s_t + s[-1].numpy()
                e_t = e_t + e[-1].numpy()
                i_t = i_t + i[-1].numpy()
                s_u[nf + 1 :].copy_(s[nf:-1])
                e_u[nf + 1 :].copy_(e[nf:-1])
                i_u[nf + 1 :].copy_(i[nf:-1])
                s[nf + 1 :].copy_(s_u[nf + 1 :])
                e[nf + 1 :].copy_(e_u[nf + 1 :])
                i[nf + 1 :].copy_(i_u[nf + 1 :])
                s[nf].copy_(torch.from_numpy(s_acc))
                e[nf].copy_(torch.from_numpy(e_acc))
                i[nf].copy_(torch.from_numpy(i_acc))

            Mtot_s = torch.matmul(W_obs_t, s).numpy()
            Mtot_e = torch.matmul(W_obs_t, e).numpy()
            Mtot_i = torch.matmul(W_obs_t, i).numpy()
            N_tot_end = Mtot_s[:2].sum(axis=0) + Mtot_e[:2].sum(axis=0) + Mtot_i[:2].sum(axis=0) + s_t + e_t + i_t
            E_end = Mtot_e[:2].sum(axis=0) + e_t
            I_end = Mtot_i[:2].sum(axis=0) + i_t
            prev_end = np.where(N_tot_end > 1e-8, I_end / np.maximum(N_tot_end, 1e-8), 0.0)
            inf_all_end = np.where(N_tot_end > 1e-8, (E_end + I_end) / np.maximum(N_tot_end, 1e-8), 0.0)

            cur_vec = np.concatenate([N_tot_end / P.K_max, I_end / P.K_max, P_sp / 1e10])
            if prev_year_vec is not None:
                poincare_rel_diff = float(np.linalg.norm(cur_vec - prev_year_vec) / max(np.linalg.norm(cur_vec), 1e-12))
            prev_year_vec = cur_vec

            annual_stats.append({
                "year": yr + 1,
                "mean_Ntot": float(N_tot_end.mean()),
                "mean_I": float(I_end.mean()),
                "mean_prev_i": float(prev_end.mean()),
                "mean_prev_ei": float(inf_all_end.mean()),
                "mean_P": float(P_sp.mean()),
                "mean_S": float(S.mean()),
                "poincare_rel_diff": poincare_rel_diff,
            })

            if record_annual_snapshots:
                S_tree_end = Mtot_s[:2].sum(axis=0) + s_t
                raw_fert_end = Mtot_s[2] + ke * Mtot_e[2] + ki * Mtot_i[2] + P.phi_0 * (s_t + ke * e_t + ki * i_t)
                C_end = self.c0 * P.b_0 * raw_fert_end
                Cn_end = C_end ** P.n_H
                Th_end = (P.theta_0 * Cn_crit + Cn_end) / (Cn_crit + Cn_end)
                n20 = Mtot_s[4] + Mtot_e[4] + Mtot_i[4] + s_t + e_t + i_t
                i20 = Mtot_i[4] + i_t
                ei20 = Mtot_e[4] + Mtot_i[4] + e_t + i_t
                n45 = Mtot_s[5] + Mtot_e[5] + Mtot_i[5] + s_t + e_t + i_t
                i45 = Mtot_i[5] + i_t
                ei45 = Mtot_e[5] + Mtot_i[5] + e_t + i_t
                annual_snapshots.append({
                    "year": yr + 1,
                    "N_tot": N_tot_end.copy(),
                    "S_tot": S_tree_end.copy(),
                    "I_tot": I_end.copy(),
                    "Theta": Th_end.copy(),
                    "prev_i": prev_end.copy(),
                    "prev_i_a20": np.where(n20 > 1e-8, i20 / np.maximum(n20, 1e-8), 0.0),
                    "prev_ei_a20": np.where(n20 > 1e-8, ei20 / np.maximum(n20, 1e-8), 0.0),
                    "prev_i_a45": np.where(n45 > 1e-8, i45 / np.maximum(n45, 1e-8), 0.0),
                    "prev_ei_a45": np.where(n45 > 1e-8, ei45 / np.maximum(n45, 1e-8), 0.0),
                    "P": P_sp.copy(),
                    "S": S.copy(),
                })

        return {
            "final_state": {
                "s": s.numpy(), "e": e.numpy(), "i": i.numpy(),
                "s_t": s_t, "e_t": e_t, "i_t": i_t,
                "S": S, "P": P_sp,
            },
            "max_box_ratio": max_box_ratio,
            "min_state_val": min_state_val,
            "poincare_rel_diff": poincare_rel_diff,
            "annual_stats": annual_stats,
            "annual_snapshots": annual_snapshots,
            "traces": {
                "N_tot": np.array(trace_Ntot),
                "I": np.array(trace_I),
                "P": np.array(trace_P),
                "S": np.array(trace_S),
                "b_J": np.array(trace_bJ),
                "B": np.array(trace_B),
                "N_c": np.array(trace_Nc),
            },
            "last_year_fields": {
                "bJ": last_year_bJ,
                "S": last_year_S,
                "P": last_year_P,
                "H": last_year_H,
                "Theta": last_year_Theta,
                "sigma": last_year_sigma,
            },
        }
