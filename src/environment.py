"""Optional reconstruction from external aligned covariates and host records."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from model import DATA, OUT

LON_MIN, LON_MAX = -117.5, -108.5
LAT_STUDY_MIN, LAT_STUDY_MAX = 43.0, 49.0
LAT_MAX_FULL = 49.5
N_ROWS, N_COLS = 650, 900
DLON, DLAT = 0.01, 0.01


def compute_subalpine_candidate_mask(npz):
    """Exclude non-subalpine plains, arid steppe, and hot valleys using physical bounds."""
    return (
        npz["in_study_mask"].astype(bool)
        & (npz["dem"] >= 1200.0)
        & (npz["ppt_ann"] >= 340.0)
        & (npz["tmean_07"] <= 20.5)
    )


def host_suitability(npz, cand_mask, records):
    """Build host suitability q_h(x) without FIA labels (0.60 Spline-Logistic + 0.40 biophysical)."""
    dem = npz["dem"]
    t07 = npz["tmean_07"]
    pann = npz["ppt_ann"]
    p09 = npz["ppt_09"]
    tpi = npz["tpi"]

    gbif = pd.read_csv(records, usecols=["decimalLatitude", "decimalLongitude"])
    gbif = gbif[
        (gbif["decimalLongitude"] >= LON_MIN) & (gbif["decimalLongitude"] <= LON_MAX) &
        (gbif["decimalLatitude"] >= LAT_STUDY_MIN) & (gbif["decimalLatitude"] <= LAT_STUDY_MAX)
    ].copy()
    rr = np.clip(((LAT_MAX_FULL - gbif["decimalLatitude"].values) / DLAT).astype(int), 0, N_ROWS - 1)
    rc = np.clip(((gbif["decimalLongitude"].values - LON_MIN) / DLON).astype(int), 0, N_COLS - 1)
    gbif["r"], gbif["c"] = rr, rc
    gbif = gbif[npz["in_study_mask"][rr, rc] & (dem[rr, rc] >= 1350.0) & (t07[rr, rc] <= 19.5)].copy()
    gbif["cell10"] = (gbif["r"] // 10).astype(str) + "_" + (gbif["c"] // 10).astype(str)
    gbif_thin = gbif.groupby("cell10").first().reset_index()

    rng = np.random.default_rng(42)
    bg_rc = np.argwhere(cand_mask)
    sel = rng.choice(len(bg_rc), size=5000, replace=False)
    r_b, c_b = bg_rc[sel, 0], bg_rc[sel, 1]

    lon_centers = LON_MIN + (np.arange(N_COLS) + 0.5) * DLON
    lat_centers = LAT_MAX_FULL - (np.arange(N_ROWS) + 0.5) * DLAT
    bg_df = pd.DataFrame({
        "decimalLongitude": lon_centers[c_b],
        "decimalLatitude": lat_centers[r_b],
        "dem_m": dem[r_b, c_b],
        "tmean_07": t07[r_b, c_b],
        "ppt_ann": pann[r_b, c_b],
        "vpdmax_09": npz["vpdmax_09"][r_b, c_b],
    })

    feats = ["dem", "tmean_07", "tmean_ann", "tmin_01", "ppt_ann", "ppt_09", "vpdmax_09", "slope", "tpi"]
    X_tr = np.vstack([
        np.column_stack([npz[k][gbif_thin["r"].values, gbif_thin["c"].values] for k in feats]),
        np.column_stack([npz[k][r_b, c_b] for k in feats]),
    ])
    y_tr = np.concatenate([np.ones(len(gbif_thin)), np.zeros(len(r_b))])

    clf = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=2),
        LogisticRegression(C=0.25, max_iter=1000),
    )
    clf.fit(X_tr, y_tr)

    cand_idx = np.argwhere(cand_mask)
    X_cand = np.column_stack([npz[k][cand_idx[:, 0], cand_idx[:, 1]] for k in feats])
    p_sdm = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    p_sdm[cand_idx[:, 0], cand_idx[:, 1]] = clf.predict_proba(X_cand)[:, 1].astype(np.float32)

    s_temp = np.exp(-0.5 * ((t07 - 12.6) / 2.0) ** 2)
    s_cold = 1.0 / (1.0 + np.exp(-(t07 - 9.0) / 1.0))
    s_warm = 1.0 / (1.0 + np.exp((t07 - 15.6) / 0.85))
    s_ppt = (1.0 / (1.0 + np.exp(-(pann - 620.0) / 150.0))) * (1.0 / (1.0 + np.exp(-(p09 - 32.0) / 10.0)))
    s_tpi = 1.0 / (1.0 + np.exp(-(tpi + 10.0) / 25.0))
    p_phys = np.where(cand_mask, s_warm * s_cold * (0.45 * s_temp + 0.35 * s_ppt + 0.20 * s_tpi), 0.0)

    qh_raw = np.where(cand_mask, 0.60 * p_sdm + 0.40 * p_phys, 0.0)
    scale995 = float(np.percentile(qh_raw[cand_mask], 99.5))
    qh = np.clip(qh_raw / max(scale995, 1e-6), 0.0, 1.0).astype(np.float32)
    return qh, bg_df


def hazard(npz, qh):
    """Build pure biophysical PRISM 30s pathogen hazard q_z and host-gated q_e."""
    in_study = npz["in_study_mask"].astype(bool)
    p_sum = npz["ppt_07"] + npz["ppt_08"]
    m_wet = np.clip((p_sum - 30.0) / 80.0, 0.0, 1.0)
    m_vpd = np.clip((22.0 - npz["vpdmax_09"]) / 13.0, 0.0, 1.0)
    t_as = npz["tmean_AS"]
    m_temp = np.exp(-0.5 * ((t_as - 11.2) / 3.8) ** 2) * np.clip((19.0 - t_as) / 4.0, 0.0, 1.0)
    m_mar = np.clip((30.0 - npz["seasonality"]) / 9.0, 0.15, 1.0)

    qz_raw = np.where(in_study, (0.45 * m_wet + 0.25 * m_vpd + 0.30 * m_mar) * (0.40 + 0.60 * m_temp), 0.0)
    scale_qz = float(np.percentile(qz_raw[in_study], 99.5))
    qz = np.clip(qz_raw / max(scale_qz, 1e-6), 0.0, 1.0).astype(np.float32)

    qe_geom_raw = np.where(in_study & (qh > 0.02), np.sqrt(qh) * qz, 0.0)
    s_geom = float(np.percentile(qe_geom_raw[in_study & (qh > 0.1)], 99.5))

    qe_geom = np.clip(qe_geom_raw / max(s_geom, 1e-6), 0.0, 1.0).astype(np.float32)
    return qz, qe_geom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('host_records', type=Path)
    args = parser.parse_args()
    names = ('in_study_mask dem tmean_07 tmean_ann tmin_01 ppt_ann ppt_09 '
             'vpdmax_09 slope tpi ppt_07 ppt_08 tmean_AS seasonality').split()
    with np.load(args.features, allow_pickle=False) as f:
        cov = {k: f[k] for k in names}
    mask = compute_subalpine_candidate_mask(cov)
    qh, background = host_suitability(cov, mask, args.host_records)
    qz, qe = hazard(cov, qh)
    fields = dict(candidate=mask[50:], qh=qh[50:], qz=qz[50:], qe=qe[50:])
    with np.load(DATA/'surfaces.npz') as ref:
        for key, value in fields.items():
            np.testing.assert_allclose(value, ref[key], rtol=0, atol=2e-7, err_msg=key)
    with np.load(DATA/'sampling.npz') as sample:
        np.testing.assert_allclose(background.iloc[:, :2].values, sample['background'], rtol=0, atol=1e-10)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'surfaces.npz', **fields)
    print('PASS: environmental surfaces and background points')


if __name__ == '__main__':
    main()
