"""Model inputs, field observation scales and reproducibility tests."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
import model, survey, solver, host, calibration, experiments as ex, spectrum
from model import DATA, OUT, REF, P


def read(name):
    return json.loads((REF / (name + '.json')).read_text(encoding='utf8'))


def write(name, obj):
    text = json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.item())
    (OUT / (name + '.json')).write_text(text + '\n', encoding='utf8')


def close(x, y, label='', rtol=2e-6, atol=1e-8):
    np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, equal_nan=False, err_msg=label)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def archive(folder, name):
    with np.load(folder / (name + '.npz'), allow_pickle=False) as data:
        return dict(data)


def network():
    env = archive(DATA, 'surfaces')
    mask = env['candidate'].astype(bool)
    def blocks(x):
        return x.reshape(120, 5, 180, 5).sum(axis=(1, 3))
    count = blocks(mask)
    def mean(key):
        return blocks(np.where(mask, env[key], 0.0)) / np.maximum(count, 1)
    qh, qz, qe = map(mean, ['qh', 'qz', 'qe'])
    act = (count >= np.ceil(25 * model.MIN_SUBALPINE_FRAC)) & (qh >= model.QH_PATCH_CUTOFF)
    core = act & (qz >= model.QZ_REFUGIA_CUTOFF)
    lat = model.LAT_STUDY_MAX - (np.arange(120) + 0.5) * model.STEP_DEG
    lon = model.LON_MIN + (np.arange(180) + 0.5) * model.STEP_DEG
    r, c = np.nonzero(act)
    net = dict(active_mask=act, core_mask=core, refugia_mask=act & ~core, subpixel_count=count,
               patch_rc=np.column_stack([r, c]), lat_centers=lat, lon_centers=lon,
               patch_lat=lat[r], patch_lon=lon[c])
    for k, v in [('qh', qh), ('qz', qz), ('qe', qe)]:
        net[k + '_grid'] = np.where(core if k == 'qe' else act, v, 0.)
        net['patch_' + k] = net[k + '_grid'][act]
    for k, value in archive(DATA, 'network').items():
        close(net[k], value, k, 0, 1e-12)
    close([act.sum(), core.sum(), (act & ~core).sum()], [7104, 6920, 184])
    index = host.build_patch_indexer(net)
    np.testing.assert_array_equal(index(lat[r], lon[c]), np.arange(len(r)))
    np.testing.assert_array_equal(index([49.01, 42.99, 46, 46], [-115, -115, -118, -108]), -1)
    return net


def ratio(frame, pool=True):
    counts = frame.groupby('site_id')[['y', 'm']].sum() if pool else frame
    return survey.cluster_ratio_stats(counts.y.values, counts.m.values)


def inputs(net):
    visits = pd.read_csv(DATA / 'visits.csv', float_precision='round_trip')
    require((visits.m > 0).all() and visits.y.between(0, visits.m).all(), 'Survey counts')
    require(visits.pidx.between(0, 7103).all() and visits.year.between(2013, 2024).all(), 'Visit domain')
    close(visits.y_det, (visits.y > 0).astype(int))
    close(visits.is_fia, (visits.src == 'FIA').astype(float))
    close(visits.deff_wt, np.where(visits.is_fia, 1/2.5, 1/6))
    tr = visits[visits.year <= 2018].copy()
    te = visits[visits.year >= 2019].copy()
    close([len(tr), len(te), tr.site_id.nunique(), te.site_id.nunique(),
           len(set(tr.site_id) & set(te.site_id))], [594, 472, 495, 409, 158])
    pairs = tr[tr.offset_sample == 1]
    f, g = [ratio(pairs[pairs.src == k]) for k in ['FIA', 'GRYN']]
    delta = g['eta'] - f['eta']
    se = np.sqrt(g['var_eta'] + f['var_eta'])
    close([f['k'], g['k'], delta, se], [73, 64, .49952212725, .27761324209])
    prior = survey.initial_component(net, tr[tr.year <= 2016], delta)
    p = np.where(net['patch_qe'] > 0, expit(prior + np.load(DATA / 'spatial_adjustment.npy')), 0.)
    close(p, archive(REF, 'baseline')['p_init_2013'], 'Initial field', atol=2e-7)
    return tr, te, delta, se, p


def seeds(net, visits, delta):
    occ = archive(DATA, 'occurrences')
    fia = pd.read_csv(DATA / 'inventory.csv')
    live = fia[(fia.has_live_pial == 1) & fia.MEASYEAR.between(2013, 2021)]
    occupied = np.zeros(len(net['patch_qe']), bool)
    occupied[np.r_[live.pidx.values, occ['host'], occ['transects']]] = True
    p = np.zeros(len(occupied))
    z4 = visits.zone.str.startswith('Z4')
    selected = visits[(visits.y > 0) & (visits.year <= 2021) & (z4 | (visits.year >= 2017))]
    for i, v in selected.groupby('pidx'):
        if net['patch_qe'][i] > 0:
            raw = np.clip(v.y.sum() / v.m.sum(), .03, .92)
            p[i] = np.clip(expit(logit(raw) + delta * np.average(v.is_fia, weights=v.m)), .08, .78)
    for i in occ['rust']:
        if net['patch_qe'][i] > 0 and p[i] == 0:
            p[i] = .25
    close([occupied.sum(), (p > 0).sum()], [968, 212])
    close(p, archive(REF, 'spread')['p_init'], 'Spread seeds')
    return occupied, p


def validation(tr, te, delta, se, baseline):
    summary = {'FIA_offset': delta, 'offset_SE': se}
    points = []
    for name, v in [('calibration', tr), ('validation', te)]:
        v['raw'] = baseline['snap_prev_i_a20'][v.year - 2013, v.pidx].astype(float)
        v['prediction'] = expit(logit(v.raw.clip(1e-5, 1-1e-5)) - delta * v.is_fia)
        v['observed'] = v.y / v.m
        last = v.sort_values(['src', 'site_id', 'year']).drop_duplicates('site_id', keep='last').copy()
        last['period'] = name
        points.append(last)
        summary[name] = {k: np.average(last[k], weights=last.m) for k in ['observed', 'prediction']}
        summary[name].update(visits=len(v), sites=len(last))
    close([[summary[k]['observed'], summary[k]['prediction']] for k in ('calibration','validation')],
          [[.238720115, .195427165], [.264855356, .254506046]], 'Last-visit means')
    points = pd.concat(points)
    points.to_csv(OUT / 'figure06.csv', index=False)
    nll = -(tr.deff_wt * (tr.y*np.log(tr.prediction) + (tr.m-tr.y)*np.log1p(-tr.prediction))).sum()
    close(nll, read('calibration')[0]['nll_train'], 'Baseline weighted NLL')
    summary['NLL'] = nll
    nu = survey.fit_detection_exponent(tr.prediction.values, tr.m.values, tr.y_det.values)
    metrics, _ = survey.eval_detection_metrics(te.prediction.values, te.m.values, te.y.values, te.y_det.values, nu)
    summary['model'] = dict(nu=nu, **metrics)
    close(summary['model']['nu'], .818816598, atol=2e-5)
    rows = []
    for z, v in te.groupby('zone'):
        f, g = ratio(v[v.src == 'FIA'], False), ratio(v[v.src == 'GRYN'])
        wf, wg = 1/(f['var_eta']+se**2), 1/g['var_eta']
        eta = (wf*(f['eta']+delta) if wf else 0) + (wg*g['eta'] if wg else 0)
        obs = expit(eta / (wf+wg))
        half = 1.96 * obs*(1-obs) / np.sqrt(wf+wg)
        pred = np.average(v.raw, weights=v.m)
        rows.append(dict(zone=z[:2], visits=len(v), observed=obs, half_width=half, prediction=pred))
    zones = pd.DataFrame(rows)
    zones.to_csv(OUT / 'figure07.csv', index=False)
    summary['zone_RMSE_pp'] = 100*np.sqrt(np.mean((zones.prediction-zones.observed)**2))
    close(summary['zone_RMSE_pp'], 9.287716)
    require(((zones.prediction-zones.observed).abs() <= zones.half_width).all(), 'Zone comparison')
    return points, zones, summary


def disease_free(occupied):
    sol = solver.Solver()
    st = sol.init_from_E0_plus(spore_seed_core=0., inf_frac_seed=0.)
    st['s'][:, ~occupied] = 0.
    for k in ['s_t', 'S']:
        st[k][~occupied] = 0.
    initial = host.extract_host_fields_from_state(sol, st)['N_tot']
    results = host.disease_free(sol, st, years=160)
    fields = np.stack([initial] + [s['N_tot'] for s in results['annual_snapshots']])
    close(fields, archive(REF, 'stands')['df_N_tot'], 'Disease-free trajectory')
    np.savez_compressed(OUT / 'disease_free.npz', df_N_tot=fields)


def spread(p):
    sol = solver.Solver()
    state = sol.init_from_empirical_field(p)
    state['P'][:] = 0.
    initial = host.extract_host_fields_from_state(sol, state)
    snaps = sol.run(state, years=18, record_annual_snapshots=True)['annual_snapshots']
    result = dict(years=np.arange(2021, 2040), p_init=p)
    for key, field in [('prev_a20', 'prev_i_a20'), ('N_tot', 'N_tot')]:
        result[key] = np.array([initial[key]] + [s[field] for s in snaps], dtype=np.float32)
    for k, value in archive(REF, 'spread').items():
        close(result[k], value, k)
    np.savez_compressed(OUT / 'spread.npz', **result)


def baseline(p):
    sol = solver.Solver()
    state = sol.init_from_empirical_field(p)
    snaps = []
    for n in (12, 26):
        result = sol.run(state, years=n, record_monthly_last_k_years=1, record_annual_snapshots=True)
        require(result['min_state_val'] >= -1e-10, 'Negative state')
        state = result['final_state']
        snaps.extend(result['annual_snapshots'])
        if n == 12:
            np.savez(OUT / 'checkpoint.npz', **{'final_'+k: v for k, v in state.items()})
    sim = dict(years=np.arange(2013, 2051), p_init_2013=p)
    for k, value in archive(REF, 'baseline').items():
        if k.startswith('snap_'):
            sim[k] = np.array([sn[k[5:]] for sn in snaps], np.float32)
        close(sim[k], value, k, atol=1e-7)
    stands = archive(REF, 'stands')
    for field, key in [('S_tot', 'coupled_S_healthy'), ('Theta', 'coupled_Theta')]:
        sim[field] = np.array([sn[field] for sn in snaps], np.float32)
        close(sim[field][stands['target_years']-2013], stands[key], field)
    np.savez_compressed(OUT / 'baseline.npz', **sim)


def candidates(tr, delta, p):
    sol = solver.Solver()
    rows = []
    for i, (u, v) in enumerate([(1,1), (.75,1), (1.25,1), (1,.7), (1,1.3)]):
        row = calibration.eval_train_nll(P.beta_max_bar*u, P.kappa_R*v, p, tr, delta, sol)
        for k, expected in read('calibration')[i].items():
            close(row[k], expected, k, atol=1e-16)
        rows.append(row)
        print('Candidate', i+1, 'NLL', row['nll_train'], flush=True)
    write('calibration', rows)


def convergence(full=False):
    rows = {}
    for key, ref in read('convergence').items():
        if not full and ref['mode'] == 'uniform':
            continue
        s = solver.Solver(spatial=False, Mt=ref['Mt'], mode=ref['mode'], a_split=40.)
        st = s.init_from_E0_plus(spore_seed_core=1e7, inf_frac_seed=.1)
        result = s.run(st, years=40)
        last = result['annual_stats'][-1]
        rows[key] = dict(N_tot=last['mean_Ntot'], prev_i=last['mean_prev_i'], P_mean=last['mean_P'],
                         max_box_ratio=result['max_box_ratio'], min_state_val=result['min_state_val'])
        for field, x in rows[key].items():
            close(x, ref[field], key + '/' + field)
    if full:
        for field in ['N_tot', 'prev_i']:
            a, b, c = [rows['uniform_Mt'+str(n)][field] for n in (24, 48, 96)]
            rows['order_'+field] = np.log2(abs((a-b)/(b-c)))
    write('convergence' if full else 'patch_test', rows)


def spectra(net, mt):
    _, fft = model.check_kernels_and_bounds(net)
    v = spectrum.compute_network_spectra_mt(net, fft, mt, mt == 24)
    ref = read('thresholds')['level2_mt_convergence_check']['Mt'+str(mt)]
    for k in ['T0_net_per', 'R0_net_per_E0plus', 'sigma_min_spatial_net', 'E0_Ntot_mean', 'E0_strict_pos_patches']:
        close(v[k], ref[k], k)
    require(v['E0_net_res'] < 1e-9, 'Orbit residual')
    if mt == 24:
        regenerated = archive(OUT, 'orbit')
        for k, x in archive(DATA, 'orbit').items():
            close(regenerated[k], x, k, atol=2e-7)
    write('spectrum'+str(mt), v)


def table3(results, net):
    rows = []
    masks = ex._build_control_masks(net)
    local = {'S1': 'core_ge0p45', 'S4b': 'core_ge0p45', 'S4a': 'ref_ring3'}
    for name, r in results.items():
        if not name.startswith('S'):
            continue
        label = name.split('_')[0]
        if label in local:
            n = np.sum(masks[local[label]] & ~net['refugia_mask'])
            close(n, r['local_mask_count'], name)
        else:
            n = 0 if label == 'S0' else net['active_mask'].sum()
        for col in ['mean_Ntot', 'mean_Stot', 'mean_prev_a20', 'regen_pct']:
            close(r[col][-1], r['end_'+col], name)
        rows.append(dict(scenario=label, treated_pct=100*n/net['active_mask'].sum(), R0=r['R0_ctrl_per'],
                         density=r['end_mean_Ntot'], susceptible=r['end_mean_Stot'],
                         prevalence_pct=100*r['end_mean_prev_a20'], regeneration_pct=r['end_regen_pct']))
    table = pd.DataFrame(rows).set_index('scenario')
    require(len(table) == 9, 'Table 3 scenarios')
    close(table.loc['S5a', 'regeneration_pct'], 32.587, atol=.001)
    close(table.loc['S3b', 'prevalence_pct'], .884546, atol=.00001)
    for col in ['density', 'susceptible']:
        table[col+'_change_pct'] = 100*(table[col]/table.loc['S0', col]-1)
    table.to_csv(OUT / 'table03.csv')


def management(net, p):
    baseline(p)
    results = ex.management()
    results['_delayed_start_2035'] = ex.run_delayed_start_sensitivity()
    ref = read('management')
    for name, r in results.items():
        if not name.startswith('_'):
            for key in ['mean_Ntot', 'mean_Stot', 'mean_prev_a20', 'regen_pct', 'R0_ctrl_per']:
                close(r[key], ref[name][key], name + '/' + key)
    for name, r in ref['_delayed_start_2035'].items():
        for k, v in r.items():
            close(results['_delayed_start_2035'][name][k], v, name + '/' + k)
    table3(results, net)
    write('management', results)


def sensitivity():
    actual = ex.sensitivity(500)
    ref = read('sensitivity')
    for k in ['prcc_prev', 'prcc_N_ret', 'prcc_logP']:
        close(actual[k], ref[k], k, atol=1e-6)
    for k, v in ref['spatial_kernel_R0_sensitivity'].items():
        close(actual['spatial_kernel_R0_sensitivity'][k], v, k)
    write('sensitivity', actual)


def relay():
    results = ex.relay_scan(read('thresholds'))
    ref = read('relay')
    for k, v in ref['network_runs_2013_2050'].items():
        for field in ['mean_Ntot', 'mean_prev_a20']:
            close(results['network_runs_2013_2050'][k][field], v[field], k)
    for name, trajectory in ref['single_patch_trajectories_600yr'].items():
        for field in ['N_tot', 'prev_i']:
            close(results['single_patch_trajectories_600yr'][name][field], trajectory[field], name)
    for k in ['eta_R', 'N_mean', 'prev_mean']:
        close([r[k] for r in results['single_patch_scan']], [r[k] for r in ref['single_patch_scan']], k)
    write('relay', results)


def report(net, tr, te, delta, se, occupied, plots=True):
    cfg = read('thresholds')
    params = cfg['level2_spectra_and_thresholds']
    kernels, _ = model.check_kernels_and_bounds(net)
    for name, vals in kernels.items():
        for k, v in vals.items():
            close(v, cfg['level2_dispersal_kernels'][name][k], name+'/'+k)
    bounds = model.verify_phenology_and_H_bounds(net)
    for k, value in bounds.items():
        close(value, cfg['level2_phenology_and_H_bounds'][k], k, atol=1e-15)
    write('bounds', bounds)
    patch = model.single_patch_spectra()
    for k, value in patch.items():
        close(value, params[k], k)
    write('single_patch', patch)
    write('kernels', kernels)
    folds = ex.folds(cfg)
    write('folds', folds)
    close(folds['hom_fold_point'][0], patch['sigma_min_hom'])
    close(params['sigma_min_spatial_net'], P.theta_0 / params['T0_net_per'])
    convergence()
    base, stands, inf = [archive(REF, k) for k in ['baseline', 'stands', 'spread']]
    pts, zones, stats = validation(tr, te, delta, se, base)
    years = stands['target_years']
    close(stands['coupled_N_tot'], base['snap_N_tot'][years-2013])
    close(stands['coupled_prev_a20'], base['snap_prev_i_a20'][years-2013])
    orbit = archive(DATA, 'orbit')
    total = np.einsum('bo,bxy->oxy', orbit['W_A']+orbit['W_J'], orbit['bJ_star']).mean(0)[net['active_mask']]
    close(total, stands['E0_N_tot'])
    close([np.sum(total>=1000), np.sum(stands['df_N_tot'][0]>0)], [5812, occupied.sum()])
    np.testing.assert_array_equal(stands['df_N_tot'][0] > 0, occupied)
    times = [0, 30, 60, 100, 160]
    hosts = np.vstack([stands['df_N_tot'][times], stands['E0_N_tot']]) >= 1000
    detection = 1-(1-inf['prev_a20'][years-2021].astype(float))**(12**stats['model']['nu'])
    infected = detection >= .5
    regen = stands['coupled_Theta'] >= .5
    healthy = stands['coupled_S_healthy'] >= 1000
    close(hosts.sum(1), [922, 3386, 3697, 3904, 4091, 5812])
    close([v.sum(1)[[0,-1]] for v in (infected, regen, healthy)], [[204,2456],[3208,1235],[5668,5447]])
    pd.DataFrame(dict(elapsed_years=times+['periodic_mean'], patches=hosts.sum(1))).to_csv(OUT/'figure05.csv', index=False)
    pd.DataFrame(dict(year=years, detection=infected.sum(1), regeneration=regen.sum(1),
                      susceptible_ge1000=healthy.sum(1))).to_csv(OUT/'figures08_09.csv', index=False)
    stats.update(host_seeds=int(occupied.sum()), high_density=hosts.sum(1).tolist(), detection=infected.sum(1).tolist(),
                 regeneration=regen.sum(1).tolist(), map_years=years.tolist())
    write('summary', stats)
    lhs = archive(REF, 'lhs')
    sensitivity_ref = read('sensitivity')
    design = .8 + .4*ex.qmc.LatinHypercube(d=11, seed=2026).random(500)
    close(lhs['multipliers'], design, 'Latin hypercube')
    prcc = {'parameter': sensitivity_ref['param_names']}
    for field, key in [('prevalence','prcc_prev'), ('retention','prcc_N_ret'), ('logP','prcc_logP')]:
        coeff, _ = ex.partial_rank_corr(design, lhs[field])
        close(coeff, sensitivity_ref[key], key, atol=1e-6)
        prcc[key] = coeff
    pd.DataFrame(prcc).to_csv(OUT/'figure10_prcc.csv', index=False)
    rel = read('relay')['network_runs_2013_2050']['1.00']
    close(rel['mean_prev_a20'], base['snap_prev_i_a20'].mean(1), 'Figure 4 baseline')
    close(rel['mean_Ntot'], base['snap_N_tot'].mean(1), 'Figure 4 density')
    scenarios = read('management')
    table3(scenarios, net)
    for k, field in [('mean_Ntot','snap_N_tot'), ('mean_prev_a20','snap_prev_i_a20')]:
        close(scenarios['S0_StatusQuo'][k], base[field][12:].mean(1), k)
    pd.DataFrame(read('calibration')).to_csv(OUT / 'candidate_pairs.csv', index=False)
    if plots:
        import figures
        figures.draw(net, pts, zones, times, years, hosts, infected, regen)
        ex.figure4(folds, read('relay'))
        ex.figure10(read('sensitivity'), scenarios)
    print(json.dumps(stats, indent=2))
