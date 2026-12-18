"""Positive single-patch equilibria parameterized by scaled cone density."""
import numpy as np
from scipy.optimize import brentq


def equilibrium_curve(T, z, theta, n):
    """Return the three monotone arcs in y = varsigma*z*w for the two-fold case."""
    if not (T > 0 and z > 0 and 0 < theta < 1 and n > 1):
        raise ValueError('Invalid single-patch parameters')

    def sigma(y):
        return y/z + (theta/T)*(1+y**n)/(theta+y**n)

    def slope(y):
        return 1/z - n*theta*(1-theta)*y**(n-1)/(T*(theta+y**n)**2)

    peak = (theta*(n-1)/(n+1))**(1/n)
    if not (peak < z and slope(peak) < 0 < slope(z)):
        raise ValueError('Expected two stationary points for the baseline patches')
    a = brentq(slope, 0, peak, xtol=1e-14)
    b = brentq(slope, peak, z, xtol=1e-14)
    arcs = []
    for u, v in ((0, a), (a, b), (b, z)):
        if min(sigma(u), sigma(v)) > 1:
            arcs.append((np.array([]), np.array([])))
            continue
        if max(sigma(u), sigma(v)) > 1:
            cut = brentq(lambda y: sigma(y)-1, u, v, xtol=1e-14)
            if sigma(u) > 1:
                u = cut
            else:
                v = cut
        y = np.linspace(u, v, 1201)
        s = sigma(y)
        arcs.append((s, y/(z*s)))
    return arcs, (sigma(b), b/(z*sigma(b))), (sigma(a), a/(z*sigma(a)))


def plot_equilibria(ax, pars):
    theta, n = pars['theta_0'], pars['n_H']
    core, fold, _ = equilibrium_curve(pars['T0_hom_aut'], pars['z_max_hom'], theta, n)
    edge, _, _ = equilibrium_curve(pars['T0_edge'], pars['z_max_edge'], theta, n)
    blue, green = '#2563eb', '#0d9488'
    for arcs, color, label in ((core, blue, r'Core ($q_h=1$)'),
                               (edge, green, rf"Edge ($q_h={pars['edge_qh']:.1f}$)")):
        for i, (s, w) in enumerate(arcs):
            if s.size:
                ax.plot(s, w, color=color, lw=2, label=label if i == 2 else None)
    for value, name, color, ls in (
        (fold[0], 'hom', '#dc2626', '-.'),
        (pars['sigma_min_spatial_net'], 'spatial,net', '#ea580c', ':'),
        (pars['sigma_min_spatial_hom'], 'spatial,hom', '#111827', '--')):
        ax.axvline(value, color=color, ls=ls, lw=1.6, zorder=1.6,
                   label=rf'$\sigma_{{\min}}^{{\mathrm{{{name}}}}}={value:.4f}$')
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=r'Relative fecundity $\varsigma$',
           ylabel=r'Relative density $w^*=N_c^*/K_A$')
    ax.set_title('(a) Equilibria and fecundity bounds', fontweight='bold', pad=6)
    ax.grid(True, alpha=.25)
    ax.set_axisbelow(True)
    ax.legend(loc='center', bbox_to_anchor=(.587, .625), fontsize=8.3,
              labelspacing=.26, borderpad=.30, facecolor='white')
    zoom = ax.inset_axes([.56, .211, .255, .225])
    for s, w in core[:2]:
        zoom.plot(s, w, color=blue, lw=1.5)
    zoom.plot(1/pars['T0_hom_aut'], 0, 'o', ms=4, mfc='white', mec=blue,
              clip_on=False, zorder=5)
    zoom.set(xlim=(.649,.673), ylim=(0,.055), xticks=[.65,.66,.67], yticks=[0,.05])
    zoom.tick_params(labelsize=8, pad=1.5, length=2.5)
    zoom.grid(alpha=.2)
    zoom.set_axisbelow(True)
