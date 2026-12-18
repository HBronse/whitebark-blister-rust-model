"""Analysis figures in geographic coordinates; site locations use grid centroids."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from model import DATA, OUT

EXTENT = [-117.5, -108.5, 43, 49]


def axes(rows, cols, size):
    fig, ax = plt.subplots(rows, cols, figsize=size, layout='constrained', squeeze=False,
                           sharex=True, sharey=True)
    for i, a in enumerate(ax.flat):
        a.set(xlim=EXTENT[:2], ylim=EXTENT[2:], aspect=1.44,
              xticks=[-116, -114, -112, -110], yticks=[44, 46, 48])
        if i >= (rows-1)*cols:
            a.set_xlabel('Longitude (°)')
        if i % cols == 0:
            a.set_ylabel('Latitude (°N)')
        a.tick_params(labelsize=8)
        for edge in a.spines.values():
            edge.set_color('#a2adb5')
    return fig, ax.ravel()


def layer(ax, x, palette):
    return ax.imshow(x, origin='upper', extent=EXTENT, cmap=palette, vmin=0, vmax=1,
                     interpolation='nearest', aspect=1.44)


def save(fig, n):
    fig.savefig(OUT / f'figure{n:02d}.png', dpi=240, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def draw(net, points, zones, times, years, hosts, infected, regen):
    with np.load(DATA/'sampling.npz') as f, np.load(DATA/'surfaces.npz') as env:
        np.testing.assert_array_equal([len(f[k]) for k in ('fia','gryn','background')], [811,134,5000])
        fig, (a,) = axes(1, 1, (7, 6.5))
        layer(a, env['candidate'], ListedColormap(['#f6f3ed','#dbe8e1']))
        for k, color, marker, sz in [('background','#d39e49','.',6), ('fia','#006353','^',10), ('gryn','#1a5fa0','D',12)]:
            a.scatter(*f[k].T, color=color, marker=marker, s=sz, lw=0, label=f'{k.upper()} ({len(f[k]):,})')
        a.legend(loc='lower left', fontsize=8)
        a.set_title('Survey locations and subalpine background')
        save(fig, 2)
        fig, axs = axes(1, 3, (11, 4))
        for a, k, text in zip(axs, ['qh','qz','qe'], ['Host suitability','Pathogen hazard','Disease suitability']):
            layer3 = layer(a, np.ma.masked_equal(env[k], 0), 'viridis')
            a.set_title(text)
        fig.colorbar(layer3, ax=axs.tolist(), shrink=.78)
        save(fig, 3)
    active = net['active_mask']
    for n, dates, fields, color, title in [
            (5, [f'Year {i}' for i in times]+['Periodic mean'], hosts, '#08765d', 'Total density ≥ 1,000 trees per km²'),
            (8, years, infected, '#9d382e', 'Stand detection probability ≥ 0.5 (12 trees)'),
            (9, years, regen, '#08765d', 'Effective regeneration: Θ(C) ≥ 0.5')]:
        fig, axs = axes(2, 3, (10, 7))
        for a, year, mask in zip(axs, dates, fields):
            grid = np.full(active.shape, np.nan)
            grid[active] = mask
            layer(a, grid, ListedColormap(['#e0e5e8',color]))
            a.set_title(f'{year}  ·  {mask.sum():,} patches', fontsize=10)
        fig.suptitle(title)
        save(fig, n)
    fig, axs = axes(2, 2, (8, 8))
    for i, (label, dates) in enumerate([('calibration','2013–2018'), ('validation','2019–2024')]):
        visits = points[points.period == label]
        for j, k in enumerate(['observed','prediction']):
            a = axs[2*i+j]
            layer(a, np.where(active, 1., np.nan), ListedColormap(['#e0e5e8']))
            sc = a.scatter(net['patch_lon'][visits.pidx], net['patch_lat'][visits.pidx], c=100*visits[k],
                           s=10, cmap='magma_r', vmin=0, vmax=100, edgecolors='#394351', linewidths=.18)
            a.set_title(f'{dates}  ·  {k.capitalize()}', fontsize=10)
    fig.colorbar(sc, ax=axs.tolist(), shrink=.68, label='Prevalence (%)')
    save(fig, 6)
    fig, a = plt.subplots(figsize=(7, 4), layout='constrained')
    x = np.arange(len(zones))
    a.bar(x-.18, 100*zones.prediction, width=.36, color='#28577e', label='Model')
    a.bar(x+.18, 100*zones.observed, width=.36, yerr=100*zones.half_width, capsize=4,
          color='#df8d52', label='Survey estimate (95% CI)')
    a.set(xticks=x, xticklabels=zones.zone, ylim=(0, 100), ylabel='Prevalence (%)', title='Validation by zone, 2019–2024')
    a.legend(loc='upper right')
    save(fig, 7)
