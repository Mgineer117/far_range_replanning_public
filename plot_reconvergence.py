"""Figure and summary table for the cost-of-reconvergence experiment.

Reads a reconvergence results file and writes a PNG and PDF next to it:

    python plot_reconvergence.py                                          # results/reconvergence.png
    python plot_reconvergence.py results/reconvergence_test_capped.json   # results/reconvergence_capped.png
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else 'results/reconvergence_test.json'
OUT = SRC.replace('_test', '').replace('.json', '')
INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e6e5e0', '#ffffff'
CATS = [  # key, label, color, marker
    ('both', 'FRG and replan feasible', '#2a78d6', 'o'),
    ('replan_only', 'FRG infeasible, replan feasible', '#eb6834', '^'),
    ('neither', 'Both infeasible', '#52514e', 'x'),
    ('frg_only', 'FRG feasible, replan infeasible', '#6250d6', 's'),
]


def category(c):
    if c['frg_feasible'] and c['replan_feasible']:
        return 'both'
    if c['replan_feasible']:
        return 'replan_only'
    if c['frg_feasible']:
        return 'frg_only'
    return 'neither'


cases = json.load(open(SRC))['cases']
t = np.array([c['time_remaining_h'] for c in cases])
s = np.array([c['offset_size_m'] for c in cases])/1000
cat = np.array([category(c) for c in cases])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
for a in (a1, a2):
    a.set_facecolor(SURF)
    for side in ('top', 'right'):
        a.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        a.spines[side].set_color(MUTED)
    a.tick_params(colors=MUTED, labelsize=9)
    a.grid(color=GRID, lw=.6)
    a.set_axisbelow(True)

# (a) Outcome of every case, by time remaining and offset size
for key, label, color, marker in CATS:
    k = cat == key
    if k.any():
        kw = dict(color=color, lw=1.4) if marker == 'x' else dict(color=color, edgecolor=SURF, linewidth=.8)
        a1.scatter(t[k], s[k], s=30, marker=marker, label=f'{label} ({k.sum()})', zorder=3, **kw)
a1.set_xlabel('Time remaining at disturbance (h)', color=MUTED, fontsize=10)
a1.set_xlim(6, 0)  # read left to right as the transfer progresses
a1.set_ylabel('Position offset (km)', color=MUTED, fontsize=10)
a1.set_title('(a) Feasibility of FRG and the replan', loc='left', color=INK, fontsize=11)
fig.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=8.5, loc='lower center',
           ncol=4, labelcolor=INK)

# (b) Penalty against offset size, jointly feasible cases. Offset and time
# remaining are tied by the range-scaled disturbance model, so time is shown as
# color rather than as a separate panel: a time effect would appear as colors
# separating at the same offset.
both = [c for c in cases if 'penalty_m_s' in c]
tb = np.array([c['time_remaining_h'] for c in both])
sb = np.array([c['offset_size_m'] for c in both])/1000
pb = np.array([c['penalty_m_s'] for c in both])
ramp = LinearSegmentedColormap.from_list('time', ['#bfe3da', '#0f4c45'])  # one hue, light = late
a2.axhline(0, color=MUTED, lw=1, zorder=1)
pts = a2.scatter(sb, pb, c=tb, cmap=ramp, vmin=1, vmax=5, s=32, edgecolor=MUTED,
                 linewidth=.5, zorder=3)
bar = fig.colorbar(pts, ax=a2, pad=.02, fraction=.05)
bar.set_label('Time remaining at disturbance (h)', color=MUTED, fontsize=9)
bar.ax.tick_params(colors=MUTED, labelsize=8)
bar.outline.set_visible(False)
a2.set_xlabel('Position offset (km)', color=MUTED, fontsize=10)
a2.set_ylabel(r'Penalty $\Delta v_\mathrm{FRG}-\Delta v_\mathrm{replan}$ (m/s)', color=MUTED, fontsize=10)
a2.set_title(f'(b) Penalty, {len(both)} jointly feasible cases', loc='left', color=INK, fontsize=11)

fig.tight_layout(rect=(0, .07, 1, 1))
fig.savefig(f'{OUT}.png', dpi=200, facecolor=SURF)
fig.savefig(f'{OUT}.pdf', facecolor=SURF)

# Outcomes and penalty by stage of the transfer
edges = [6, 4, 2, 0]
print(f"{'time remaining':>16} {'cases':>6} " + ' '.join(f'{k:>12}' for k, *_ in CATS)
      + f" {'median penalty':>15}")
for hi, lo in zip(edges[:-1], edges[1:]):
    k = (t <= hi) & (t > lo)
    pen = [c['penalty_m_s'] for c, kk in zip(cases, k) if kk and 'penalty_m_s' in c]
    med = f'{np.median(pen):.2f} m/s' if pen else '-'
    print(f'{lo:>7g}-{hi:g} h      {k.sum():>6} '
          + ' '.join(f'{(cat[k] == key).sum():>12}' for key, *_ in CATS) + f' {med:>15}')
if len(pb):
    print(f'\npenalty on {len(pb)} jointly feasible cases: median {np.median(pb):.2f} m/s, '
          f'IQR {np.percentile(pb, 25):.2f} to {np.percentile(pb, 75):.2f}, '
          f'negative in {(pb < 0).sum()}')
print(f'\nwrote {OUT}.png and {OUT}.pdf')
