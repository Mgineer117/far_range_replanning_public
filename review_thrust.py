"""Summarize thrust-error runs.

    python review_thrust.py results/thrust/b000_part*.json
    python review_thrust.py results/thrust/b100_part*.json

All files given are merged (chunks of the same run). Per error level and method:
safety violation rates (path and missed-burn passive, separately), terminal error,
executed fuel, and the fuel saving vs FRG on flights where both are safe.
"""
import json
import sys

import numpy as np

METHODS = ('FRG', 'learned_only', 'checked_learned', 'checked_during_replanning')
LABEL = {'FRG': 'FRG', 'learned_only': 'Learned', 'checked_learned': 'Checked',
         'checked_during_replanning': 'Handoff'}

cases, setup = {}, None
for path in sys.argv[1:]:
    d = json.load(open(path))
    setup = setup or d['setup']
    cases.update(d['cases'])
print(f"{len(cases)} cases, SCvx buffer {setup['scvx_koz_buffer_m']} m, "
      f"{setup['draws']} draws per error level\n")

unsafe_start = {i for i, c in cases.items() if c.get('start_passive_m', 1e9) < 500.}
if any('start_passive_m' in c for c in cases.values()):
    print(f"{len(unsafe_start)} cases start passively unsafe (missing the first burn at the "
          f"disturbance already enters the KOZ); every method fails passive there.\n"
          f"Passive columns marked * exclude those cases.\n")

levels = [lv for lv in ('none', 'low', 'high') if any(lv in c['levels'] for c in cases.values())]
for level in levels:
    flights = [r for c in cases.values() for r in c['levels'].get(level, [])]
    ok_start = np.array([i not in unsafe_start for i, c in cases.items() for _ in c['levels'].get(level, [])])
    print(f'=== error level: {level}  ({len(flights)} flights per method) ===')
    ideal = [c['switched_ideal'] for c in cases.values() for _ in c['levels'].get(level, [])]
    sw = [f['switched'] for f in flights]
    print(f"handoff switches: {sum(sw)} of {len(sw)} flights "
          f"(ideal decision: {sum(ideal)}; flights where the decision changed: "
          f"{sum(a != b for a, b in zip(sw, ideal))})")
    print(f"{'method':9s} {'path viol':>10s} {'passive viol':>13s} {'any viol':>9s} {'cmd viol':>9s} "
          f"{'pos err med/p95 (m)':>20s} {'vel err med/p95 (m/s)':>23s} {'fuel med':>9s} "
          f"{'passive p5 (m)':>15s} {'viol depth med (m)':>19s} {'passive viol*':>14s}")
    safe = {}
    for mth in METHODS:
        rs = [f[mth] for f in flights]
        path = np.array([not r['path_ok'] for r in rs])
        pas = np.array([not r['passive_ok'] for r in rs])
        cmd = np.array([not r['command_ok'] for r in rs])
        pos = np.array([r['position_m'] for r in rs])
        vel = np.array([r['velocity_m_s'] for r in rs])
        fuel = np.array([r['fuel_m_s'] for r in rs])
        pas_m = np.array([r['pas_m'] for r in rs])
        depth = 500.-pas_m[pas_m < 500.]
        safe[mth] = ~(path | pas | cmd)
        n = len(rs)
        print(f"{LABEL[mth]:9s} {path.sum():4d} ({100*path.mean():4.1f}%) {pas.sum():5d} ({100*pas.mean():4.1f}%) "
              f"{100*(path | pas).mean():8.1f}% {cmd.sum():9d} "
              f"{np.median(pos):9.3f} / {np.percentile(pos, 95):7.3f} "
              f"{np.median(vel):11.4f} / {np.percentile(vel, 95):8.4f} {np.median(fuel):9.2f} "
              f"{np.percentile(pas_m, 5):15.1f} {(np.median(depth) if len(depth) else 0.):19.1f} "
              f"{pas[ok_start].sum():5d} ({100*pas[ok_start].mean() if ok_start.any() else 0.:4.1f}%)")
    print('fuel saving vs FRG, flights where both are safe:')
    frg = np.array([f['FRG']['fuel_m_s'] for f in flights])
    for mth in METHODS[1:]:
        both = safe['FRG'] & safe[mth]
        s = frg[both]-np.array([f[mth]['fuel_m_s'] for f in flights])[both]
        if len(s):
            q1, med, q3 = np.percentile(s, [25, 50, 75])
            print(f"  {LABEL[mth]:9s} n={both.sum():4d}  median {med:6.2f}  IQR {q1:6.2f} to {q3:6.2f}  "
                  f"worse than FRG: {(s < -1e-6).sum()}")
    print()