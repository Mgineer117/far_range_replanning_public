"""Experiment 1: cost of reconverging to the nominal after a disturbance.

For each of the 200 evaluation cases, compares FRG (saved alpha policy +
QCQP toward the nominal) with a replan from the same disturbed state and time, with no planning delay.
Loads alpha policy from results/fixed_ppo.pt and flies FRG and scores with assess().
SCvx warm-started from the stored PSO plan, falling back to the PSO plan if
SCvx fails verification. Both replan candidates are re-validated with the
four-way checker (terminal, separation, burn limit, covariance).

    python reconvergence.py                       # 200 test cases
    python reconvergence.py --cases 5             # quick check

Writes results/reconvergence_test.json.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import minduli_compare as c
import minduli_setting as m
from minduli_fourway import assess as _assess, fixed_plan

AXES = ('radial', 'along-track', 'cross-track')


def assess(start, t0, times, burns, limit, c_, burn_limit=10.0):
    """Four-way checker, plus the list of checks that failed."""
    r = _assess(start, t0, times, burns, limit, c_, burn_limit=burn_limit)
    r['failed_checks'] = [name for name, ok in (
        ('terminal_position', r['position_m'] < 1), ('terminal_velocity', r['velocity_m_s'] < .01),
        ('path_separation', r['pws_m'] >= m.KOZ), ('passive_separation', r['pas_m'] >= m.KOZ),
        ('burn_limit', r['max_burn_component_m_s'] <= burn_limit+1e-7)) if not ok]
        # ('covariance', r['position_sigma_m'] <= limit+1e-6)) if not ok]
    return r


def offset_info(start, t0):
    """Disturbance offset relative to the nominal at the same time."""
    nominal = m.trajectory(m.START, c.NOM_TIMES, c.NOM_BURNS, np.array([t0]))[0]
    d = start[:3]-nominal[:3]
    return {'offset_m': d.tolist(), 'offset_size_m': float(np.linalg.norm(d)),
            'dominant_axis': AXES[int(np.argmax(np.abs(d)))],
            'time_remaining_h': float((m.TOF-t0)/3600)}


def replan(start, times, burns, limit, iterations):
    """SCvx warm-started from the stored PSO plan; PSO plan as fallback."""
    from minduli_scvx import scvx
    t0 = float(times[0])
    pso = assess(start, t0, times, burns, limit, c)
    tic = time.perf_counter()
    s_times, s_burns, status = scvx(start, t0, warm=burns, iterations=iterations,
                                    objective='fuel', max_sigma=None)
    elapsed = time.perf_counter()-tic
    scv = assess(start, t0, s_times, s_burns, limit, c)
    feasible = [(r['fuel_m_s'], name, r) for name, r in (('scvx', scv), ('pso', pso)) if r['feasible']]
    best = min(feasible, key=lambda x: x[0]) if feasible else None
    return {'pso': pso, 'scvx': scv, 'scvx_status': status['status'],
            'scvx_elapsed_s': elapsed,
            'replan_source': best[1] if best else None,
            'replan_feasible': best is not None,
            'replan_fuel_m_s': best[0] if best else None}


def summarize(rows):
    both = [r for r in rows if r['frg_feasible'] and r['replan_feasible']]
    pen = np.array([r['penalty_m_s'] for r in both])
    pct = np.array([r['penalty_pct'] for r in both])
    out = {'cases': len(rows),
           'table': {'frg_feasible__replan_feasible': len(both),
                     'frg_feasible__replan_infeasible': sum(r['frg_feasible'] and not r['replan_feasible'] for r in rows),
                     'frg_infeasible__replan_feasible': sum(not r['frg_feasible'] and r['replan_feasible'] for r in rows),
                     'frg_infeasible__replan_infeasible': sum(not r['frg_feasible'] and not r['replan_feasible'] for r in rows)},
           'replan_source': dict(Counter(str(r['replan']['replan_source']) for r in rows)),
           'pso_feasible': sum(r['replan']['pso']['feasible'] for r in rows),
           'pso_physical_feasible': sum(r['replan']['pso']['physical_feasible'] for r in rows),
           'pso_failed_checks': dict(Counter(ch for r in rows for ch in r['replan']['pso']['failed_checks'])),
           'frg_failed_checks': dict(Counter(ch for r in rows for ch in r['frg_failed_checks']))}
    if len(pen):
        out['penalty_m_s'] = {'median': float(np.median(pen)), 'mean': float(pen.mean()),
                              'q25': float(np.percentile(pen, 25)), 'q75': float(np.percentile(pen, 75)),
                              'max': float(pen.max()), 'negative_cases': int((pen < 0).sum())}
        out['penalty_pct'] = {'median': float(np.median(pct)), 'mean': float(pct.mean())}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=m.HERE/'data/minduli_setting_data.npz')
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--cases', type=int, help='evenly sample this many test cases')
    a = p.parse_args()

    with np.load(a.data) as f:
        d = {k: f[k] for k in f.files}
    c.NOM_TIMES, c.NOM_BURNS = d['nominal_times'], d['nominal_burns']
    _, test = c.split_cases(d)
    if a.cases:
        test = test[np.linspace(0, len(test)-1, a.cases, dtype=int)]
    fixed = c.FixedPolicy()
    fixed.load_state_dict(torch.load(m.HERE/'results/fixed_ppo.pt', map_location='cpu', weights_only=True))
    fixed.eval()

    out_path = m.HERE/'results/reconvergence_test.json'
    limits, rows = {}, []
    for n, i in enumerate(test, 1):
        i = int(i)
        start, times, burns = d['starts'][i], d['replan_times'][i], d['replan_burns'][i]
        t0 = float(times[0])
        if t0 not in limits:
            limits[t0] = c.covariance_sigma(c.nominal_trace_from(t0))
        frg = assess(start, t0, *fixed_plan(fixed, start, t0, c), limits[t0], c, burn_limit=100.0)
        rp = replan(start, times, burns, limits[t0], a.iterations)
        row = {'case': i, 'nominal_point': i//int(d['per_point']), **offset_info(start, t0),
               'frg_feasible': frg['feasible'], 'frg_fuel_m_s': frg['fuel_m_s'],
               'frg_failed_checks': frg['failed_checks'], 'frg': frg,
               'replan_feasible': rp['replan_feasible'], 'replan_fuel_m_s': rp['replan_fuel_m_s'],
               'replan': rp}
        if frg['feasible'] and rp['replan_feasible']:
            row['penalty_m_s'] = frg['fuel_m_s']-rp['replan_fuel_m_s']
            row['penalty_pct'] = 100*row['penalty_m_s']/frg['fuel_m_s']
        rows.append(row)
        out_path.write_text(json.dumps({'summary': summarize(rows), 'cases': rows}, indent=2)+'\n')
        print(f"{n}/{len(test)} case {i}: FRG {'ok' if frg['feasible'] else 'X'}  "
              f"replan {rp['replan_source'] or 'X'}  SCvx {rp['scvx_elapsed_s']:.1f}s", flush=True)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == '__main__':
    main()
