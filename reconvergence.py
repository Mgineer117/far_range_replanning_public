"""Experiment 1: cost of reconverging to the nominal after a disturbance.

Compares FRG (saved alpha policy + QCQP toward the nominal) with an immediate
replan on 200 fresh disturbances. Each draw is shared across methods.
SCvx starts from a PSO plan generated for that disturbance. The lowest-fuel
feasible candidate is selected using the shared physical checks. Covariance is reported.

    python reconvergence.py                       # 200 random cases
    python reconvergence.py --cases 5             # quick check

Writes results/reconvergence_random.json.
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


def assess(start, t0, times, burns, limit):
    """Four-way checker, plus the list of checks that failed."""
    r = _assess(start, t0, times, burns, limit, c)
    r['failed_checks'] = [name for name, ok in (
        ('terminal_position', r['position_m'] < 1), ('terminal_velocity', r['velocity_m_s'] < .01),
        ('path_separation', r['pws_m'] >= m.KOZ), ('passive_separation', r['pas_m'] >= m.KOZ),
        ('burn_limit', r['max_burn_component_m_s'] <= m.BURN_LIMIT+1e-7)) if not ok]
    return r


def offset_info(disturbance, t0):
    d = disturbance['position_offset_rtn_m']
    return {'offset_m': d, 'offset_size_m': float(np.linalg.norm(d)),
            'dominant_axis': AXES[int(np.argmax(np.abs(d)))],
            'time_remaining_h': float((m.TOF-t0)/3600)}


def replan(start, t0, limit, iterations, seed):
    """Generate and compare fresh PSO and warm-started SCvx plans."""
    import minduli_scvx
    tic = time.perf_counter()
    times, burns, *_ = m.pso(start, t0, seed, particles=128, iterations=200)
    pso_elapsed = time.perf_counter()-tic
    pso = assess(start, t0, times, burns, limit)
    tic = time.perf_counter()
    s_times, s_burns, status = minduli_scvx.scvx(start, t0, warm=burns, iterations=iterations,
                                    objective='fuel', max_sigma=None)
    elapsed = time.perf_counter()-tic
    scv = assess(start, t0, s_times, s_burns, limit)
    need = m.KOZ + max(minduli_scvx.KOZ_BUFFER - .1, 0)   # same rule as minduli_scvx.assess
    feasible = [(r['fuel_m_s'], name, r) for name, r in (('scvx', scv), ('pso', pso))
                if r['feasible'] and min(r['pws_m'], r['pas_m']) >= need]
    best = min(feasible, key=lambda x: x[0]) if feasible else None
    return {'pso': pso, 'scvx': scv, 'scvx_status': status['status'],
            'pso_elapsed_s': pso_elapsed, 'scvx_elapsed_s': elapsed,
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
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--cases', type=int, default=200, help='number of fresh disturbances')
    p.add_argument('--evaluation-seed', type=int, default=m.EVALUATION_SEED)
    p.add_argument('--output', type=Path, default=m.HERE/'results/reconvergence_random.json')
    p.add_argument('--scvx-buffer', type=float, default=.1,
                   help='extra keep-out clearance (m) the replan must keep')
    a = p.parse_args()
    import minduli_scvx
    minduli_scvx.KOZ_BUFFER = a.scvx_buffer
    if min(a.cases, a.iterations) < 1 or a.evaluation_seed < 0:
        p.error('--cases and --iterations must be positive and --evaluation-seed nonnegative')
    c.NOM_TIMES, c.NOM_BURNS, _ = m.nominal()
    rng = np.random.default_rng(a.evaluation_seed)
    fixed = c.FixedPolicy()
    fixed.load_state_dict(torch.load(m.HERE/'results/fixed_ppo.pt', map_location='cpu', weights_only=True))
    fixed.eval()

    a.output.parent.mkdir(parents=True, exist_ok=True)
    setup = {'evaluation_seed': a.evaluation_seed, 'disturbance_time_fraction': m.EVALUATION_TIME_FRACTIONS,
             'eci_burn_component_m_s': m.BURN_LIMIT, 'pso_particles': 128, 'pso_iterations': 200,
             'scvx_iterations': a.iterations, 'scvx_iterations': a.iterations, 'scvx_koz_buffer_m': a.scvx_buffer}
    rows = []
    for i in range(a.cases):
        start, t0, disturbance = m.rollout_disturbance(c.NOM_TIMES, c.NOM_BURNS, rng)
        limit = c.covariance_sigma(c.nominal_trace_from(t0))
        frg = assess(start, t0, *fixed_plan(fixed, start, t0, c), limit)
        rp = replan(start, t0, limit, a.iterations, a.evaluation_seed+i)
        row = {'case': i, 'disturbance': disturbance, **offset_info(disturbance, t0),
               'frg_feasible': frg['feasible'], 'frg_fuel_m_s': frg['fuel_m_s'],
               'frg_failed_checks': frg['failed_checks'], 'frg': frg,
               'replan_feasible': rp['replan_feasible'], 'replan_fuel_m_s': rp['replan_fuel_m_s'],
               'replan': rp}
        if frg['feasible'] and rp['replan_feasible']:
            row['penalty_m_s'] = frg['fuel_m_s']-rp['replan_fuel_m_s']
            row['penalty_pct'] = 100*row['penalty_m_s']/frg['fuel_m_s']
        rows.append(row)
        a.output.write_text(json.dumps({'setup': setup, 'summary': summarize(rows), 'cases': rows},
                                       indent=2)+'\n')
        print(f"{i+1}/{a.cases} case {i}: FRG {'ok' if frg['feasible'] else 'X'}  "
              f"replan {rp['replan_source'] or 'X'}  SCvx {rp['scvx_elapsed_s']:.1f}s", flush=True)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == '__main__':
    main()
