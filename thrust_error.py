"""Four-way methods flown with thruster-execution error.

Timeline of the handoff method in each flight:
  t0        gate picks learned or FRG (error-free predictions from the disturbed
            state); SCvx starts solving from the error-free prediction of the
            state at t0+delay.
  t0..t0+d  the gate's plan is flown, with execution errors.
  t0+delay  SCvx's plan arrives. The switch rule (same as handoff_plan) is applied
            from the state actually reached: SCvx's plan, the nominal, and the
            incumbent are each predicted error-free from there. The chosen plan is
            then flown to the end, with execution errors.
All plans are flown by the same alpha/QCQP controller with the base paper's
execution errors (low: 2 %, 1 deg; high: 5 %, 2 deg) and scored on what was
actually flown.

Level 'none' flies everything once without errors, as a consistency check
against the ideal four-way results.

    python thrust_error.py --cases 3 --draws 2 --output results/thrust/test.json
    python thrust_error.py --first 0 --cases 50 --output results/thrust/b000_part0.json

Run several --first/--cases chunks in parallel, then summarize with
review_thrust.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import minduli_compare as c
import minduli_scvx
import minduli_setting as m
from minduli_fourway import (assess, execute, fixed_plan, handoff_plan,
                             improvement_check, learned_plan)


def score(start, t0, times, burns, max_command):
    """Score an executed trajectory. Safety is pass/fail; terminal error is reported."""
    final, trace, passive = execute(start, t0, times, burns)
    pws = min(m.minimum_separation(x, t, nxt-t) for t, nxt, x in trace)
    pas_all = [m.minimum_separation(x, t, 5400.) for t, x in passive]
    worst = int(np.argmin(pas_all))
    pas = pas_all[worst]
    final = m.to_rel(final, m.TOF)
    return {'fuel_m_s': float(np.linalg.norm(burns, axis=1).sum()),   # executed delta-v
            'position_m': float(np.linalg.norm(final[:3]-m.GOAL[:3])),
            'velocity_m_s': float(np.linalg.norm(final[3:]-m.GOAL[3:])),
            'pws_m': float(pws), 'pas_m': float(pas),
            'path_ok': bool(pws >= m.KOZ), 'passive_ok': bool(pas >= m.KOZ),
            # worst missed-burn case: when it is, and the burns around it
            'pas_worst_time_s': float(passive[worst][0]),
            'pas_worst_time_to_go_s': float(m.TOF-passive[worst][0]),
            'pas_worst_missed_burn_m_s': float(np.linalg.norm(burns[worst])),
            'pas_worst_previous_burn_m_s': float(np.linalg.norm(burns[worst-1])) if worst else 0.,
            'max_command_component_m_s': float(max_command),
            'command_ok': bool(max_command <= m.BURN_LIMIT+1e-7)}


def switch_at_handoff(fixed, start, t0, actual, stop, scvx_ref, incumbent_ref, info,
                      limit, error, seed):
    """handoff_plan's switch rule, applied from the state actually reached at stop.

    Only the remaining flight is compared (the bridge is already flown). Every
    option is predicted error-free from `actual`. The incumbent is the same guidance
    run as the flight itself, with this flight's errors up to the handoff and none
    after, so its prediction keeps the guidance node grid and alpha history.
    """
    if not (info['replanner_continuation_feasible'] and info['deadline_met_on_test_machine']):
        return False
    candidate = assess(actual, stop, *fixed_plan(fixed, actual, stop, c, reference=scvx_ref), limit, c)
    nominal = assess(actual, stop, *fixed_plan(fixed, actual, stop, c, start_after_burn=False), limit, c)
    it, ib = fixed_plan(fixed, start, t0, c, reference=incumbent_ref, error=error, seed=seed,
                        error_until=stop)
    post = it >= stop-1e-8
    incumbent = assess(actual, stop, it[post], ib[post], limit, c)
    return bool(candidate['physical_feasible'] and
                improvement_check(candidate, nominal)['accepted'] and
                improvement_check(candidate, incumbent)['accepted'])


def fly_case(fixed, planner, start, t0, case, levels, draws, delay, iterations):
    # ---- decisions at t0, identical to the ideal four-way run ----
    limit = c.covariance_sigma(c.nominal_trace_from(t0))   # only reported inside assess
    frg = fixed_plan(fixed, start, t0, c)
    frg_m = assess(start, t0, *frg, limit, c)
    learned_ref = learned_plan(planner, start, t0, c)
    learned = fixed_plan(fixed, start, t0, c, reference=(start, *learned_ref))
    learned_m = assess(start, t0, *learned, limit, c)
    accepted = improvement_check(learned_m, frg_m)['accepted']
    base = learned if accepted else frg
    # Used for SCvx's plan (from the predicted state) and its solve status only;
    # the switch itself is decided at the handoff, per flight, below.
    _, info = handoff_plan(start, t0, base, delay, iterations, limit, c, fixed)
    incumbent_ref = (start, *learned_ref) if accepted else None
    stop = t0+delay
    scvx_ref = (np.array(info['reference_state']), np.array(info['reference_times']),
                np.array(info['reference_burns']))
    out = {'learned_accepted': bool(accepted),
           'switched_ideal': bool(info['switched_to_replanner']),
           'ideal_feasible': {'FRG': frg_m['feasible'], 'learned_only': learned_m['feasible']},
           # Missed first burn: a coast from the disturbed state itself. Shared by
           # every method, so no guidance choice can change it.
           'start_passive_m': float(m.minimum_separation(m.to_eci(start, t0), t0, 5400.)),
           'levels': {}}

    # ---- flights, with execution error ----
    for level in levels:
        error = None if level == 'none' else level
        rows = []
        for d in range(1 if level == 'none' else draws):
            seed = 1000*case+d   # same draw seed for every method in this flight
            ft, fb, fi = fixed_plan(fixed, start, t0, c, error=error, seed=seed, return_info=True)
            lt, lb, li = fixed_plan(fixed, start, t0, c, reference=(start, *learned_ref),
                                    error=error, seed=seed, return_info=True)
            r = {'FRG': score(start, t0, ft, fb, fi['max_command_component_m_s']),
                 'learned_only': score(start, t0, lt, lb, li['max_command_component_m_s'])}
            r['checked_learned'] = r['learned_only'] if accepted else r['FRG']
            # Bridge: the checked plan as actually flown, up to the handoff.
            bt, bb, bi = (lt, lb, li) if accepted else (ft, fb, fi)
            x, _, _ = execute(start, t0, bt, bb, stop=stop)
            actual = m.to_rel(x, stop)   # differs from SCvx's predicted state under error
            switch = switch_at_handoff(fixed, start, t0, actual, stop, scvx_ref, incumbent_ref,
                                       info, limit, error, seed)
            r['switched'] = switch
            if switch:
                ct, cb, ci = fixed_plan(fixed, actual, stop, c, reference=scvx_ref,
                                        error=error, seed=seed+500, return_info=True)
                prefix = bt < stop-1e-8
                times, burns = np.r_[bt[prefix], ct], np.vstack((bb[prefix], cb))
                # Bridge command max covers its whole flight: conservative.
                cmd = max(bi['max_command_component_m_s'], ci['max_command_component_m_s'])
                r['checked_during_replanning'] = score(start, t0, times, burns, cmd)
            else:
                # No switch: keep flying the incumbent (same draws, so same flight).
                r['checked_during_replanning'] = r['checked_learned']
            rows.append(r)
        out['levels'][level] = rows
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--first', type=int, default=0, help='first case index of this chunk')
    p.add_argument('--cases', type=int, default=200, help='number of cases in this chunk')
    p.add_argument('--draws', type=int, default=5, help='error draws per case and level')
    p.add_argument('--levels', nargs='+', default=['none', 'low', 'high'], choices=['none', 'low', 'high'])
    p.add_argument('--scvx-buffer', type=float, default=.1)
    p.add_argument('--planning-delay-s', type=float, default=60.)
    p.add_argument('--replanner-iterations', type=int, default=30)
    p.add_argument('--evaluation-seed', type=int, default=m.EVALUATION_SEED)
    p.add_argument('--output', type=Path, default=m.HERE/'results/thrust/thrust_error.json')
    a = p.parse_args()

    minduli_scvx.KOZ_BUFFER = a.scvx_buffer
    c.NOM_TIMES, c.NOM_BURNS, _ = m.nominal()
    fixed, planner = c.FixedPolicy(), c.ReplanPolicy()
    fixed.load_state_dict(torch.load(m.HERE/'results/fixed_ppo.pt', map_location='cpu', weights_only=True))
    planner.load_state_dict(torch.load(m.HERE/'results/latent_ppo.pt', map_location='cpu', weights_only=True))
    fixed.eval(); planner.eval()

    setup = {'evaluation_seed': a.evaluation_seed, 'first_case': a.first, 'cases': a.cases,
             'draws': a.draws, 'levels': a.levels, 'scvx_koz_buffer_m': a.scvx_buffer,
             'planning_delay_s': a.planning_delay_s, 'replanner_iterations': a.replanner_iterations,
             'error_model': {'low': '2% magnitude, 1 deg pointing (1 sigma)',
                             'high': '5% magnitude, 2 deg pointing (1 sigma)'},
             'decisions': 'gate at t0 and SCvx plan from the error-free predicted handoff '
                          'state; switch rule at the handoff from the state actually reached, '
                          'options predicted error-free',
             'scoring': 'safety (path, passive) and command limit pass/fail; '
                        'terminal error and executed fuel reported'}
    output = {'setup': setup, 'cases': {}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.evaluation_seed)
    started = time.perf_counter()
    for i in range(a.first+a.cases):
        start, t0, disturbance = m.rollout_disturbance(c.NOM_TIMES, c.NOM_BURNS, rng)
        if i < a.first:
            continue   # advance the shared random stream so case i matches the four-way run
        row = fly_case(fixed, planner, start, t0, i, a.levels, a.draws,
                       a.planning_delay_s, a.replanner_iterations)
        row.update(disturbance=disturbance, time_remaining_h=float((m.TOF-t0)/3600))
        output['cases'][str(i)] = row
        a.output.write_text(json.dumps(output, indent=1, default=float)+'\n')
        print(f'case {i} ({i-a.first+1}/{a.cases}): accepted={row["learned_accepted"]} '
              f'switched_ideal={row["switched_ideal"]}  {time.perf_counter()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()