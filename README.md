# Far-range rendezvous recovery

Code and saved inputs for comparing four recovery strategies in a far-range, angles-only rendezvous setting. FRG is an independent reconstruction from the equations of [Wijayatunga, Armellin, and Holt (2025)](https://doi.org/10.1016/j.ast.2025.109996), not their published implementation or trained policy.

| File | Purpose |
| --- | --- |
| `minduli_setting.py` | Mission dynamics, nominal path, PSO, and generation of 1,000 disturbed-state recovery cases. |
| `minduli_compare.py` | Main four-way experiment entry point; policy definitions, FRG, covariance evaluation, and optional training. |
| `minduli_fourway.py` | Common execution/validation, checked-learned selection, SCvx handoff, and matched-case summaries. |
| `minduli_interim.py` | PGDR: apply the learned first burn, then run PSO from the state reached after a modeled planning delay. |
| `minduli_scvx.py` | Standalone SCvx-style constrained recovery planner, with cold, stored-PSO, or learned initialization. |
| `reconvergence.py` | Compare nominal tracking with immediate PSO/SCvx replanning on matched disturbances. |
| `plot_reconvergence.py` | Plot reconvergence feasibility and the penalty against offset size, colored by time remaining. |
| `thrust_error.py` | Four-way comparison flown with thrust-execution errors; decisions from error-free predictions. |
| `review_fourway.py` | Feasibility, gate decisions, rescues, and metric tables for one four-way results file. |
| `review_buffers.py` | One summary row per keep-out buffer from `results/fourway/` and `results/reconvergence/`. |
| `review_thrust.py` | Violation rates, terminal error, and fuel by error level and method for thrust-error runs. |
| `plot_fourway.py`, `plot_outcomes.py` | Plots of four-way fuel savings, covariance, and outcomes versus FRG. |
| `data/minduli_setting_data.npz` | The 1,000 recovery cases. |
| `results/fixed_ppo.pt`, `results/latent_ppo.pt` | Saved weights for the two policies. |

The cases comprise ten perturbations at each of 100 nominal points. We assign every fifth point to validation and the other points to training, giving 800 training and 200 validation cases. The validation set is used for checkpoint selection. Rollout evaluation draws its own disturbances.

The replanner takes seven inputs: the disturbed chaser position and velocity in the target-relative frame, and the disturbance time. It normalizes these inputs internally using fixed scales. It predicts corrections for the first four burns. The replanner and PSO both use the target-aligned, zero-revolution Lambert transfer for burn five and match the arrival velocity with burn six. The bundled dataset and checkpoint were generated with the earlier shooting solver, a range-scaled position box, and zero velocity disturbance. The reported experiments use the bundled dataset; regenerating with the current defaults produces a different disturbance distribution. New dataset generation uses a fixed 30 km by 30 km by 1.5 km RTN position disturbance box at every disturbance time. Each RTN velocity component is sampled independently from a uniform distribution on `[-0.5, 0.5]` m/s by default. Set `--velocity-perturbation 0` to generate position-only disturbances. The bundled replanner checkpoint is from PPO update 35, which had the lowest validation cost.

## Run

Python 3.9 with the versions in `requirements.txt` was used for the saved runs.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python minduli_setting.py self-check
python minduli_setting.py audit
python minduli_compare.py --self-check
python minduli_interim.py --self-check
python minduli_compare.py
```

Replanner PPO receives one reward per plan, equal to the negative sum of the six
shared maneuver costs and a post-burn terminal penalty. The terminal penalty
adds the squared norm of the ECI position error in meters and 10,000 times
the squared norm of the ECI velocity error in meters per second. Each
nonterminal maneuver includes fuel and the following coast's line-of-sight
and safety terms. The LOS cost uses the same per-coast
sample mean as PSO and mission-mode SCvx. The final maneuver includes fuel and
the passive-safety check for a missed terminal burn. PSO uses its additional
feasibility penalties for search, and SCvx uses the mission objective when
configured with `--objective mission`. The bundled replanner checkpoint
predates the shared mission reward.

`minduli_compare.py` evaluates the saved weights on 200 fresh disturbances and writes `results/comparison_fourway_random.json`. The bundled replanner uses seven inputs and the 80/20 split. The bundled tracking policy was trained under the prior split. Use `python minduli_compare.py --train` to retrain both policies on the existing data. The old `comparison.json` is a historical experiment with a stored-PSO fallback. `minduli_interim.py` is a separate historical PSO-delay experiment.

## Four-way comparison setup

| Method | After the disturbance |
| --- | --- |
| FRG | Correct toward the original reference through arrival. |
| Learned only | Track one learned recovery reference through arrival with the same alpha/QCQP guidance, without screening. |
| Checked learned | Track a feasible learned reference only if it improves on feasible nominal guidance; otherwise track the original reference. A feasible recovery is allowed when nominal guidance is infeasible. |
| Checked learned during replanning | Follow the accepted learned plan, otherwise FRG, during the modeled planning delay. Switch to a feasible SCvx continuation only if it improves on both feasible nominal and incumbent continuations. Keep the same alpha/QCQP guidance; retain the bridge reference on rejection or a missed deadline. |

```bash
python minduli_compare.py --self-check
python minduli_compare.py --cases 5 --planning-delay-s 60 --replanner-iterations 30
python minduli_compare.py --planning-delay-s 60 --replanner-iterations 30
```

The default uses 200 independent disturbances, true-state inputs, ideal thrust,
and nonlinear two-body propagation with saved weights. For each case, the
disturbance time is uniform from 20% to 80% of the mission (1.2 to 4.8 h).
At that time, the simulator perturbs the propagated nominal state. It draws
the radial, along-track, and cross-track position offsets independently
from ±15 km, ±15 km, and ±0.75 km, scaled by the nominal range to the target
divided by the 100 km initial range (clipped to [0.1, 1]), matching the bundled
dataset. Velocity is not perturbed.
Fresh draws keep checkpoint selection separate from evaluation. All methods
share each draw, and failures count toward the total. Set `--evaluation-seed`
to reproduce or change the draws (default 2026).

Learned and SCvx recovery references each have six newly spaced maneuver nodes.
All methods use the same saved alpha-selection policy and QCQP correction law on the original
540 s guidance clock, augmented by reference burn nodes and handoff. Feedforward
commands come from the selected reference. Policy history resets at disturbance
and reference handoff; weights never change. The saved alpha policy was trained
on the original reference, so its transfer to replacement references is evaluated
without retraining. With ideal propagation and a replacement reference starting
at the exact disturbed state, tracking corrections can be nearly zero. This run
isolates reference selection; it does not establish robustness to later navigation
or thrust errors. The target is unchanged: a 1 km along-track relative state at
the original six-hour arrival. Every executed trajectory is assessed using the
same terminal tolerances (1 m / 0.01 m/s), 500 m point-wise and missed-burn
passive safety, and a 10 m/s bound on each component of the total ECI burn.
Applying the same bound gives nominal tracking and replanning the same thrust
authority. The QCQP bounds the sum of the reference burn and the feedback
correction in ECI coordinates. If the prescribed contraction is infeasible,
the guidance minimizes the tracking error within the same bound.

Final position sigma is reported alongside the nominal value for the same
disturbance time. Acceptance uses the terminal, safety, and burn limits.
The EKF propagates covariance with zero process noise and a common 10 s
measurement cadence. It carries covariance through maneuver nodes.

Reference acceptance prioritizes feasibility, then lower predicted fuel. At the
disturbance, the checked variants compare the guided learned-reference rollout
against original-reference guidance from the same state and time. When nominal
guidance is feasible, the candidate must save more than 1e-6 m/s. Ties and more
expensive feasible candidates are rejected. If nominal guidance is infeasible,
a feasible recovery may be accepted even when its fuel is higher; this is logged
as `feasible_recovery`, not a fuel improvement. Learned-only remains an unscreened
control baseline, with its comparison recorded but not enforced.

At handoff, SCvx explicitly minimizes fuel. Its guided candidate is compared with
both continuing the incumbent plan and returning to original-reference guidance
from the same predicted handoff state and time. All alternatives share the
executed prefix, its spent fuel, and its covariance history. A switch requires
the SCvx continuation to be feasible and to improve on each feasible baseline
over the remaining transfer. The executed prefix is common to all alternatives
and is not part of the comparison, so a violation already incurred during the
bridge does not block an otherwise better switch. Total fuel
in the results includes the bridge; recorded remaining-fuel comparisons exclude
that common prefix. Per-case records include comparison costs, feasibility,
savings, acceptance/rejection reasons, and deadline checks. This selection rule
prevents a predicted fuel increase over a feasible incumbent; it does not certify
a global optimum or improvement under unmodeled execution errors.

The **60 s delay is an assumed simulation budget**, not a measured PSO or
flight-processor runtime. It is configurable with `--planning-delay-s`. SCvx
plans from the predicted state at handoff while the bridge executes in the
simulation. Ideal dynamics make that prediction exact. Measured desktop SCvx
wall time is recorded separately, and a plan that takes longer than the modeled
budget is not used. Candidate-generation/checking times are measured but are
not inserted into the simulated burn schedule.

Each JSON case records all four executed outcomes, candidate acceptance,
SCvx termination/convergence, switch decisions, and solver timing. Aggregates
report physical feasibility and covariance metrics. Fuel is
reported both over all cases (including failures) and on jointly feasible
cases; only the latter supports a matched efficiency comparison. Partial
results are saved after every case. `--cases` sets the number of random disturbances.

`python reconvergence.py` compares FRG with an immediate PSO/SCvx replan on
the same random draws when the evaluation seed matches. It uses 128 PSO
particles and 200 iterations to generate each fresh warm start. Results are
written to `results/reconvergence_random.json`; `--scvx-buffer` applies the
same keep-out buffer to the replan.

To run a small comparison and plot it (requires Matplotlib):

```bash
python reconvergence.py --cases 5 --output /tmp/reconvergence_smoke.json
python plot_reconvergence.py /tmp/reconvergence_smoke.json
```

## Keep-out-zone buffer

`minduli_compare.py` and `reconvergence.py` accept `--scvx-buffer METRES`
(default 0.1): extra clearance beyond the 500 m keep-out zone that SCvx plans
must keep, along the path and for missed burns. The default 0.1 m is only a
numerical margin. Plans with a larger buffer are accepted only if they meet the
buffered clearance. Each results file records the value as `scvx_koz_buffer_m`.

```bash
python minduli_compare.py --scvx-buffer 100 --output results/run_b100
```

`--output` must contain `fixed_ppo.pt` and `latent_ppo.pt`; the run writes
`comparison_fourway_random.json` there. `python review_buffers.py` summarizes
every `results/fourway/buffer*.json` and `results/reconvergence/buffer*.json`.

## Thrust-execution errors

`thrust_error.py` repeats the four-way comparison with thrust-execution errors
(low: 2% magnitude, 1 deg pointing; high: 5%, 2 deg; 1 sigma). Decisions use
error-free predictions: the learned-plan check at the disturbance, SCvx planning
from the predicted handoff state, and the switch at handoff, judged on the
remaining transfer from the state actually reached. The chosen plans are then
flown with errors, several draws per case and error level. Path and passive
safety and the command limit are pass/fail; terminal error and executed fuel
are reported.

```bash
python thrust_error.py --cases 3 --draws 2 --output results/thrust/test.json
python thrust_error.py --first 0 --cases 50 --scvx-buffer 100 --output results/thrust/b100_part0.json
python review_thrust.py results/thrust/b100_part*.json
```

Run chunks in parallel with `--first`/`--cases`; `review_thrust.py` merges them.
Cases whose disturbed state is already passively unsafe (a missed first burn
enters the keep-out zone) are reported separately, since no method can change
them.

## Four-way results

The earlier direct-execution comparison is archived in
`results/comparison_fourway_direct_execution_v1.json`. It used different
execution mechanisms for FRG and replacement plans, so it does not isolate
reference selection. Its table and illustration must not be used for the
corrected shared-guidance comparison.

The shared-guidance, feasibility-only experiment is archived in
`results/comparison_fourway_shared_guidance_v2.json`. Its results predate the
fuel-improvement acceptance rule.

The random-disturbance protocol is `shared-guidance-random-disturbances-v4`.
Its `completed_cases` field tracks completed rollouts.

Results on 200 fresh disturbances (seed 2026), 60 s handoff budget, 30 SCvx
iterations, 0.1 m keep-out buffer, true state, and ideal thrust:

| Method | Feasible | Median fuel on the 126 cases feasible for all (m/s) | Better / worse than FRG |
| --- | ---: | ---: | ---: |
| FRG | 149/200 | 19.87 | — |
| Learned only | 170/200 | 19.23 | 58 / 68 |
| Checked learned | 193/200 | 14.99 | 58 / 0 |
| Checked learned during replanning | 197/200 | 8.58 | 148 / 0 |

Better/worse counts are over cases where both the method and FRG are feasible
(126 for learned only, 149 otherwise). The checker accepted 102 learned
references (58 fuel improvements, 44 feasible recoveries). SCvx was adopted in
199 cases. With a 100 m buffer, feasibility and switches are unchanged (197/200,
199) and the median saving versus FRG is 6.88 m/s instead of 6.91 m/s. These are
predicted ideal-model results, not a global-optimality guarantee; see
`thrust_error.py` for execution errors.

## SCvx recovery

Install the updated requirements, then run:

```bash
python minduli_scvx.py --self-check
python minduli_scvx.py --case 0 --initialization cold
python minduli_scvx.py --case 0 --initialization learned
python minduli_scvx.py --case 0 --initialization pso
```

`--case` selects any index in the saved dataset.
Each run writes `results/scvx_<case>_<initialization>_<objective>.json`, including
the plan, constraint checks, trust-region history, termination status, and timing.
Cold initialization starts the first four burns at zero. The CLI exits with code
2 after saving diagnostics if the returned plan fails validation.
The stored-PSO initialization reads an already generated plan; its timing excludes
the offline PSO solve. Learned initialization timing includes checkpoint loading.
These single-case runs are diagnostics, not a matched runtime benchmark.

The default `--objective mission` retains `score()`'s normalized fuel,
line-of-sight geometry, and Gaussian safety costs, while handling clearance and
burn limits with explicit linearized constraints. `--objective fuel` instead
minimizes total impulse magnitude and is a different optimization problem.
Both use fixed six-burn times, nonlinear two-body propagation, and Lambert
targeting for the final two burns. `warm` in the callable `scvx()` accepts either
a `(4, 3)` or `(6, 3)` array of ECI burns.

This is a reduced-space SCvx-style implementation: central finite differences,
elastic constraint slacks, and a merit-ratio trust region solved with CVXPY and
Clarabel. It does not inherit a published SCvx convergence or feasibility theorem.
The returned `feasible` flag requires independent nonlinear validation of terminal
errors, every ECI burn component, and refined point-wise/passive closest approaches.
The validator brackets minima on a 10 s grid and refines negative-to-positive
range-rate crossings on each unforced coast. This catches violations missed by
fixed-grid checks, but is still numerical validation, not a formal certificate.
Slacks alone never authorize a plan. An iteration limit can still
return the best validated feasible iterate; `converged` is reported separately.
Always check `feasible` before using a returned plan, and handle failure explicitly.

`--max-sigma METRES` adds the existing angles-only covariance calculation as a
final screen. Without it, covariance is not checked; the geometry cost is not a
covariance guarantee. Even with it, covariance is screened rather than constrained
inside the convex subproblems. Numerical safety checks do not certify continuous-time
safety or closed-loop robustness. The main four-way experiment uses this solver
for the provisional-guidance handoff with `objective="fuel"`. The separate historical interim script
still uses PSO, and PSO data generation and policy training are unchanged.

Previously saved safety metrics have not been regenerated after the validator
change. In particular, saved PSO case 153 actually enters the 500 m KOZ; do not
use its stored feasibility label as a validated fallback certificate.

## Scope

The tests supply the true disturbed state. The main comparison assumes ideal thrust; `thrust_error.py` evaluates execution errors. Angles-only navigation is assessed by filter covariance rather than a closed-loop estimator. The main four-way comparison uses FRG fallback and an assumed SCvx arrival budget. The historical interim script still models a 108 ms PSO delay and solves PSO after the provisional burn. Neither finite-budget PSO nor the SCvx-style implementation certifies a global optimum. Report fuel together with terminal error, point-wise and passive safety, burn limits, and navigation uncertainty.