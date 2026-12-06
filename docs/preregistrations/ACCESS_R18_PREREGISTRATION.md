# R18 and the R11/R13 re-analysis: criteria fixed before running (2026-11-30, Access-2026-50972 resubmission)

Written and committed before any R18 task runs and before `analyze.py` is extended to the R11/R13 replanning rows.
The analysis reports exactly these quantities, whatever their direction; a result against warm-start replanning
(WS-R) is reported as such. Code: `experiments/ras/r18_access_rev.py` at the commit that adds this file.

**Why.** The reviewers (R1-M1..M3, R3-M2/M3/M5/M6/M8) asked for full-budget restarts, movement-aware baselines,
an objective that includes movement, the exact optimum for small teams, better-tuned evolutionary baselines and a
sensitivity analysis. The author chose (30 Nov 2026) to restate the paper as a study of the coverage–movement
trade-off in multi-UAV replanning. R11 (2026-09-29) and R13 (2026-09-29) already hold restarts at 4000
evaluations, greedy re-placement with and without local search, Hungarian assignment, reach-constrained greedy
(RCG) with a reach sweep, belief-update missions and a lattice MILP; they were not used in the submitted paper and
are now reported in full. R18 adds what is still missing.

## Units, metrics, statistics (all blocks)

- **Unit of analysis:** the scenario. Per scenario × incumbent × N, values are averaged over the 7 change types
  and over seeds before testing (n = 30 test scenarios, TEST_SEED = 1000).
- **Coverage:** executed effective coverage `eff` as % of the per-change upper bound (bound at the greedy
  deployment, Nemhauser et al.), exactly as R13. **Movement:** team transit distance `dist_sum_m` (km).
  **Value of a replan:** `int_eff_300s` (% of bound), coverage integrated over 300 s including transits, solve
  latency and scheduled departure delays.
- **Tests:** two-sided paired Wilcoxon signed-rank, Holm correction within each table; median paired difference
  with a bootstrap 95 % CI (10 000 resamples). Equivalence only through TOST with the ±1 pp margin of the
  submitted paper (justification to be stated in the text: below the seed-to-seed spread of the evolutionary
  methods and below the smallest difference an operator could act on in the uncalibrated sensing model).
- **Feasibility:** fraction of executed plans satisfying every constraint, with Clopper–Pearson 95 % bounds.

## Block A: the coverage–movement front (R11 + R13 + R18 replan; no new criterion can rescue WS-R)

Methods on one front per N ∈ {5, 20, 100} and incumbent ∈ {greedy, greedy+LS, DE}: do nothing, repair only,
DE/CMA-ES WS-R 500, DE WS-R 4000, DE restart 4000, greedy re-placement (±LS), RCG 60–720 m and ∞ (±LS),
RCG + Hungarian, RCG-A, Lloyd 1/5/converged (R18), DE WS-R 4000 with movement cost λ ∈ {1, 3, 10, 30} % per
team-km (R18), DE WS-R 4000 maximising the 300 s integral (R18).

1. **A1 (restart).** DE WS-R 4000 vs DE restart 4000 at the same budget: coverage, distance and `int_eff_300s`.
2. **A2 (dominance).** Method X dominates Y in a cell if X has higher-or-equal mean coverage and lower-or-equal
   mean distance, with at least one of the two differences significant after Holm. The non-dominated set per cell
   is reported. WS-R is "on the front" in a cell only if no method dominates it.
3. **A3 (search vs repair).** DE WS-R 4000 vs repair only (coverage; R1-M4).
4. **A4 (movement-aware baselines).** DE WS-R 4000 vs RCG 120 and vs Lloyd converged: coverage and distance
   separately.
5. **A5 (movement in the objective).** For λ > 0: does mean distance fall monotonically with λ, and what coverage
   is given up per km saved (slope against λ = 0)? DE WS-R 4000 int vs DE WS-R 4000 (λ = 0) on `int_eff_300s`.
6. **Reproduction check.** R18 do nothing / repair only / greedy re-placement + LS / RCG 120 / RCG 360 / DE WS-R
   4000 λ = 0 use the R13 scenario, change and seed streams; their means must match R13 within 0.1 pp. If not,
   the discrepancy is reported and R18 rows are not pooled with R13.

## Block B: exact optimum (R13 MILP, re-analysis only)

The lattice MILP (HiGHS, reduced lattice: every 4th cell × 8 altitudes, no pairwise constraints, N ∈ {3, 5, 10},
30 scenarios) is a relaxation of the constrained lattice problem. Reported: greedy, greedy+LS and the best
evolutionary deployment as % of the MILP optimum on the same reduced lattice, and the MILP optimum as % of the
loose Nemhauser bound used elsewhere. Stated in the paper as an optimum of the relaxed lattice problem, not of
the continuous problem.

## Block C: sensitivity and binding constraints (R18 sens)

N = 20, greedy+LS incumbent, 30 scenarios × 7 changes, 3 seeds, variants: base; P_base 0.6; attenuation ×0.5,
×2; half-angle 20°, 40°; prior flattened 50 % towards uniform; energy reach 0.6 × side; relay range 0.4 × side
with connectivity required. For each variant: the admissible fraction of lattice points and whether the
unconstrained greedy deployment violates the constraints (does the constraint bind?). Conclusions checked per
variant:
- **C1:** DE restart 4000 is dominated (A2 rule);
- **C2:** DE WS-R 4000 flies less than RCG 120, greedy re-placement + LS and Lloyd converged;
- **C3:** RCG 120 coverage ≥ DE WS-R 4000 coverage.
Reported as a table of which conclusions hold in which variants, plus Kendall τ of the method ranking by
coverage against the base variant.

## Block D: tuning for large teams (R18 tune + test)

Tuning scenarios (TUNE_SEED = 3000, 10 scenarios × 2 seeds), N ∈ {20, 50, 100}, budgets 4000 and 20 000:
DE pop ∈ {20, 50, 100} × F ∈ {U(0.5, 1), 0.5, 0.8} × CR ∈ {0.3, 0.7, 0.9}; L-SHADE initial population
{5, 10, 18} × dim × memory {6, 20}. Selection: highest mean score as % of the per-scenario best feasible
score. Test: the selected configuration per (algorithm, N, budget) on the 30 test scenarios × 5 seeds against
greedy and greedy+LS. Primary: tuned DE and L-SHADE at 20 000 evaluations vs greedy+LS (paired Wilcoxon,
Holm). The submitted claim "greedy leads from 20 UAVs" is withdrawn if either tuned method is not
significantly worse than greedy+LS at N = 20.

## Not run (author's decisions, 30 Nov 2026)

PPO retraining with an admissibility mask (PPO moves to the supplement with its limitation stated); new SITL or
HIL flights. The belief-update question (R1-M8) is answered with the existing R13 missions.

## Failure rule

A Vast instance or task that fails for an infrastructure reason is re-run once with the same seeds. Every
failure and re-run is listed in the results README. Budget cap for all R18 blocks: US $60 (author, 30 Nov 2026).
