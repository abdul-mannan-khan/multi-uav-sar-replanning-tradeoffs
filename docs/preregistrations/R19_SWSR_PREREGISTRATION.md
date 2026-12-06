# R19: sparse warm-start replanning (SWS-R), criteria fixed before running (2026-12-01)

> Public copy. The name of a separate, unpublished manuscript by the first author, of its method and of its
> repository were replaced by neutral wording. Nothing else was changed. On 2 Dec 2026 the authors decided to report
> R19 in the IEEE Access article (Access-2026-50972) instead of a separate article.

**Separate study (author's decision, 1 Dec 2026).** R19 is not part of the Access-2026-50972 resubmission and no R19
number enters that paper. Target: a separate article (Elsevier journal, to be chosen). Written and committed before
any R19 `replan` or `mission` task runs. Development used only the tuning scenarios (TUNE_SEED = 3000,
`r19_sws.py dev`, four runs in `results/ras/r19_dev/`); the test scenarios were not touched. Code:
`sar_coverage_planner/sparse_ws.py`, `experiments/ras/r19_sws.py` at the commit that adds this file. Every result is
reported whatever its direction.

## Relation to a separate manuscript (must be stated in any paper)

SWS-R is close to the method of a separate, unpublished manuscript by the first author (submitted 17 Oct 2026): both start from the repaired incumbent and relocate one UAV at a time to its best lattice point, with the
same 1/2 guarantee and an optional movement price. SWS-R has no per-UAV reach cap, no certificate and no greedy
backstop; it adds the transit-clearance rule below. A paper on R19 must cite that manuscript, say exactly what differs, and
should include its method as a baseline before submission (not in this run). The novelty left for R19 is therefore the
diagnosis of population-based warm starts and transit-aware move acceptance, not single-UAV relocation itself.

## Why (diagnosis from existing data, 30 Nov - 1 Dec 2026)

- R13: DE WS-R 4000 returns the repaired incumbent unchanged in 0 % (N = 5), 56 % (N = 20) and 60 % (N = 100) of
  replans. Mechanism: the whole population is seeded within sigma = 0.01 of the anchor, so DE's difference vectors are
  ~1 % of the box and each trial nudges ~70 % of the 3N coordinates by 10-20 m, while a good response is sparse and
  large (one to three UAVs move a few hundred metres).
- R13/R18: at N = 100 the transit scheduler rejects 3-9 % of the plans of every method (a track passes within 10 m of
  a UAV that stays put; delays cannot fix that), and the team then keeps the incumbent.

## Method under test

SWS-R (`sparse_warm_start`): from repair(prev), best-improvement relocation of one UAV at a time to a lattice point
(or back to its pre-change position), maximising J = F - mu * sum ||s_i - prev_i|| with mu = lambda % of the coverage
at the change per team-km; exact full-grid gains with lazy bounds; forced moves first while the team is infeasible
(a move must strictly lower the constraint penalty); every later move keeps all constraints; **transit rule:** a move
is accepted only if its straight track keeps 12 m from every other UAV's start and goal and its goal keeps 12 m from
the other tracks; stops when no move improves J by more than 1e-4 F0 or after 3N moves; Hungarian re-assignment kept
only if the tracks stay clear. Optional polish: CMA-ES (500 evaluations, sigma0 = 0.02) on the moved UAVs only.

**Primary configuration: SWS-R lambda = 1, transit rule on, no polish.** Chosen on the tuning scenarios (last dev
run, 1a4334c: lambda = 1 gave 59.6 / 59.7 / 70.0 % of bound at 0.12 / 0.38 / 0.50 km for N = 5 / 20 / 100, against
greedy re-placement + LS 58.9 / 59.6 / 69.9 % at 0.18 / 0.71 / 2.49 km; N = 100 on 9 of 10 scenarios). Lambda in
{0, 1, 3, 10, 30} is reported as a sweep; lambda = 0, the polish and the transit rule off are secondary.

## Data

- **Primary:** fresh scenarios, base seed 5000 (30 scenarios, the 7 change types, change streams independent of
  R13), N in {5, 20, 100}, incumbents greedy, greedy + LS, DE; DE WS-R and the SWS-R polish with 5 seeds.
- **Secondary:** the R13/R18 scenarios (base seed 1000, R13 change streams). Reproduction check: repair only,
  greedy re-placement + LS, RCG 120/360 and DE WS-R 4000 must match R13 within 0.1 pp; otherwise reported, not pooled.
- **Missions:** R13 protocol (30 min, belief update tau = 60 s, replan every 120 s and on events), N in {10, 20, 50},
  30 fresh scenarios (5000) and the 30 R13 scenarios (1000), SWS-R lambda 0 and 1 added.

Metrics and statistics exactly as R18 (unit = scenario, mean over changes and seeds; executed coverage as % of the
per-change lattice bound, which bounds the lattice problem only; team km; `int_eff_300s`; feasibility and scheduler
rejections with Clopper-Pearson; paired two-sided Wilcoxon, Holm within each hypothesis family; bootstrap 95 % CI;
TOST +-1 pp).

## Hypotheses (primary data, each N x incumbent cell; Holm over the 9 cells per hypothesis)

- **H1 (front):** SWS-R lambda 1 is not dominated by any baseline (R18 A2 rule) in each cell.
- **H2 (vs reach-limited greedy):** SWS-R lambda 1 dominates RCG 120 (higher-or-equal mean coverage and
  lower-or-equal mean distance, at least one significant).
- **H3 (vs greedy + LS):** SWS-R lambda 1 coverage is equivalent to greedy re-placement + LS (TOST +-1 pp) or higher,
  and its distance is lower (Wilcoxon).
- **H4 (vs DE WS-R):** SWS-R lambda 1 coverage > DE WS-R 4000 coverage.
- **H5 (missions):** SWS-R lambda 1 detection (`pd_final`) is equivalent (TOST +-1 pp) or higher than greedy
  re-placement + LS, with lower km; per N in {10, 20, 50}, Holm over the 3.
- **H6 (executable plans):** at N = 100 the scheduler-rejection share of SWS-R lambda 1 is lower than that of
  greedy re-placement + LS and of RCG 120 (exact McNemar on paired plans), and lower than with the transit rule off.
- **H7 (cost):** median solve time of SWS-R lambda 1 at N = 100 is reported against RCG 120 and greedy + LS (no claim).

"SWS-R wins" is claimed only for the cells where the hypothesis holds; failed cells are reported in the same table.
Ablations reported without a claim: lambda sweep, polish on/off, forced moves, UAVs moved, track rejections.

## Budget and failure rule

Vast, one 128-core box, expected 4-6 h, about $3-5, accounted separately from the Access resubmission cap. A task that
fails for an infrastructure reason is re-run once with the same seeds; every failure and re-run is listed.

## Addendum, 2 Dec 2026 (after the runs; the text above is unchanged)

- **Reporting.** The author decided on 2 Dec 2026 to report this study in the Access-2026-50972 resubmission
  (Sections IV-I and VI-K, Table 16, supplementary Section S11) and not in a separate article.
- **Runs.** The first run (box 63512481, 1 Dec) stopped after a host fault with 269 of 270 stage-1 tasks complete.
  The missing task (scenario 19, N = 100, DE incumbent) and stages 2 to 4 were run on 2 Dec on another host
  (63641057) with the same seeds. For the repeat on the seed-1000 scenarios the replanning tasks were split by
  change type and run by two processes; the 33 858 rows computed by both are identical. Merge rule and checksums:
  `docs/preregistrations/VASTAI_LOG.md`.
- **Tests as implemented** (`experiments/ras/analyze_r19.py`): Holm correction over all tests of one hypothesis (18
  for H2 to H4, i.e. 9 cells x coverage and distance; the TOST of H3 over the 9 cells); H1 with Holm within the cell
  as in R18 A2; H6 pooled over the three incumbents, Holm over its 3 comparisons. The method of the separate manuscript was not run as a baseline.
