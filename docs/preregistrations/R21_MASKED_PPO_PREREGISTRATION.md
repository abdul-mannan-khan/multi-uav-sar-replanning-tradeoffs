# R21 preregistration: PPO placement policy with an admissibility mask

Written and committed on 6 Dec 2026, before any R21 training run. Reviewer 1 (Major 9) noted that the PPO baseline
"would be fairer with an admissibility mask, since its weakness for 10 and 20 UAVs comes mainly from separation
violations". R21 trains that policy. Code: `experiments/ras/r21_ppo_masked.py`; chain: `infra/vastai/ras/r21_chain.sh`.

## Question
Does a PPO placement policy with an admissibility mask produce admissible deployments, and how does its coverage
compare with greedy placement and with DE at 1000 evaluations on the same test scenarios?

## Task and policy
- Task, observation, reward and network are those of the unmasked policies (R4): sequential placement of one UAV per
  step, 2 x 16 x 16 maps plus 4 scalars, reward = marginal coverage in percentage points of survivor mass minus
  0.01 x constraint penalty, two hidden layers of 256 units.
- Action: one of 20 x 20 x 4 = 1600 hover points (cell centres of a 20 x 20 grid over the area, 4 altitude levels from
  50 to 200 m).
- Mask: a hover point is masked out if it lies inside a no-fly zone, leaves less than the 15 % battery reserve, or is
  closer than the minimum separation to a UAV already placed. Invalid-action masking with MaskablePPO (sb3-contrib).
- Hyperparameters, fixed beforehand and not tuned: rollout 8192 steps (8 environments x 1024), batch 512, learning
  rate 3e-4, discount 1.0, GAE 0.95, entropy coefficient 0.01, CPU. The entropy coefficient differs from R4 (0.0)
  because the action is now discrete.
- Training scenarios: random scenarios of the generator with seeds 10,000,000 and above, all 16 terrain and weather
  combinations (R4 drew 4 of the 16; this is corrected here).
- Team sizes 5, 10 and 20; 5 training seeds each (1 to 5); 15 policies.

## Stopping rule (saturation)
- Every 500,000 environment steps each policy is evaluated, deterministically, on 30 validation scenarios (seeds
  20,000,000 to 20,000,029; disjoint from training and test). Metric: mean coverage in percent of survivor mass, with
  an inadmissible deployment counted as 0.
- Training of a team size stops at the first evaluation at which, for all 5 seeds, the best validation value so far
  exceeds the best value up to 2,000,000 steps earlier by less than 0.25 percentage points.
- Minimum budget 3,000,000 steps, maximum 10,000,000 steps. If the maximum is reached without the rule being met, this
  is reported as "not saturated".
- The policy used for the test is the checkpoint at the stopping step, for every seed. No checkpoint selection.

## Test
- The 30 test scenarios of R1, R4 and R9 (`make_scenario`, base seed 1000), each policy run once, deterministically.
- Reported per team size: coverage in percent of the normalizer (inadmissible = 0), mean and standard deviation across
  the 5 seeds; share of admissible deployments over the 150 runs with the exact (Clopper-Pearson) 95 % interval;
  training steps and time; learning curves with the across-seed minimum-maximum band.
- Comparison: per scenario, the mean over the 5 seeds against greedy placement and against DE (two-stage, 1000
  evaluations, median over its seeds) from the R9 file. Paired Wilcoxon signed-rank tests, two-sided, Holm-corrected
  over the 6 tests (3 team sizes x 2 references). The difference is reported whatever its sign.

## Expectations stated beforehand
- E1: with the mask, at least 95 % of the deployments are admissible at every team size.
- E2: no directional prediction for coverage against DE at 1000 evaluations or against greedy placement.

## Trust
- The policy's belief is its action distribution over the admissible hover points; the test uses its mode. The critic
  predicts the episode return. Its estimate at the first state is compared with the realised return on the test
  scenarios (mean error, mean absolute error, Pearson correlation) as the calibration check of the learned value.
- The task is deterministic given the scenario and the deterministic policy, so the spread across training seeds is
  the epistemic part and is reported; there is no aleatoric part at test time.
- The policy cannot abstain, so no risk-coverage curve applies. The failure rate is the share of inadmissible
  deployments with its Clopper-Pearson bound.

## Not covered
Initial deployment only (as in R4); replanning with a learned policy is not tested. One network size and one set of
hyperparameters. The lattice of 1600 hover points is coarser than the continuous space searched by DE.

## Reporting
Supplementary Section S1 gains the masked rows next to the unmasked ones, whatever the result. Compute: one rented
CPU machine (Vast.ai), cost about 1.2 USD.

## Note of 6 Dec 2026, 04:55 UTC (before any result beyond the first validation point)
The first start (04:03 UTC, commit b98ab7a) ran the network update on one CPU thread per policy and reached only
about 210 steps per second. It was stopped after the first validation point (500,000 steps, all 15 policies) and
restarted from scratch with 6 threads for the network update. Nothing else changed: same seeds, task, mask,
hyperparameters, stopping rule and test. The first start's files were discarded and are not used.

Second note, 05:15 UTC: the restart on the first machine failed for an operational reason (two sets of runs started
at once and exhausted its memory; see the authors' run log). The runs reported are those started at 05:14 UTC on
a second machine from commit 77fb7ae, from scratch. No file of the earlier starts is used.
