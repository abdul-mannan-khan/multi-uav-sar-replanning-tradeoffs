# SITL campaign R14 — criteria fixed before flying (2026-09-29)

Committed before any R14 replay is generated or flown. Answers panel round 3 (point 10): three flights of
configuration B, on the missions used to debug the mission loop, without a comparative arm, with a margin
derived from a maximum instead of a quantile.

**Missions.** Eight new missions, indices 30-37 (make_scenario base seed 6000, 24 UAVs, 2000 m, LandscapeMountains),
never used before; event script as R10/R12 (no-fly zone on the initial goal of a UAV at 150, 900, 1400 s; far
survivor report at 400 s; weather change at 650 s; one UAV fault at 1150 s). Initial deployment: greedy placement
+ block-coordinate local search. Wind per mission index m: steady (0,0,0), (4,2,0), (8,4,0) m/s NED for m mod 3 =
0, 1, 2, plus Ornstein-Uhlenbeck gusts of 2 m/s (m even) or 3 m/s (m odd) per horizontal axis, correlation time
5 s, seed = m.

**Arms (paired by mission).** RCG: reach-constrained greedy replanner, reach 360 m, one local-search pass, for
every change. GR+LS: greedy re-placement with Hungarian goal assignment and one local-search pass, for every
change. Mission loop of configuration B (verified dispatch only, altitude-layer fallback, pads at the planning
separation, 1 % do-no-harm margin, evacuation fallback). ClockSpeed 3.

**Margin.** delta_trk = 14 m = ceil of the pooled 99.99th percentile (13.86 m) of the tracking error over the
306,985 active-vehicle samples of the five R12 flights flown in gusts without the loop defect (A21, A22, B20-B22);
planning separation d_sep + delta_trk = 24 m.

**Control.** Missions 30 and 31, arm RCG, flown a second time at ClockSpeed 1, to test whether tracking errors
depend on the 3x speed-up.

**Primary safety criterion.** Minimum 3-D distance between any two airborne UAVs (> 2 m AGL) >= 10 m at all
times, every flight. Reported with it: nearest-neighbour distance percentiles, airborne collisions, ground
contacts (count, phase), share of samples with tracking error > delta_trk, NFZ UAV-seconds after declaration.

**Comparative outcomes (RCG vs GR+LS, 8 pairs).** Executed mission-integrated coverage; total transit distance;
mean and maximum completion time of replanning rounds (last arrival after departure epoch); rejected rounds.
Paired Wilcoxon over the 8 missions, reported with the per-pair differences; no correction beyond Holm over
these four outcomes.

**If AirSim cannot sustain a flight,** it is retried once; a flight that fails twice is reported as not flown.

## Amendment A (2026-09-29, after replay generation, before any R14 flight had finished)

The mission loop refused to start missions 31 and 33: the verifier could not schedule the initial departure of
24 UAVs from the pads within 900 s, even with the altitude-layer fallback, and an unverified initial deployment
is not dispatched (configuration B). Both arms share the initial deployment, so both pairs are lost. These two
missions are reported as "not flown: initial deployment not verifiable". Replacement rule, fixed now: missions
are replaced by the next unused indices (38, 39, 40, 41, in order) until eight pairs are flown or the indices are
exhausted; replacements use the same wind and gust rule (by index), the same arms and criteria. The real-time
control for mission 31 is replaced by mission 32.

## Amendment B (2026-09-29, after 12 flights of configuration B, before any further flight)

**What happened.** In mission 30, arm RCG, UAVs 2 and 21 collided at 110 m AGL at 1215 s (minimum distance 0.33 m,
53 contacts). UAV 2 had been declared faulty at 1150 s; the mission loop removed it from the team, but the harness
kept it airborne, hovering at its last position until a return slot was free ('lost-rtl-wait'). The planner treated
that position as free and sent UAV 21 to almost exactly it; the verified references of the active team stayed at
least 33 m apart. The defect is in the mission loop (a faulted UAV that is still airborne is not an obstacle to the
planner or the verifier) and affects both arms. **Mission 30 RCG fails the primary safety criterion.**

**Configuration C, fixed now.** When a UAV is declared faulty, its last position becomes a keep-out cylinder of the
planning-separation radius (24 m) in the agent's belief until the end of the mission, so that planning, routing and
verification keep every other UAV and transit clear of it. All eight missions (30, 32, 34, 35, 36, 37 and the
replacements 38, 41) are flown again in both arms with configuration C under the same criteria, winds and gusts.
Configuration B flights are reported as flown. The return transit of the faulted UAV is scheduled by the harness
against the other vehicles' current references only; a later plan could still cross it, and this residual risk is
reported.
The configuration-B flights of missions 38 and 41, not yet complete when this amendment was written, were
cancelled; the configuration-B real-time control of mission 30 was interrupted when its instance stopped and is
not reported. Real-time controls are flown in configuration C (missions 30 and 36, arm RCG, ClockSpeed 1).

## Amendment C (2026-09-29, after 11 flights of configuration C)

**What happened.** Mission 30, arm RCG, collided again in configuration C (minimum distance 0.34 m, 5 contacts,
UAVs 2 and 21, as in configuration B). The keep-out of Amendment B never took effect: the world event of the fault
removes the faulted UAV's leg before the mission loop handles the fault message, so the faulted UAV was no longer
among the active UAVs when the keep-out was to be placed, and no zone was added (the replay's belief no-fly-zone
timeline confirms it). Configuration C is therefore behaviourally identical to configuration B; its 11 completed
flights are reported as replicates of configuration B (10 met the criterion, mission 30 RCG did not, reproducing the
defect). The remaining configuration-C flights were stopped.

**Configuration D, fixed now.** The mission loop records the faulted UAV's position when the fault occurs and places
the keep-out there (commit after adfa13f). Before flying, a replay of mission 30 (RCG) is generated and checked: the
keep-out must appear in the belief no-fly-zone timeline at 1150 s and no dispatched goal may lie inside it. All eight
pairs (30, 32, 34, 35, 36, 37, 38, 41) and the two real-time controls (30 and 36, RCG, ClockSpeed 1) are flown in
configuration D under the same criteria, winds and gusts.
