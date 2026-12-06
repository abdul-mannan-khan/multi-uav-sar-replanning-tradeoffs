# SITL campaign R12 — criteria fixed before flying (2026-09-29)

Written and committed before any R12 replay is generated or flown. Answers panel round 2 (point 9): the
recommended pipeline had never been flown, never at N >= 20, only in steady wind, and the tracking error
exceeded the deconfliction margin.

**Pipeline flown (the paper's recommendation).** Initial deployment: lattice greedy placement (50 x 50 x 16
lattice). Replanning after local changes: reach-constrained greedy (RCG), reach 360 m, one block-coordinate
local-search pass. Survivor reports far from the team: greedy re-placement with Hungarian goal assignment.
Mission loop unchanged otherwise (verifier, do-no-harm rule with 1 % margin, evacuation fallback, dispatch lead).

**Separation design.** Safety distance d_sep = 10 m. Tracking margin delta_trk = 16 m, the smallest integer
above the largest tracking error observed in any of the 13 earlier flights (15.3 m). Planning separation =
d_sep + delta_trk = 26 m, enforced between hover points by the planner and along the references by the
verifier (verifier margin 0 on top of it).

**Design.** Missions 20, 21, 22 (make_scenario base seed 6000, 24 UAVs, 2000 m) in LandscapeMountains,
ClockSpeed 3, 1800 s, event script as R10 (NFZ on the initial goal of a UAV at 150, 900 and 1400 s; far
survivor report at 400 s; weather change at 650 s; one UAV fault at 1150 s). Wind: steady (4, 2, 0), (8, 4, 0),
(0, 0, 0) m/s NED plus Ornstein-Uhlenbeck gusts with standard deviation 2, 3 and 2 m/s per horizontal axis
(0.3x vertically), correlation time 5 s, updated every 0.5 s of sim time, seed = mission index; every wind
value applied is logged. If AirSim cannot sustain 24 vehicles, the team size is reduced to 20 and that is
reported.

**Primary safety criterion.** Minimum 3-D distance between any two airborne UAVs (> 2 m AGL) >= 10 m at all
times, per flight. Reported with it: the distribution of pairwise nearest-neighbour distances (1st, 5th and
50th percentiles over airborne samples), airborne collisions reported by AirSim, and time inside declared
no-fly zones after declaration plus dispatch lead.

**Margin check.** Share of airborne samples with tracking error above delta_trk = 16 m, and the maximum
tracking error, per flight. Exceeding 16 m is reported as a margin violation, not hidden.

**Execution fidelity.** Executed over planned mission-integrated coverage, whole mission and restricted to
transit windows (from a dispatch's departure until its last UAV arrives).

**Latency.** Planner solve time per replan on the simulation host; departure to motion (10 Hz sampling).

No comparative claim between planners is drawn from these flights.

## Amendment A (2026-09-29, after flight 1, before any further change is flown)

**What happened.** In mission 20 the verifier could not schedule the initial departures of 24 UAVs from
the pad area within the 900 s delay limit (initial verdict: not accepted), and the mission loop dispatched
the failed schedule anyway (it used the returned delays whether or not the verdict was accepted). UAVs 2
and 3 then left adjacent staging points together at 900.5 s on nearly parallel legs, and their references
came within 7.87 m; the flown minimum was 7.7 m. **Mission 20 fails the primary safety criterion.** Four of
six replanning rounds were also rejected because delays alone could not deconflict them. Missions 21 and
22 (initial rounds verified, departures within 46 s) continue to fly unchanged as preregistered. All
earlier flights (R6, R10) had verified initial rounds (checked).

**Changes (configuration B), fixed before flying them.** (i) The mission loop refuses to dispatch an
unverified initial deployment. (ii) The flight verifier gets the altitude-layer fallback already used
in the benchmark's movement model: when delays alone fail, transits climb at their start to layers
(min_sep + 2 m apart, assigned by decreasing path length), cruise along the no-fly-zone route, and
descend at the goal; the schedule is recomputed and the verified waypoints are the ones flown.
(iii) Launch pads are 26 m apart, equal to the planning separation, so the verifier's relaxation for
starts that are already closer than the required separation cannot apply in the pad area. Missions 20,
21 and 22 are flown again with configuration B under the same criteria, winds and gusts. Both
configurations are reported.
