# SITL campaign R10 — criteria fixed before flying (2026-09-29)

Written and committed before any R10 flight. The analysis of R10 reports exactly these quantities.

**Design.** Missions 10, 11, 12 (make_scenario base seed 6000, 8 UAVs, 2000 m, hover separation 20 m) in
LandscapeMountains, each flown twice with the same event script: arm WS (warm start, no repair) and arm
WS-R (repaired warm start), both DE, 600 evaluations, seeding rho = 1, sigma = 0.01; initial deployment
DE two-stage 2500 evaluations. Steady wind per mission: (0, 0, 0), (4, 2, 0), (8, 4, 0) m/s NED.
One additional mission (13) with 16 UAVs, arm WS-R, wind (4, 2, 0), to test whether AirSim sustains the
larger team; if the stack cannot fly it, that is reported. ClockSpeed 3, 1800 s.

**Event script (every mission).** t = 150 s: no-fly zone (radius 120 m) centred on the initial goal of
one UAV; 400 s: survivor cluster far from the initial deployment; 650 s: weather change; 900 s: no-fly
zone on the initial goal of a second UAV; 1150 s: one UAV fails (returns to its pad); 1400 s: no-fly zone
on the initial goal of a third UAV. UAVs chosen by the mission index (seeded).

**Primary safety criterion.** Minimum 3-D distance between any two airborne UAVs (> 2 m AGL) >= 10 m at
all times; reported per flight and phase. Secondary (reported, not pass/fail): minimum distance against
the 17.5 m pad spacing and the 20 m hover spacing; time spent by any UAV inside a declared no-fly zone
after its declaration time plus the verifier's dispatch lead; airborne collisions reported by AirSim
(any contact of an airborne vehicle, with the AGL at contact).

**Comparative outcomes (WS-R vs WS, paired by mission).** Mission-integrated executed coverage; time any
UAV spends inside a no-fly zone after declaration; number of replans rejected by the verifier; transit
distance flown. Three pairs are too few for a significance test; differences are reported per pair.

**Latency.** Reported as three components per dispatch: planner solve time, dispatch lead + deconfliction
delay, and PX4 response (departure to 2 m of motion, sampled at 10 Hz, so resolution 0.1 s).
