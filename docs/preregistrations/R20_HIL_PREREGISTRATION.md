# R20: hardware comparison of replanners on the Pixhawk 6C (preregistration)

Written 5 Dec 2026, before any R20 plan was computed or flown. Requested by the author for the Access revision.

## Question

Do the plans of the sparse warm start (SWS-R) and of two benchmark replanners execute on the flight controller
within the tracking margin of the verifier, and how much flying does each plan cost when it is executed?

## Setup

- Hardware: Pixhawk 6C, PX4 1.15.1, simulation-in-hardware mode, propellers removed; commanded by the Jetson Orin
  Nano Super over USB MAVLink (the bench of Section V-K). One vehicle; the legs of a plan are replayed one UAV at a
  time. No board parameter is changed.
- Mission state: the 16-UAV demonstration mission (scenario 13, base seed 6000, replay `demo_m13_b16000.json`) just
  before the no-fly zone declared at 900 s. Positions: the last goal dispatched to each UAV before 900 s.
- Common first step: the verified immediate exit of any UAV inside the new zone. All replanners plan from the
  positions after the exit.
- Replanners (one plan each, computed on the Jetson by `sim/hil/r20_make_plans.py`):
  1. SWS-R, lambda = 1 (primary configuration of R19).
  2. DE warm start with feasibility repair (DE WS-R), 4000 evaluations, R18/R19 configuration of the 20-UAV class,
     seed 13.
  3. Greedy re-placement with minimum-distance assignment and local search.
- Each plan passes the mission verifier with the altitude-layer fallback. A plan the verifier rejects is reported
  as rejected and is not flown.
- Every UAV whose goal is at least 1 m from its position is flown: window from 4 s before its departure to 8 s
  after the end of its reference, reference and feed-forward as in the October flights (`hil_fly.py --ref verified`).
  The common exit leg is flown once.

## Outcomes (descriptive; one mission state, no hypothesis test)

Per method: UAVs moved; planned distance (sum of straight distances) and reference path length; distance flown by
the vehicle (path length of the logged positions between departure and arrival); flight time (departure to within
1 m of the goal); tracking error in transit (median, 95th percentile, maximum) against the 7.5 m margin; model
coverage of the plan as a share of the upper bound; solve time on the Jetson.

Primary outcome: the maximum transit tracking error of each method, compared with the 7.5 m margin.

## Rules

- A window that fails for a bench reason (no arming, lost USB link, timeout) is repeated up to two times and the
  failure is reported. No window is dropped for its result.
- The plans are computed once and not recomputed after seeing a flight.
- Limits stated in advance: one mission state, one seed for DE WS-R, one vehicle with simulated dynamics, flat
  ground, no interaction between vehicles on the hardware.

## Amendment of 5 Dec 2026, about 17:00 UK, before any flight (author's instruction)

The plans were computed once on the Jetson (commit after 97880e1; `results/ras/r20_hil/plans/`) and stay as they are.
No leg had been flown when this amendment was written. Two things change, both on the author's instruction to "do
HIL with AirSim on this laptop":

1. Hardware loop. The Pixhawk 6C runs PX4 1.15.1 in HITL mode (SYS_HITL = 1, airframe 4019 unchanged). AirSim 1.8.1
   (AirSimNH, flat suburban scene, one of the two environments of the article's flights) on the laptop simulates the
   vehicle dynamics and the sensors and receives the motor commands, through the MAVLink router on the Jetson. The
   board's own simulation (simulation-in-hardware) is not used. Run-only parameter writes: SYS_HITL 1, COM_RC_IN_MODE
   4, MPC_XY_VEL_MAX 15 (was 12), GF_ACTION 0 (fence off), HIL_ACT_FUNC1-4 = 101-104. All are restored from the
   same-day backup afterwards and read back.
2. Flight procedure. One flight per method instead of one flight per leg: the vehicle takes off, flies the leg of
   every moved UAV in turn (each leg at its own start altitude, starting from where the vehicle is), returns above
   the take-off point and lands. Windows, reference and feed-forward per leg are as stated above. The common exit
   legs are one further flight.

Outcomes, primary outcome and rules are unchanged. A flight that fails for a bench reason is repeated up to two
times and the failure is reported.

## Amendment of 6 Dec 2026: second mission state (well-placed team), written before its plans were computed

The first state was flown on 5 Dec. Its team was poorly placed before the replan (43.8 % of the bound), so all three
replanners moved almost every UAV, and the flights correspond to the "poor starting deployment" case of the
benchmark. The author asked for the case the article's main claim is about. This second state is added after the
results of the first were seen; that is stated wherever it is reported, and the first state stays in the article.

- State B: the same scenario at 900 s (scenario 13, 16 UAVs, updates before 900 s applied). Starting positions: the
  Greedy + LS deployment of that scenario (greedy placement, then three passes of local search), as for the "good
  starting deployment" of the benchmark. Change: a no-fly zone of the mission's radius (120 m) centred on the
  deployed UAV nearest to the centre of the mission's zone, i.e. the benchmark's "no-fly zone over a deployed UAV".
- Everything else as for the first state and its amendment of 5 Dec: common verified exit, the same three
  replanners and settings, verifier with layer fallback, plans computed once on the Jetson, one flight per
  replanner in PX4 HITL with AirSim, every UAV moving at least 1 m flown, same outcomes and rules.
- The time outcome reported in the article is the planned team transit time (UAVs fly in parallel); the summed
  single-vehicle time is kept in the data.
- No expectation is tested. Whatever the plans and flights of state B show is reported.
