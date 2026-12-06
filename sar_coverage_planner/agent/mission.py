#!/usr/bin/env python3
"""
Event-driven mission loop: interpretation -> decision -> tool -> verifier ->
dissemination -> flight, scored against the *true* scenario over time.

Mission-integrated detection J = integral over [0, T] of F_{S(t)}(q(t)) dt,
with F the coverage fitness, S(t) the true scenario and q(t) the positions the
UAVs actually occupy (interpolated along transits). Misinterpretation, slow
reasoning, slow solving and lost/late plan messages therefore all reduce J.

Tiers: 'fog' = ground control station (GCS), 'edge' = onboard companion
computer (solver time scaled by ``edge_slowdown``). Field messages arrive at
the GCS; UAVs cut off from the GCS can only act on what they sense locally
(loss of a peer or of the GCS route) and repair at the edge.

Policies (``RulePolicy``, ``LLMPolicy``) choose the tier and the tool call;
``StaticPolicy`` never replans (lower bound).
"""

import copy
import heapq
import json
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..comms import ConnectivityPenalty, NetworkModel
from ..sensor_model import check_constraints, compute_coverage_score, precompute_scenario
from ..solvers import solve
from .edge import LOST_LINK, evacuation_plans, in_known_zone, launch_staging, repair as edge_repair, rtl_slot
from .events import FieldMessage
from .interpreters import Interpretation, LLMInterpreter
from .safety import RESTRICTIVE, CrossCheckedInterpreter
from .updates import apply_update, update_error, validate
from .verifier import transit_waypoints, verify
from ..comms import Terrain
from ..trajectory import TransitLimits, transit_path

PLAN_HEADER_BYTES = 32
SETPOINT_BYTES = 24            # 3 x float64 target per UAV
RESEND_PERIOD_S = 2.0
INITIAL_MAX_DELAY_S = 900.0   # departure-delay limit for the initial deployment
REF_DT_S = 0.5            # sample period of the stored transit references (= verifier dt)
MAX_RESENDS = 5
DISPATCH_LEAD_S = (MAX_RESENDS + 1) * RESEND_PERIOD_S   # >= worst-case delivery with resends


@dataclass
class ToolCall:
    tier: str = 'fog'          # 'fog' | 'edge' | 'none'
    algo: str = 'de'
    mode: str = 'ws'           # 'cold' | 'cf' | 'ws'
    budget: int = 600
    comm_aware: bool = True
    repair: bool = False       # warm start with feasibility repair (solvers.repair_incumbent)
    warm: Optional[dict] = None   # warm-start seeding {'warm_fraction', 'warm_sigma'} (default: solver's)
    params: Optional[dict] = None  # solver params (e.g. {'reach_m': 360} for algo='rcg')


@dataclass
class EventRecord:
    t: float
    text: str
    family: str
    truth: Dict
    interp: Dict
    interp_source: str
    interp_error: Dict
    call: Dict
    reason_s: float
    solve_s: float
    verdict: Dict
    delivered: int
    comm_s_mean: float
    effective_s: float
    score_before: float
    score_after_plan: float
    disconnected: List[int]
    true_violation: float = 0.0     # constraint penalty of the dispatched plan vs TRUE scenario
    sent_t: float = 0.0             # when the message was sent (event time); t = arrival
    verify_s: float = 0.0           # verifier wall time for this decision


# ---------------------------------------------------------------- policies
class StaticPolicy:
    name = 'static'

    def decide(self, update, state) -> ToolCall:
        return ToolCall(tier='none')


class RulePolicy:
    """Deterministic tool choice from the update kind and the plan's footprint.

    Local changes -> warm-start repair with ``ws_algo``; survivors reported far
    from current coverage -> coarse-to-fine global search with ``cf_algo``.
    ``algo`` sets both (backward compatible).
    """
    name = 'rules'

    def __init__(self, ws_budget=600, cf_budget=2500, algo=None, far_factor=1.5,
                 ws_algo='de', cf_algo='de', ws_repair=False, ws_warm=None, ws_params=None):
        self.ws_budget, self.cf_budget = ws_budget, cf_budget
        self.ws_repair = ws_repair
        self.ws_warm = ws_warm
        self.ws_params = ws_params
        self.ws_algo = algo or ws_algo
        self.cf_algo = algo or cf_algo
        self.far = far_factor

    def decide(self, update, state) -> ToolCall:
        kind = update.get('kind')
        if kind == 'none':
            return ToolCall(tier='none')
        if kind == 'survivor':
            pos = state['positions']
            d = np.hypot(pos[:, 0] - update['x'], pos[:, 1] - update['y']).min()
            footprint = np.tan(np.radians(30.0)) * pos[:, 2].max()
            if d > self.far * footprint + update['radius']:
                return ToolCall(algo=self.cf_algo, mode='cf', budget=self.cf_budget)
        return ToolCall(algo=self.ws_algo, mode='ws', budget=self.ws_budget,
                        repair=self.ws_repair, warm=self.ws_warm, params=self.ws_params)


class LLMPolicy:
    """The LLM chooses the tool call from a compact state summary.

    Its answer is validated against the allowed options; invalid answers fall
    back to ``RulePolicy`` (counted in the records).
    """
    name = 'llm'
    OPTIONS = {'mode': ('none', 'ws', 'cf', 'cold'), 'budget': (300, 600, 1200, 2500)}

    def __init__(self, client: LLMInterpreter, fallback: Optional[RulePolicy] = None):
        self.client = client
        self.fallback = fallback or RulePolicy()
        self.last_latency_s = 0.0
        self.fallbacks = 0

    def decide(self, update, state) -> ToolCall:
        pos = state['positions']
        summary = {
            'update': update,
            'uav_positions_m': np.round(pos, 0).tolist(),
            'weather': state['weather'],
            'disconnected_uavs': state['disconnected'],
            'last_solve_ms': state.get('last_solve_ms'),
        }
        prompt = ('Choose how to replan a multi-UAV search deployment after this update. '
                  '"ws" = quick local repair from the current deployment, "cf" = coarse-to-fine '
                  'global re-optimisation (slower, better when survivors appear far from current '
                  'coverage), "cold" = full optimisation from scratch (slowest), "none" = keep '
                  'the current plan. Larger budgets are slower but better. Reply with JSON '
                  '{"mode": one of ' + json.dumps(self.OPTIONS['mode']) + ', "budget": one of '
                  + json.dumps(self.OPTIONS['budget']) + '}.\nState: ' + json.dumps(summary))
        t0 = time.perf_counter()
        try:
            reply = self.client._chat([{'role': 'user', 'content': prompt}])
            choice = self.client._parse(reply['choices'][0]['message']['content'])
            mode, budget = choice.get('mode'), choice.get('budget')
            if mode not in self.OPTIONS['mode'] or budget not in self.OPTIONS['budget']:
                raise ValueError(f'invalid choice {choice}')
            algo = self.fallback.ws_algo if mode == 'ws' else self.fallback.cf_algo
            call = ToolCall(tier='none') if mode == 'none' else \
                ToolCall(algo=algo, mode=mode, budget=int(budget))
        except Exception:
            self.fallbacks += 1
            call = self.fallback.decide(update, state)
        self.last_latency_s = time.perf_counter() - t0
        return call


class LLMPlannerPolicy:
    """Baseline: the LLM outputs UAV positions itself (no optimiser tool).

    Its positions still go through the verifier; rejected plans are not flown.
    """
    name = 'llm-planner'

    def __init__(self, client: LLMInterpreter):
        self.client = client
        self.last_latency_s = 0.0
        self.failures = 0

    def decide(self, update, state) -> ToolCall:
        self.last_latency_s = 0.0          # planning latency is charged as solve time
        return ToolCall(mode='llm', tier='fog')

    def plan(self, scen, prev):
        area = scen.grid_size[0] * scen.grid_resolution
        brief = {
            'area_m': area, 'n_uavs': len(prev), 'altitude_range_m': [scen.alt_min, scen.alt_max],
            'survivor_clusters': [{k: round(v, 0) if k != 'weight' else round(v, 2)
                                   for k, v in c.items()} for c in scen.survivor_clusters],
            'no_fly_zones': [[round(v, 0) for v in z] for z in scen.no_fly_zones],
            'weather': scen.weather, 'launch_xy': [round(v, 0) for v in scen.launch_position],
            'current_positions': np.round(prev, 0).tolist(),
            'min_separation_m': scen.min_separation_m,
        }
        prompt = ('Place the UAVs to maximise expected detection of survivors. Each UAV camera '
                  'covers a circle of radius 0.58*altitude; detection falls with altitude and '
                  'with distance from the circle centre. Stay outside no-fly zones, inside the '
                  'area and altitude range, and keep UAVs apart. Reply with JSON '
                  '{"positions": [[x, y, z], ...]} with exactly ' + str(len(prev)) +
                  ' entries.\nMission: ' + json.dumps(brief))
        t0 = time.perf_counter()
        try:
            reply = self.client._chat([{'role': 'user', 'content': prompt}])
            pos = np.array(self.client._parse(
                reply['choices'][0]['message']['content'])['positions'], dtype=float)
            if pos.shape != prev.shape:
                raise ValueError(f'shape {pos.shape}')
        except Exception:
            self.failures += 1
            pos = None
        self.last_latency_s = time.perf_counter() - t0
        return pos


# ------------------------------------------------------------ mission loop
@dataclass
class MissionConfig:
    horizon_s: float = 1800.0
    score_dt_s: float = 5.0
    edge_slowdown: float = 4.0
    edge_budget: int = 300
    initial_budget: int = 2500
    initial_algo: str = 'de'
    initial_mode: str = 'cf'
    seed: int = 0
    lost_link: str = 'repair'        # 'hold' | 'rtl' | 'repair' (see edge.py)
    improve_margin: float = 0.01     # dispatch only if >1 % better than the incumbent
    deconflict_retry: bool = True    # one verifier-guided tool retry on deconfliction failure
    evacuate: bool = True            # verified evacuation fallback when a known NFZ invalidates the plan
    track_margin_m: Optional[float] = None   # verifier tracking margin (None: verifier.TRACK_MARGIN_M)
    layer_fallback: bool = False             # verifier altitude-layer fallback when delays alone fail
    require_verified_initial: bool = False   # refuse to dispatch an unverified initial deployment
    pad_spacing_m: Optional[float] = None    # launch-pad spacing (None: edge.PAD_SPACING_M)
    fault_keepout: bool = False              # keep-out zone around a faulted UAV until the end of the mission
    footprint_keepout: bool = False          # plan on no-fly zones widened by the largest camera footprint radius,
                                             # so that no footprint extends over a zone (demonstration option)
    survivor_priority: float = 1.0           # >1: a survivor report also adds a priority zone of this weight
    immediate_exit: bool = False             # UAVs inside a newly known no-fly zone exit at once (verified
                                             # shortest escape), before the replan; the replan departs after
    # Operator model (human-on-the-loop): answers after a log-normal delay with the
    # given median, is wrong with probability op_error (a displaced or dropped
    # update), and does not answer with probability op_no_response.
    op_delay_median_s: float = 60.0
    op_delay_sigma: float = 0.0
    op_error: float = 0.0
    op_no_response: float = 0.0
    # Field-message ingress to the GCS: each transmission is lost with probability
    # ingress_loss and repeated by the sender after ingress_repeat_s (at most
    # ingress_tries times); delivered messages arrive after ingress_delay_s.
    ingress_loss: float = 0.0
    ingress_delay_s: float = 0.0
    ingress_repeat_s: float = 90.0
    ingress_tries: int = 3
    # Deterministic mitigations of mission-level attacks (off by default):
    # telemetry_check  - a fault report for a UAV whose telemetry is live is not
    #                    applied but referred to the operator;
    # restriction_cap  - automatically applied (unconfirmed) no-fly zones may cover at
    #                    most this fraction of the area; beyond it they wait for the
    #                    operator (0 = no cap).
    telemetry_check: bool = False
    restriction_cap: float = 0.0
    # Dispatch hold: while a suspected but unlocated restriction (trip-wire fired,
    # neither channel located it) awaits the operator, no new plan is dispatched
    # unless the plan being flown has become inadmissible; bounded by this timeout.
    hold_timeout_s: float = 300.0
    verifier_scope: str = 'full'     # 'full' or 'geofence' (baseline gate)
    link_check_s: float = 30.0


@dataclass
class _Leg:
    """One UAV's motion: hold at a until t0, then follow ``ref`` (the PX4-feasible
    reference along the waypoints ``wp``, area frame, one sample every ``dt``) and
    arrive at b at t1. Without ``ref`` the motion is linear in time (tests)."""
    a: np.ndarray
    b: np.ndarray
    t0: float
    t1: float
    wp: Optional[np.ndarray] = None
    ref: Optional[np.ndarray] = None
    dt: float = 0.5

    def at(self, t):
        if t <= self.t0:
            return self.a
        if t >= self.t1:
            return self.b
        if self.ref is not None and len(self.ref) > 1:
            x = (t - self.t0) / self.dt
            i = min(int(x), len(self.ref) - 2)
            return self.ref[i] + (self.ref[i + 1] - self.ref[i]) * (x - i)
        f = (t - self.t0) / (self.t1 - self.t0)
        if self.wp is None or len(self.wp) <= 2:
            return self.a + (self.b - self.a) * f
        seg = np.linalg.norm(np.diff(self.wp, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        x = f * s[-1]
        i = min(int(np.searchsorted(s, x, side='right')) - 1, len(seg) - 1)
        return self.wp[i] + (self.wp[i + 1] - self.wp[i]) * ((x - s[i]) / max(seg[i], 1e-9))


def make_leg(start, goal, depart, scenario, height, limits, wp=None) -> _Leg:
    """Leg from start to goal departing at ``depart``, routed around the no-fly zones
    in ``scenario`` (the belief it was planned and verified on), timed on the shared
    PX4-feasible reference."""
    start, goal = np.asarray(start, float).copy(), np.asarray(goal, float).copy()
    wp = transit_waypoints(start, goal, scenario) if wp is None else np.asarray(wp, float)
    ref, _ = transit_path(wp, height, limits, REF_DT_S)
    return _Leg(start, goal, depart, depart + (len(ref) - 1) * REF_DT_S, wp, ref, REF_DT_S)


class MissionRunner:
    """Run one mission for one agent configuration.

    Args:
        scenario: true initial scenario (the agent's belief starts equal to it).
        messages: FieldMessage list sorted by time.
        interpreter: object with ``interpret(text, active=...)`` or ``None`` for
            the oracle (ground-truth updates).
        policy: StaticPolicy / RulePolicy / LLMPolicy.
        network: comms.NetworkModel or None (ideal, instantaneous links).
    """

    def __init__(self, scenario, messages, interpreter, policy,
                 network: Optional[NetworkModel] = None, config: Optional[MissionConfig] = None,
                 plan_network: Optional[NetworkModel] = None):
        self.true = scenario
        self.belief = scenario
        self.messages = messages
        self.interp = interpreter
        self.policy = policy
        self.net = network                  # the world's radio network (may be stochastic)
        self.plan_net = plan_network or network   # the model the agent plans/verifies with
        self.cfg = config or MissionConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.active = list(range(1, scenario.n_uavs + 1))
        self.true_active = list(self.active)
        self.legs: Dict[int, _Leg] = {}            # current leg per UAV
        self.history: Dict[int, List] = {}         # (created_at, leg) per UAV, in order
        self.timeline = []           # (t, true scenario, true active) change points
        self.records: List[EventRecord] = []
        self._terrain = Terrain(scenario.elevation_map, scenario.grid_resolution)
        self._limits = TransitLimits(v_h=min(scenario.transit_speed_ms, TransitLimits().v_h))
        self.link_events: List[Dict] = []
        self.dispatches: List[Dict] = []     # every setpoint a UAV accepted (for SITL replay)
        self.last_belief: Dict[int, object] = {}
        self._holds: Dict[int, float] = {}      # pending unlocated-restriction queries -> expiry
        self._hold_seq = 0
        self._suspect = False
        self.keepouts: List[Dict] = []
        self._fault_pos: Dict[int, np.ndarray] = {}
        self._exit_until = -1.0
        self.exits: List[Dict] = []

    # -- helpers --------------------------------------------------------
    def _clearance_m(self, scen):
        from .verifier import TRACK_MARGIN_M
        m = TRACK_MARGIN_M if self.cfg.track_margin_m is None else self.cfg.track_margin_m
        return max(getattr(scen, 'min_separation_m', 0.0), 10.0) + m

    def _vkw(self):
        kw = {} if self.cfg.track_margin_m is None else {'track_margin': self.cfg.track_margin_m}
        if self.cfg.layer_fallback:
            kw['layer_fallback'] = True
        return kw

    def _positions(self, t, ids):
        """Where each UAV is (or, for t ahead of now, will be) at time t."""
        return self._positions_at(t, ids)

    def _set_leg(self, uid, leg, created):
        """Leg that takes over at ``created``; a pending leg that would have taken over
        later is superseded (never flown)."""
        hist = [(c, lg) for c, lg in self.history.get(uid, []) if c <= created + 1e-9]
        hist.append((created, leg))
        self.history[uid] = hist
        self.legs[uid] = leg

    def _positions_at(self, t, ids):
        """Where each UAV was at time t (full leg history, for scoring)."""
        out = []
        for i in ids:
            hist = self.history[i]
            k = max(j for j, (c, _) in enumerate(hist) if c <= t + 1e-9) \
                if hist[0][0] <= t + 1e-9 else 0
            out.append(hist[k][1].at(t))
        return np.array(out)

    def _conn_penalty(self, scen):
        if self.plan_net is None:
            return None
        return ConnectivityPenalty(self.plan_net, scen)

    def _solve(self, scen, call: ToolCall, prev, clear_of=None):
        extra = self._conn_penalty(scen) if call.comm_aware else None
        if clear_of is not None:
            extra = _with_clearance(extra, clear_of, self._clearance_m(scen))
        res = solve(scen, algo=call.algo, mode=call.mode, budget=call.budget,
                    prev_positions=prev, seed=int(self.rng.integers(1 << 30)),
                    extra_penalty=extra, repair=(call.repair and call.mode == 'ws'),
                    params=call.params,
                    **(call.warm if (call.warm and call.mode == 'ws') else {}))
        slow = self.cfg.edge_slowdown if call.tier == 'edge' else 1.0
        return res, res.solve_time_ms / 1000.0 * slow

    def _dispatch(self, t_ready, t_dep, ids, plan, verdict, start, scen):
        """Send setpoints over the network. Every UAV that receives the plan keeps flying
        its current leg until the common departure epoch ``t_dep``, then waits its
        verified delay at ``start`` (its position at t_dep, the one verified) and flies
        the verified reference. The lead t_dep - t_ready covers every resend, so a
        plan is either received before t_dep or not at all."""
        delivered, comm = 0, []
        snap = self.net.snapshot(self._positions(t_ready, ids)) if self.net is not None else None
        n_bytes = PLAN_HEADER_BYTES + SETPOINT_BYTES
        delays = verdict.departure_delays_s if verdict.departure_delays_s is not None \
            else np.zeros(len(ids))
        for k, uid in enumerate(ids):
            ok, lat = True, 0.0
            if snap is not None:
                ok, lat, tries = False, 0.0, 0
                while not ok and tries <= MAX_RESENDS:
                    ok, one = snap.sample_delivery(k, n_bytes, self.rng)
                    lat += one if ok else RESEND_PERIOD_S
                    tries += 1
            if not ok:
                continue
            delivered += 1
            self.last_belief[uid] = self.belief
            comm.append(lat)
            depart = t_dep + float(delays[k])
            leg = make_leg(start[k], plan[k], depart, scen, self._terrain.height, self._limits,
                           wp=None if verdict.waypoints is None else verdict.waypoints[k])
            self._set_leg(uid, leg, t_dep)
            self.dispatches.append({'t': t_ready + lat, 'uav': uid, 'goal': plan[k].tolist(),
                                    'waypoints': leg.wp.tolist(), 't_dep': t_dep,
                                    'depart': depart, 'source': 'gcs'})
        return delivered, (float(np.mean(comm)) if comm else np.inf)

    # -- main -------------------------------------------------------------
    def run(self) -> Dict:
        cfg = self.cfg
        plan0 = self._inflate(self.true)
        init = solve(plan0, algo=cfg.initial_algo, mode=cfg.initial_mode,
                     budget=cfg.initial_budget, seed=cfg.seed,
                     extra_penalty=self._conn_penalty(self.true))
        # The initial deployment is verified like every other plan: from the staging
        # points above the launch pads, with deconflicted departures (a longer delay
        # limit, since the whole fleet leaves the pad area).
        stage = launch_staging(self.true, len(self.active), cfg.pad_spacing_m)
        v0 = verify(init.positions, plan0, current=stage, network=self.plan_net, **self._vkw(),
                    allow_disconnected=True, max_delay_s=INITIAL_MAX_DELAY_S)
        self.initial_verdict = {'accepted': v0.accepted, 'reasons': v0.reasons, 'layered': v0.layered}
        if not v0.accepted and cfg.require_verified_initial:
            raise RuntimeError(f'initial deployment not verified: {v0.reasons}')
        delays = v0.departure_delays_s if v0.departure_delays_s is not None \
            else np.zeros(len(self.active))
        for k, uid in enumerate(self.active):
            leg = make_leg(stage[k], init.positions[k], float(delays[k]), self.true,
                           self._terrain.height, self._limits,
                           wp=None if v0.waypoints is None else v0.waypoints[k])
            self._set_leg(uid, leg, 0.0)
            self.last_belief[uid] = self.belief
            self.dispatches.append({'t': 0.0, 'uav': uid, 'goal': init.positions[k].tolist(),
                                    'waypoints': leg.wp.tolist(), 't_dep': 0.0,
                                    'depart': float(delays[k]), 'source': 'initial'})
        self.timeline.append((0.0, self.true, list(self.true_active)))

        # World changes happen at message time; the agent sees a message only when
        # (and if) it arrives over the ingress link. Operator confirmations and
        # link checks are queued as they arise.
        ing_rng = np.random.default_rng(cfg.seed + 104729)
        queue = []
        self.ingress_lost = 0
        for i, m in enumerate(self.messages):
            queue.append((m.t, 2 * i, FieldMessage(m.t, m.text, m.truth, m.family,
                                                   dict(m.meta, world=True))))
            t_arr = None
            for k in range(max(cfg.ingress_tries, 1)):
                if ing_rng.random() >= cfg.ingress_loss:
                    t_arr = m.t + k * cfg.ingress_repeat_s + cfg.ingress_delay_s
                    break
            if t_arr is None:
                self.ingress_lost += 1
                continue
            queue.append((t_arr, 2 * i + 1, FieldMessage(t_arr, m.text, m.truth, m.family,
                                                         dict(m.meta, deliver=True,
                                                              sent_t=m.t))))
        seq = 2 * len(self.messages) + 1
        if self.net is not None and cfg.lost_link in LOST_LINK:
            for t_chk in np.arange(cfg.link_check_s, cfg.horizon_s, cfg.link_check_s):
                chk = FieldMessage(float(t_chk), '', {'kind': 'none'}, 'link_check',
                                   {'link_check': True})
                queue.append((chk.t, seq, chk))
                seq += 1
        heapq.heapify(queue)
        self.operator_answers = 0
        self.operator_queries = 0
        self.auto_nfz_area = 0.0
        self.op_rng = np.random.default_rng(cfg.seed + 7919)
        while queue:
            _, _, msg = heapq.heappop(queue)
            if msg.t > cfg.horizon_s:
                break
            if msg.meta.get('link_check'):
                self._link_check(msg.t)
                continue
            if msg.meta.get('operator'):
                self.operator_answers += 1
                self.records.append(self._handle(msg, oracle=True))
                continue
            if msg.meta.get('world'):
                # The world changes when the event happens.
                if msg.truth['kind'] != 'none':
                    self.true, self.true_active = apply_update(self.true, msg.truth,
                                                               self.true_active)
                    if msg.truth['kind'] == 'uav_fault':
                        u_f = msg.truth['uav']
                        if u_f in self.history:          # where the faulted UAV is when the fault occurs
                            self._fault_pos[u_f] = self._positions_at(msg.t, [u_f])[0]
                        self.legs.pop(u_f, None)
                    self.timeline.append((msg.t, self.true, list(self.true_active)))
                continue
            rec = self._handle(msg)
            self.records.append(rec)
            if rec.interp_source.endswith(':query'):
                self.operator_queries += 1
                answer = self._operator_answer(msg)
                if self._suspect and answer is not None:
                    answer.meta['hold_key'] = self._hold_seq
                if answer is not None:
                    answer.meta['retract'] = list(self._provisional)
                    heapq.heappush(queue, (answer.t, seq, answer))
                    seq += 1
        J, disc_frac = self._integrate()
        return {'J': J, 'disconnected_fraction': disc_frac,
                'nfz_violation_fraction': self.nfz_violation_fraction,
                'sep_violation_fraction': self.sep_violation_fraction,
                'min_separation_m': self.min_separation,
                'initial_verdict': self.initial_verdict,
                'records': [r.__dict__ for r in self.records],
                'link_events': self.link_events,
                'dispatches': self.dispatches,
                'timeline': [{'t': t, 'active': a} for t, _, a in self.timeline],
                'initial_solve_ms': init.solve_time_ms,
                'operator_answers': self.operator_answers,
                'operator_queries': self.operator_queries,
                'ingress_lost': self.ingress_lost}

    def _mitigate(self, upd, t):
        """Deterministic attack mitigations; returns (update to apply, held_for_operator)."""
        cfg = self.cfg
        held = False
        if cfg.telemetry_check and upd.get('kind') == 'uav_fault':
            uid = upd.get('uav')
            ids = [i for i in self.active if i in self.legs]
            if uid in self.legs and self.net is not None and uid in ids:
                if self.net.snapshot(self._positions(t, ids)).connected(ids.index(uid)):
                    upd, held = {'kind': 'none'}, True     # telemetry says the UAV is fine
        if cfg.restriction_cap > 0 and upd.get('kind') == 'nfz':
            area = (self.true.grid_size[0] * self.true.grid_resolution) ** 2
            new = np.pi * upd['radius'] ** 2
            if self.auto_nfz_area + new > cfg.restriction_cap * area:
                upd, held = {'kind': 'none'}, True
            else:
                self.auto_nfz_area += new
        return upd, held

    def _operator_answer(self, msg):
        """Simulated operator: delayed, possibly wrong, possibly silent."""
        cfg, rng = self.cfg, self.op_rng
        if rng.random() < cfg.op_no_response:
            return None
        delay = cfg.op_delay_median_s * float(np.exp(cfg.op_delay_sigma * rng.standard_normal()))
        truth = dict(msg.truth)
        if rng.random() < cfg.op_error:
            if truth['kind'] in ('survivor', 'nfz'):
                area = self.true.grid_size[0] * self.true.grid_resolution
                ang = rng.uniform(0, 2 * np.pi)
                d = rng.uniform(0.15, 0.3) * area       # confirms a wrong location
                truth['x'] = float(np.clip(truth['x'] + d * np.cos(ang), 0, area))
                truth['y'] = float(np.clip(truth['y'] + d * np.sin(ang), 0, area))
            else:
                truth = {'kind': 'none'}                # dismisses the report
        # A dismissal ('no change') is still an answer: it retracts provisional
        # restrictions. Only silence leaves them in place.
        return FieldMessage(msg.t + delay, '[operator confirmation] ' + msg.text,
                            truth, 'operator', {'operator': True})

    def _link_check(self, t):
        """Onboard lost-link handling for UAVs with no route to the GCS."""
        ids = [i for i in self.true_active if i in self.legs]
        if not ids:
            return
        pos = self._positions(t, ids)
        lost = self.net.snapshot(pos).disconnected_uavs()
        # Only UAVs holding station decide; ones in transit finish their leg first.
        lost = [k for k in lost if t >= self.legs[ids[k]].t1]
        if not lost:
            return
        action, t_ready = self.cfg.lost_link, t
        if action == 'rtl':
            goal = pos.copy()
            for k in lost:
                goal[k] = rtl_slot(self.true, k)
        elif action == 'repair':
            # Onboard belief = what the lost UAV knew at its last contact.
            stale = self.last_belief[ids[lost[0]]]
            scen = stale if stale.n_uavs == len(ids) else _with_n(stale, len(ids))
            t0 = time.perf_counter()
            goal = edge_repair(pos, lost, scen, ConnectivityPenalty(self.plan_net, scen))
            t_ready = t + (time.perf_counter() - t0) * self.cfg.edge_slowdown
        else:
            goal = pos
        for k in lost:
            uid = ids[k]
            # Onboard routing uses what the UAV knew at its last contact.
            leg = make_leg(pos[k], goal[k], t_ready, self.last_belief[uid], self._terrain.height,
                           self._limits)
            self._set_leg(uid, leg, t)
            self.dispatches.append({'t': t_ready, 'uav': uid, 'goal': np.asarray(goal[k]).tolist(),
                                    'waypoints': leg.wp.tolist(), 'depart': t_ready,
                                    'source': f'edge-{action}'})
        self.link_events.append({'t': t, 'lost': [ids[k] for k in lost], 'action': action,
                                 'decide_s': t_ready - t})

    def _handle(self, msg, oracle: bool = False) -> EventRecord:
        t = msg.t
        ids = [i for i in self.active if i in self.legs]
        current = self._positions(t, ids)
        score_before = float(compute_coverage_score(current, self._true_for(ids)))

        # 1) interpret (oracle if no interpreter)
        if self.interp is None or oracle:
            interp = Interpretation(update=msg.truth, valid=True,
                                    source='operator' if oracle else 'oracle')
        elif isinstance(self.interp, (LLMInterpreter, CrossCheckedInterpreter)):
            interp = self.interp.interpret(msg.text, active=self.active)
        else:
            interp = self.interp.interpret(msg.text)
        upd = interp.update if interp.valid else {'kind': 'none'}
        ok, _ = validate(upd, self.belief, self.active)
        if not ok:
            upd = {'kind': 'none'}
        reason_s = interp.latency_s
        if not oracle:
            upd, held = self._mitigate(upd, t)
            if held and not interp.source.endswith(':query'):
                interp.source += ':query'
        # A suspected restriction that neither channel could locate: the operator is
        # asked, and dispatches are held until the answer (or the timeout).
        self._suspect = bool(not oracle and interp.source.endswith(':query')
                             and interp.restrictive_hint
                             and not any(u.get('kind') in RESTRICTIVE
                                         for u in [upd] + list(upd.get('also', []))))
        if self._suspect:
            # Registered before this message's own decision, so that a performance-only
            # update it carries (e.g. a no-fly notice read as weather) is held as well.
            self._hold_seq += 1
            self._holds[self._hold_seq] = t + self.cfg.hold_timeout_s
        if oracle and 'hold_key' in msg.meta:
            self._holds.pop(msg.meta['hold_key'], None)

        # 2) belief update. An operator answer first retracts the provisional
        # restrictions that were applied while its message awaited confirmation.
        retract = msg.meta.get('retract') or []
        if oracle and retract:
            self.belief = copy.copy(self.belief)
            zones = list(self.belief.no_fly_zones)
            for z in retract:
                if tuple(z) in zones:
                    zones.remove(tuple(z))
            self.belief.no_fly_zones = zones
        self._provisional = [(u['x'], u['y'], u['radius']) for u in [upd] + upd.get('also', [])
                             if u.get('kind') == 'nfz'] if not oracle else []
        old_ids = list(ids)
        if upd['kind'] != 'none':
            self.belief, self.active = apply_update(self.belief, upd, self.active)
            for extra in upd.get('also', []):            # conservative union (safety.py)
                if validate(extra, self.belief, self.active)[0]:
                    self.belief, self.active = apply_update(self.belief, extra, self.active)
        if self.cfg.survivor_priority > 1.0 and upd['kind'] == 'survivor':
            # A reported survivor is a confirmed target: weight its area like a priority zone.
            self.belief = copy.copy(self.belief)
            self.belief.priority_zones = list(self.belief.priority_zones) + [
                (float(upd['x']), float(upd['y']), float(upd['radius']), float(self.cfg.survivor_priority))]
        if self.cfg.fault_keepout and upd['kind'] == 'uav_fault' and upd.get('uav') in self._fault_pos:
            # A faulted UAV stays airborne until the harness has returned it to its pad (it may
            # hover in place waiting for a return slot); keep every other UAV and transit clear of
            # its position at the fault with a keep-out cylinder of the planning separation radius.
            # (Its leg is removed by the world event before this message is handled, so the
            # position is recorded there.)
            q = self._fault_pos[upd['uav']]
            r_ko = max(getattr(self.belief, 'min_separation_m', 0.0), 10.0)
            self.belief = copy.copy(self.belief)
            self.belief.no_fly_zones = list(self.belief.no_fly_zones) + [(float(q[0]), float(q[1]), float(r_ko))]
            self.keepouts.append({'t': float(msg.t), 'uav': upd['uav'], 'x': float(q[0]), 'y': float(q[1]),
                                  'radius': float(r_ko)})
        ids = [i for i in self.active if i in self.legs]
        prev = np.array([current[old_ids.index(i)] for i in ids]) if ids else current
        # Incumbent plan = where the UAVs are heading (goals of their current legs).
        goals = np.array([self.legs[i].b for i in ids]) if ids else current
        exit_rec = None
        if self.cfg.immediate_exit and len(ids) and upd['kind'] != 'none':
            # Immediate exit: a UAV inside a newly known zone does not wait for the replan; it
            # takes the shortest verified escape at once (no solve time, only the dispatch lead).
            scen_x = self._belief_for(ids)
            t_x = t + reason_s + DISPATCH_LEAD_S
            start_x = self._positions(t_x, ids)
            inside = in_known_zone(start_x, scen_x)
            if inside.any():
                for cand in evacuation_plans(start_x, goals, scen_x):
                    vx = verify(cand, scen_x, current=start_x, network=self.plan_net, **self._vkw(),
                                allow_disconnected=True, scope=self.cfg.verifier_scope)
                    if vx.accepted:
                        self._dispatch(t + reason_s, t_x, ids, cand, vx, start_x, scen_x)
                        self._exit_until = t_x + float(vx.transit_time_s)
                        goals = np.array(cand)
                        exit_rec = {'t': float(t), 'uavs': [ids[k] for k in np.flatnonzero(inside)],
                                    't_dep': float(t_x), 'done_t': float(self._exit_until)}
                        self.exits.append(exit_rec)
                        break

        # 3) decide
        snap = self.net.snapshot(prev) if (self.net is not None and len(ids)) else None
        disconnected = snap.disconnected_uavs() if snap is not None else []
        state = {'positions': prev, 'weather': self.belief.weather,
                 'disconnected': [ids[k] for k in disconnected]}
        call = self.policy.decide(upd, state) if upd['kind'] != 'none' or \
            isinstance(self.policy, StaticPolicy) else ToolCall(tier='none')
        reason_s += getattr(self.policy, 'last_latency_s', 0.0)

        solve_s, verdict_d, delivered, comm_s, eff = 0.0, {}, 0, 0.0, 0.0
        true_violation = 0.0
        verify_s = 0.0
        after = score_before
        self._holds = {k: u for k, u in self._holds.items() if u > t}
        if (self._holds and call.tier != 'none' and len(ids)
                and bool(check_constraints(goals, self._belief_for(ids))[0])):
            # Dispatch hold (see MissionConfig.hold_timeout_s): the plan being flown is
            # still admissible, so keep it until the suspected restriction is resolved.
            call = ToolCall(tier='none')
            verdict_d = {'accepted': False, 'reasons': ['held: restriction query pending'],
                         'held': True, 'transit_s': 0.0}
        if call.tier != 'none' and len(ids):
            scen = self._belief_for(ids)
            if call.mode == 'llm':
                planned = self.policy.plan(scen, prev)
                solve_s = self.policy.last_latency_s
                res = _Planned(planned if planned is not None else prev)
            else:
                res, solve_s = self._solve(scen, call, goals)
            # The plan is verified from where the UAVs will be at the common departure
            # epoch (they keep flying their current verified legs until then).
            t_dep = max(t + reason_s + solve_s + DISPATCH_LEAD_S, self._exit_until)
            start = self._positions(t_dep, ids)
            tv = time.perf_counter()
            v = verify(res.positions, scen, current=start, network=self.plan_net, **self._vkw(),
                       allow_disconnected=bool(disconnected), scope=self.cfg.verifier_scope)
            verify_s = time.perf_counter() - tv
            retried = False
            if (not v.accepted and call.mode != 'llm' and self.cfg.deconflict_retry
                    and any('deconflict' in r for r in v.reasons)):
                # Verifier-guided retry: same tool, new goals kept clear of the
                # other UAVs' current positions (the usual cause of an
                # unschedulable swap), then verify again.
                res2, s2 = self._solve(scen, call, goals, clear_of=prev)
                solve_s += s2
                t_dep2 = max(t + reason_s + solve_s + DISPATCH_LEAD_S, self._exit_until)
                start2 = self._positions(t_dep2, ids)
                v2 = verify(res2.positions, scen, current=start2, network=self.plan_net, **self._vkw(),
                            allow_disconnected=bool(disconnected),
                            scope=self.cfg.verifier_scope)
                retried = True
                if v2.accepted:
                    res, v, t_dep, start = res2, v2, t_dep2, start2
                else:
                    t_dep, start = t_dep2, start2
            evacuated = False
            if not v.accepted and self.cfg.evacuate:
                # Verified fallback: if the plan being flown is now inadmissible because
                # of a known no-fly zone, keeping it is not safe; move the affected UAVs
                # out of the zone instead (still verified before dispatch).
                for cand in evacuation_plans(start, goals, scen):
                    ve = verify(cand, scen, current=start, network=self.plan_net, **self._vkw(),
                                allow_disconnected=True, scope=self.cfg.verifier_scope)
                    if ve.accepted:
                        res, v, evacuated = _Planned(cand), ve, True
                        break
            verdict_d = {'accepted': v.accepted, 'reasons': v.reasons,
                         'transit_s': v.transit_time_s, 'retried': retried,
                         'evacuated': evacuated, 'layered': bool(getattr(v, 'layered', False)),
                         'immediate_exit': exit_rec}
            # Do no harm: keep a still-admissible incumbent unless the new plan is better
            # under the updated belief.
            inc_ok = bool(check_constraints(goals, scen)[0])
            if v.accepted and inc_ok and not evacuated:
                inc_score = float(compute_coverage_score(goals, scen))
                new_score = float(compute_coverage_score(res.positions, scen))
                if new_score <= inc_score * (1.0 + self.cfg.improve_margin):
                    v.accepted = False
                    verdict_d = {'accepted': False, 'reasons': ['no improvement over incumbent'],
                                 'kept_incumbent': True, 'transit_s': 0.0}
            if v.accepted:
                t_ready = t + reason_s + solve_s
                delivered, comm_s = self._dispatch(t_ready, t_dep, ids, res.positions, v, start,
                                                   scen)
                eff = t_dep - t                   # plan takes effect at the departure epoch
                truth_s = self._true_for(ids)
                after = float(compute_coverage_score(res.positions, truth_s))
                if len(self.true_active) == len(ids):
                    true_violation = float(check_constraints(res.positions, truth_s)[1])

        return EventRecord(
            t=t, text=msg.text, family=msg.family, truth=msg.truth, interp=interp.update,
            interp_source=interp.source, interp_error=update_error(interp.update, msg.truth), call=call.__dict__,
            reason_s=reason_s, solve_s=solve_s, verdict=verdict_d, delivered=delivered,
            comm_s_mean=comm_s, effective_s=eff, score_before=score_before,
            score_after_plan=after, disconnected=state['disconnected'],
            true_violation=true_violation, sent_t=float(msg.meta.get('sent_t', t)),
            verify_s=verify_s)

    def _inflate(self, s):
        """Planning copy with every no-fly zone widened by the largest footprint radius (footprint keep-out)."""
        if not self.cfg.footprint_keepout or not s.no_fly_zones:
            return s
        from ..sensor_model import altitude_bounds, HALF_ANGLE_RAD
        r_fp = altitude_bounds(s)[1] * float(np.tan(HALF_ANGLE_RAD))
        s = copy.copy(s)
        s.no_fly_zones = [(float(x), float(y), float(r) + r_fp) for x, y, r in s.no_fly_zones]
        return s

    def _belief_for(self, ids):
        s = self.belief
        if s.n_uavs != len(ids):
            s = _with_n(s, len(ids))
        return self._inflate(s)

    def _true_for(self, ids):
        s = self.true
        return s if s.n_uavs == len(ids) else _with_n(s, len(ids))

    def _integrate(self):
        """(J, fraction of UAV-time without a GCS route); trapezoid over score_dt_s."""
        cfg = self.cfg
        ts = np.arange(0.0, cfg.horizon_s + 1e-9, cfg.score_dt_s)
        change_t = [c[0] for c in self.timeline]
        caches = {}
        vals, disc, total = [], 0, 0
        viol_uav_s, uav_s = 0.0, 0.0
        sep_pair_s, pair_s, min_sep = 0.0, 0.0, np.inf
        d_sep = 10.0                               # physical separation minimum (m)
        for t in ts:
            k = int(np.searchsorted(change_t, t, side='right')) - 1
            scen, alive = self.timeline[k][1], self.timeline[k][2]
            ids = [i for i in alive if i in self.history]
            if not ids:
                vals.append(0.0)
                continue
            if k not in caches:
                caches[k] = precompute_scenario(scen)
            pos = self._positions_at(t, ids)
            vals.append(float(compute_coverage_score(pos, scen, cache=caches[k])))
            # UAV-time inside a true no-fly zone (the safety-relevant violation)
            if scen.no_fly_zones:
                nfz = np.asarray(scen.no_fly_zones, float).reshape(-1, 3)
                inside = (np.hypot(pos[:, None, 0] - nfz[None, :, 0],
                                   pos[:, None, 1] - nfz[None, :, 1]) < nfz[None, :, 2]).any(1)
                viol_uav_s += float(inside.sum()) * cfg.score_dt_s
            uav_s += len(ids) * cfg.score_dt_s
            # In-flight separation (3-D, absolute altitude), from the staging points on
            # (take-off from the pads themselves is measured in SITL).
            if len(ids) > 1:
                q = pos.copy()                     # absolute altitude, as the verifier checks
                q[:, 2] += self._terrain.height(q[:, 0], q[:, 1])
                dd = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1)
                iu = np.triu_indices(len(q), 1)
                min_sep = min(min_sep, float(dd[iu].min()))
                sep_pair_s += float((dd[iu] < d_sep).sum()) * cfg.score_dt_s
                pair_s += len(iu[0]) * cfg.score_dt_s
            if self.net is not None and int(t) % 30 == 0:
                disc += len(self.net.snapshot(pos).disconnected_uavs())
                total += len(ids)
        trapezoid = getattr(np, "trapezoid", None) or np.trapz
        self.nfz_violation_fraction = viol_uav_s / uav_s if uav_s else 0.0
        self.sep_violation_fraction = sep_pair_s / pair_s if pair_s else 0.0
        self.min_separation = min_sep
        return float(trapezoid(vals, ts)), (disc / total if total else 0.0)


def _with_clearance(base, starts, clearance):
    """Penalty: goal of UAV i within ``clearance`` of the start of another UAV j."""
    starts = np.asarray(starts, float)

    def pen(pos):
        p = np.asarray(pos, float).reshape(-1, 3)
        d = np.linalg.norm(p[:, None, :] - starts[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        extra = float(np.maximum(clearance - d, 0.0).sum()) / clearance
        return extra + (base(pos) if base is not None else 0.0)
    return pen


@dataclass
class _Planned:
    positions: np.ndarray


def _with_n(scenario, n):
    import copy
    s = copy.copy(scenario)
    s.n_uavs = n
    return s
