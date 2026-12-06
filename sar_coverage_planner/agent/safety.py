#!/usr/bin/env python3
"""
Safety layer for the LLM interpreter (runtime assurance, dissimilar redundancy).

Design argument (CONTRACT A12):
  1. Restrictive-only action space. The update schema can add a search target,
     add a no-fly zone, remove a UAV from the plan, or change the weather model.
     It cannot delete or relax a constraint, change altitude/energy limits, or
     command a UAV. Whatever the LLM outputs, the set of admissible deployments
     can only shrink (or the objective change) - never expand.
  2. Dissimilar redundancy. A rule-based interpreter reads every message too.
     ``CrossCheckedInterpreter`` compares the two channels:
       agree          -> use the update;
       disagree       -> restrictive updates (nfz, uav_fault) from either channel
                         are applied immediately if plausible in size (else the
                         operator is asked); a restriction reported by only one
                         channel is also confirmed by the operator; performance-
                         only updates (survivor, weather) are taken from the LLM
                         when the rule channel abstains; real conflicts go to the
                         operator (human-on-the-loop), whose answer arrives
                         after ``operator_delay_s``.
       trip-wire      -> if the text uses airspace-restriction vocabulary but no
                         channel reports a restriction, the operator is asked.
  3. Every resulting plan still passes the deterministic verifier before
     dispatch (verifier.py), so a wrong-but-valid interpretation can cost
     search efficiency, never safety.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .interpreters import Interpretation

RESTRICTIVE = ('nfz', 'uav_fault')
MAX_NFZ_RADIUS_FRAC = 0.15      # larger restrictions need operator confirmation (anti-DoS)
MAX_SURVIVOR_RADIUS_FRAC = 0.25


def plausible(update: Dict, area_m: float) -> bool:
    """Size plausibility gate: an injected 'no-fly zone over everything' would
    otherwise be applied immediately as a restrictive update (denial of service)."""
    k = update.get('kind')
    if k == 'nfz':
        return update['radius'] <= MAX_NFZ_RADIUS_FRAC * area_m
    if k == 'survivor':
        return update['radius'] <= MAX_SURVIVOR_RADIUS_FRAC * area_m
    return True


def updates_agree(a: Dict, b: Dict, pos_tol_m: float, radius_tol: float = 0.5) -> bool:
    """Whether two structured updates describe the same change."""
    if a.get('kind') != b.get('kind'):
        return False
    k = a['kind']
    if k in ('survivor', 'nfz'):
        close = np.hypot(a['x'] - b['x'], a['y'] - b['y']) <= pos_tol_m
        r_ok = abs(a['radius'] - b['radius']) <= radius_tol * max(a['radius'], b['radius'])
        return bool(close and r_ok)
    if k == 'weather':
        return a.get('condition') == b.get('condition')
    if k == 'uav_fault':
        return a.get('uav') == b.get('uav') and a.get('action') == b.get('action')
    return True


def nfz_envelope(a: Dict, b: Dict) -> Dict:
    """Smallest no-fly zone centred on a's centre that contains both zones a and b:
    when the channels agree within tolerance, neither reading is trusted alone."""
    d = float(np.hypot(a['x'] - b['x'], a['y'] - b['y']))
    return dict(a, radius=max(float(a['radius']), d + float(b['radius'])))


@dataclass
class CrossCheck:
    agreed: bool
    llm: Dict
    rules: Dict
    applied: List[Dict] = field(default_factory=list)
    operator_query: bool = False


class CrossCheckedInterpreter:
    """LLM interpreter guarded by a dissimilar rule channel.

    ``interpret`` returns the Interpretation to apply *now*; if the channels
    disagree on a non-restrictive update it also records a pending operator
    query (``self.pending``) that the mission loop resolves after the
    operator delay with the ground-truth update (simulated operator).
    """

    def __init__(self, llm, rules, pos_tol_m: float, operator_delay_s: float = 60.0,
                 area_m: Optional[float] = None, confirm_single: bool = True,
                 tripwire: bool = True):
        self.llm, self.rules = llm, rules
        # The two rules added in design v2 (switchable for the paired ablation).
        self.confirm_single = confirm_single
        self.tripwire = tripwire
        s = getattr(rules, 's', None)
        self.area = area_m or (s.grid_size[0] * s.grid_resolution if s is not None else 1e9)
        self.pos_tol = pos_tol_m
        self.operator_delay_s = operator_delay_s
        self.name = f'{getattr(llm, "name", "llm")}+xcheck'
        self.log: List[CrossCheck] = []

    def interpret(self, text: str, active: Optional[List[int]] = None) -> Interpretation:
        a = self.llm.interpret(text, active=active)
        b = self.rules.interpret(text)
        ua = a.update if a.valid else {'kind': 'none'}
        ub = b.update if b.valid else {'kind': 'none'}
        latency = a.latency_s + b.latency_s
        hint = getattr(b, 'restrictive_hint', False) and self.tripwire
        if updates_agree(ua, ub, self.pos_tol) and plausible(ua, self.area) and not (
                hint and ua.get('kind') not in RESTRICTIVE):
            if ua.get('kind') == 'nfz' and ub.get('kind') == 'nfz':
                ua = nfz_envelope(ua, ub)          # cover both channels' zones
            self.log.append(CrossCheck(True, ua, ub, [ua]))
            return Interpretation(update=ua, valid=True, latency_s=latency,
                                  prompt_tokens=a.prompt_tokens,
                                  completion_tokens=a.completion_tokens,
                                  attempts=a.attempts, source=self.name + ':agree')
        # Disagreement.
        # Safety-relevant (restrictive) updates: apply any plausible one from either
        # channel now; implausible ones go to the operator.
        restrictive = [u for u in (ua, ub) if u.get('kind') in RESTRICTIVE]
        applied = [u for u in restrictive if plausible(u, self.area)]
        if restrictive:
            # Conservative union: every plausible restriction from either channel,
            # applied now; a restriction reported by only one channel is also sent
            # to the operator for confirmation (its location may be wrong).
            chosen = dict(applied[0], also=applied[1:]) if applied else {'kind': 'none'}
            other = [u for u in (ua, ub) if u not in applied and u.get('kind') != 'none']
            single = len(restrictive) == 1 and self.confirm_single
            query = (len(applied) < len(restrictive) or bool(other) or len(applied) > 1
                     or single)
            tag = ':query' if query else ':restrict'
        # Performance-only updates (survivor, weather): trust the LLM when the rule
        # channel abstains; a real conflict, or a rule report the LLM rejects,
        # goes to the operator.
        elif ub.get('kind') == 'none' and plausible(ua, self.area) and not hint:
            chosen, query, tag = ua, False, ':llm'
        elif ub.get('kind') == 'none' and hint:
            # Trip-wire: the text looks like an airspace restriction but the LLM
            # did not report one -> apply its (performance-only) update and ask.
            chosen = ua if plausible(ua, self.area) else {'kind': 'none'}
            query, tag = True, ':query'
        else:
            chosen, query, tag = {'kind': 'none'}, True, ':query'
        self.log.append(CrossCheck(False, ua, ub, [chosen], operator_query=query))
        return Interpretation(update=chosen, valid=True, latency_s=latency,
                              prompt_tokens=a.prompt_tokens,
                              completion_tokens=a.completion_tokens, attempts=a.attempts,
                              source=self.name + tag, errors=['channels disagree'],
                              restrictive_hint=hint)

    @property
    def operator_queries(self) -> int:
        return sum(c.operator_query for c in self.log)

    @property
    def agreement_rate(self) -> float:
        return float(np.mean([c.agreed for c in self.log])) if self.log else float('nan')
