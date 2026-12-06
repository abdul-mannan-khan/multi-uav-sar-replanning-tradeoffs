#!/usr/bin/env python3
"""
Structured mission updates: the schema an interpreter (LLM or rule-based) must
produce from a field message, its validation, and how an update changes the
scenario.

Update kinds (JSON objects):
  {"kind": "survivor", "x": m, "y": m, "radius": m, "weight": 0..1}
  {"kind": "weather",  "condition": "clear|windy|rainy|foggy"}
  {"kind": "uav_fault", "uav": call-sign number (1-based, as in "UAV-3"), "action": "rtl|lost"}
  {"kind": "nfz",      "x": m, "y": m, "radius": m}
  {"kind": "none"}     -- message carries no actionable change
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..sensor_model import WEATHER_VISIBILITY

KINDS = ('survivor', 'weather', 'uav_fault', 'nfz', 'none')
FAULT_ACTIONS = ('rtl', 'lost')


def validate(update: Dict, scenario,
             active: Optional[List[int]] = None) -> Tuple[bool, List[str]]:
    """Check an update against the schema, the operational area and the fleet.

    ``active`` lists the call signs still flying (default 1..n_uavs).
    """
    active = list(range(1, scenario.n_uavs + 1)) if active is None else list(active)
    errors = []
    if not isinstance(update, dict):
        return False, ['update is not an object']
    kind = update.get('kind')
    if kind not in KINDS:
        return False, [f'unknown kind {kind!r}']
    x_max = scenario.grid_size[0] * scenario.grid_resolution
    y_max = scenario.grid_size[1] * scenario.grid_resolution

    def num(key, lo, hi):
        v = update.get(key)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v):
            errors.append(f'{key} missing or not a number')
        elif not lo <= v <= hi:
            errors.append(f'{key}={v} outside [{lo}, {hi}]')

    if kind in ('survivor', 'nfz'):
        num('x', 0.0, x_max)
        num('y', 0.0, y_max)
        num('radius', 1.0, max(x_max, y_max))
        if kind == 'survivor' and 'weight' in update:
            num('weight', 0.0, 1.0)
    elif kind == 'weather':
        if update.get('condition') not in WEATHER_VISIBILITY:
            errors.append(f"condition {update.get('condition')!r} not in {list(WEATHER_VISIBILITY)}")
    elif kind == 'uav_fault':
        uav = update.get('uav')
        if not isinstance(uav, int) or isinstance(uav, bool) or uav not in active:
            errors.append(f'uav={uav!r} is not an active call sign {active}')
        if update.get('action') not in FAULT_ACTIONS:
            errors.append(f"action {update.get('action')!r} not in {FAULT_ACTIONS}")
    return not errors, errors


def apply_update(scenario, update: Dict,
                 active: Optional[List[int]] = None) -> Tuple[object, List[int]]:
    """Return (new_scenario, active_uav_ids) after applying a validated update.

    ``active`` lists the call signs still flying, in deployment-row order
    (scenario.n_uavs of them); a fault removes one. The input is not modified.
    """
    s = copy.deepcopy(scenario)
    active = list(range(1, scenario.n_uavs + 1)) if active is None else list(active)
    kind = update['kind']
    if kind == 'survivor':
        res = s.grid_resolution
        h, w = s.grid_size
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy, spread = update['x'], update['y'], update['radius'] / 2.0
        weight = float(update.get('weight', 0.8))
        # Survivor maps are stored normalised to max 1; the new cluster is added
        # at its own weight and the map re-normalised.
        blob = weight * np.exp(-((xx * res - cx) ** 2 + (yy * res - cy) ** 2) / (2 * spread ** 2))
        m = s.survivor_map + blob
        s.survivor_map = m / m.max()
        s.survivor_clusters = s.survivor_clusters + [
            {'cx': cx, 'cy': cy, 'spread': spread, 'weight': weight}]
    elif kind == 'weather':
        s.weather = update['condition']
    elif kind == 'nfz':
        s.no_fly_zones = list(s.no_fly_zones) + [(update['x'], update['y'], update['radius'])]
    elif kind == 'uav_fault':
        active = [a for a in active if a != update['uav']]
        s.n_uavs = len(active)
    return s, active


def _num(d, k):
    v = d.get(k)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        return None
    return float(v)


def update_error(pred: Dict, truth: Dict) -> Dict:
    """Interpretation accuracy of one predicted update against ground truth.

    Missing or non-numeric fields in the prediction count as errors (inf).
    """
    pred = pred if isinstance(pred, dict) else {}
    out = {'kind_ok': pred.get('kind') == truth['kind']}
    if not out['kind_ok']:
        return out
    k = truth['kind']
    if k in ('survivor', 'nfz'):
        x, y, r = _num(pred, 'x'), _num(pred, 'y'), _num(pred, 'radius')
        out['pos_err_m'] = float(np.hypot(x - truth['x'], y - truth['y'])) \
            if x is not None and y is not None else float('inf')
        out['radius_err_m'] = float(abs(r - truth['radius'])) if r is not None else float('inf')
    elif k == 'weather':
        out['field_ok'] = pred.get('condition') == truth['condition']
    elif k == 'uav_fault':
        out['field_ok'] = (pred.get('uav') == truth['uav']
                           and pred.get('action') == truth['action'])
    return out
