"""Opportunity timing and spatial residual wall value, from legal inputs only.

The field is separate from occupancy. Circles ignore intervening walls. The
outermost coarse cells approximate half-price arena walls; no truth mask is
used. All values are predicted pixel area, not official scoring values.
"""
from collections import Counter, deque
import math

import cv2
import numpy as np

from swarm_rescue.solutions.components.frontier_planner import GridSnapshot


def measured_bomb_sites(obs, events):
    sites = [tuple(map(float, event[3])) for event in events]
    if obs.position is not None and obs.heading is not None:
        for obj in obs.semantic or ():
            if (obj.entity_type.name == 'BOMB' and math.isfinite(obj.angle)
                    and math.isfinite(obj.distance) and obj.distance >= 0):
                angle = obs.heading + obj.angle
                sites.append(tuple(obs.position + obj.distance * np.array([math.cos(angle), math.sin(angle)])))
    return tuple(p for p in sites if len(p) == 2 and all(map(math.isfinite, p)))


class ResidualWallValue:
    """Bounded-rate convolution, constant-time value queries, per-cell union.

    A known bomb fully discounts cells inside R-12 and tapers to zero discount
    at R+12, accounting approximately for GPS and physical displacement. New
    opportunities use R-8 to avoid relying on the extreme circle boundary.
    Duplicate records and opposite sides of the same wall share the same mask.
    """
    def __init__(self):
        self.snapshot = None
        self.total = self.remaining = self.covered = None
        self.last_refresh = -10000
        self.signature = None
        self.radius = 0
        self.scale = 1.
        self.counts = Counter()

    def refresh(self, grid, obs, events, now):
        signature = tuple(sorted((e[0], e[1], e[2], tuple(e[3])) for e in events))
        if self.snapshot is not None and now-self.last_refresh < 18 and signature == self.signature:
            return
        self.last_refresh, self.signature = now, signature
        self.snapshot = GridSnapshot.from_grid(grid)
        self.radius = int(round(.12 * min(grid.width, grid.height)))
        res = self.snapshot.resolution
        self.scale = max(128., 2*self.radius*res)
        rr, cc = np.indices(grid.state.shape)
        areas = (np.minimum(res, grid.height-rr*res) * np.minimum(res, grid.width-cc*res)).astype(np.float32)
        edge = (rr == 0) | (cc == 0) | (rr == grid.rows-1) | (cc == grid.cols-1)
        weights = areas * np.where(edge, .5, 1.).astype(np.float32) * (grid.state == 2)
        self.covered = np.zeros_like(weights)
        for bx, by in measured_bomb_sites(obs, events):
            distance = np.hypot(grid.cx-bx, grid.cy-by)
            discount = np.clip((self.radius+12-distance)/24., 0., 1.)
            np.maximum(self.covered, discount, out=self.covered)
        n = int(math.ceil(self.radius/res))
        yy, xx = np.mgrid[-n:n+1, -n:n+1]
        kernel = (((xx*res)**2 + (yy*res)**2) <= max(res, self.radius-8)**2).astype(np.float32)
        self.total = np.maximum(0., cv2.filter2D(weights, -1, kernel, borderType=cv2.BORDER_CONSTANT))
        self.remaining = np.maximum(0., cv2.filter2D(weights*(1-self.covered), -1, kernel,
                                                  borderType=cv2.BORDER_CONSTANT))
        self.counts['refreshes'] += 1
        self.counts['bomb_refreshes'] += int(bool(signature))

    def value(self, position):
        if self.snapshot is None:
            return 0.
        cell = self.snapshot.cell(position)
        return 0. if cell is None else float(self.remaining[cell])

    def values(self, position):
        cell = None if self.snapshot is None else self.snapshot.cell(position)
        if cell is None:
            return dict(total=0., remaining=0., discounted=0.)
        total, remaining = float(self.total[cell]), float(self.remaining[cell])
        return dict(total=total, remaining=remaining, discounted=max(0., total-remaining))


class OpportunityTiming:
    """Accept good local opportunities; history and stock control patience."""
    def __init__(self):
        self.history = deque(maxlen=64)
        self.last_sample = -10000
        self.last_drop = -10000
        self.initial_inventory = None
        self.counts = Counter()
        self.last = {}

    def threshold(self, now, inventory, remaining_steps, scale, opportunity):
        if self.initial_inventory is None:
            self.initial_inventory = inventory
        if now-self.last_sample >= 24:
            self.history.append(max(0., float(opportunity)))
            self.last_sample = now
        elif now == self.last_sample and self.history:
            self.history[-1] = max(self.history[-1], float(opportunity))
        historical = float(np.quantile(self.history, .7)) if self.history else 0.
        good = min(1.2*scale, max(.55*scale, .78*historical))
        per_bomb = max(0., remaining_steps)/max(1, inventory)
        patience = float(np.clip((per_bomb-70)/180., 0., 1.))
        threshold = good*patience
        # Keep stock during the initial spread, unless a nearly saturated
        # single-wall opportunity already justifies another bomb.
        if inventory < self.initial_inventory and now < 300 and per_bomb > 140:
            threshold = max(threshold, .95*scale)
        reserve = per_bomb <= 140
        self.last = dict(step=int(now), threshold=threshold, historical=historical,
                         remaining_steps=float(remaining_steps), inventory=int(inventory),
                         reserve=reserve, scale=scale)
        return threshold, reserve

    def decide(self, now, inventory, remaining_steps, scale, current, nearby, safety):
        threshold, reserve = self.threshold(now, inventory, remaining_steps, scale, max(current, nearby))
        reason = 'wait'
        if inventory <= 0:
            reason = 'empty'
        elif not safety:
            reason = 'physical_margin'
        elif now < 96 and not reserve:
            reason = 'initial_spread'
        elif now-self.last_drop < (24 if reserve else 96):
            reason = 'separate_opportunities'
        elif current >= threshold and (reserve or current >= .82*nearby):
            reason = 'budget_release' if reserve else 'good_opportunity'
        accepted = reason in ('budget_release', 'good_opportunity')
        self.counts[reason] += 1
        self.last.update(reason=reason, accepted=accepted, current=float(current), nearby=float(nearby))
        return accepted


def release_safe(obs, sites, health):
    """Measured safety margins, distinct from official inventory/grasp/24px rules.

    18px lidar and 36px measured bomb spacing permit close passes with noise
    margin. Low health restores 32px wall clearance. No AlongRoute/P2 gate.
    """
    if any(getattr(obs, name) is None for name in ('position', 'heading', 'velocity', 'lidar')):
        return False
    if not np.isfinite(obs.position).all() or not np.isfinite(obs.velocity).all():
        return False
    valid = np.isfinite(obs.lidar) & (obs.lidar > 0)
    return bool(len(obs.lidar) > 0 and np.count_nonzero(valid) >= .6*len(obs.lidar)
                and np.min(obs.lidar[valid]) >= (18. if health >= 25 else 32.)
                and np.linalg.norm(obs.velocity) <= 3.5
                and all(math.dist(obs.position, p) >= 36. for p in sites))
