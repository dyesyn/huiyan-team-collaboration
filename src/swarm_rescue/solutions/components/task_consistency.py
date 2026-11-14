"""Shared completion tasks, spatial motion progress and eligible site history."""
from collections import deque
import math
import cv2
import numpy as np
from swarm_rescue.solutions.components.observed_finish import ObservedFinishPlanner, observed_finish_view
from swarm_rescue.solutions.components.frontier_planner import frontier_mask
from swarm_rescue.solutions.components.continuous_tracking import ContinuousExecutor
from swarm_rescue.solutions.components.opportunity_portfolio import PortfolioTiming


class ConsistentBoundaryPlanner(ObservedFinishPlanner):
    def frontier_candidates(self, grid):
        _, pending, obstacle = observed_finish_view(grid)
        support = pending.astype(np.uint8)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for _ in range(max(1, int(np.ceil(16. / grid.p.resolution)))):
            support = cv2.dilate(support, cross) * (~obstacle)
        raw = frontier_mask(grid.state)
        active = raw & support.astype(bool)
        self.counts['accepted_view_anchors_deprioritized'] += int((raw & ~active).sum())
        # The authoritative grid and strict debt remain intact. Tasks now
        # service the same pending unknowns as the existing finish contract.
        return active

    def needs_plan(self, grid, state, now):
        if self.path and math.dist(state[:2], self.path[-1]) < 24.:
            return now - self.last_plan >= 3
        if (self.anchor is not None and now - self.last_check >= 15
                and not self.frontier_candidates(grid)[self.anchor]):
            self.last_check = now
            return True
        return super().needs_plan(grid, state, now)


class SpatialProgressExecutor(ContinuousExecutor):
    def __init__(self, *args):
        super().__init__(*args)
        self.spatial_goal = None
        self.spatial_contact = None
        self.spatial_sequence = 0

    def command(self, state, path, now, key, **kwargs):
        goal = None if not path else np.asarray(path[-1], float)
        contact = bool(kwargs.get('contact', False))
        changed = (goal is None or self.spatial_goal is None or contact != self.spatial_contact
                   or np.linalg.norm(goal - self.spatial_goal) > 32.)
        if changed:
            self.spatial_sequence += 1
            self.spatial_goal = None if goal is None else goal.copy()
            self.spatial_contact = contact
        elif key != self.last.get('path_revision'):
            self.counts['path_revision_kept_motion_history'] += 1
        result = super().command(state, path, now, f'spatial:{self.spatial_sequence}', **kwargs)
        self.last['path_revision'] = key
        return result


class EligibleOpportunityTiming(PortfolioTiming):
    """Historical quality only from still-eligible original measured sites."""
    def __init__(self, allowed, position, coverage_token, revalue):
        super().__init__()
        self.allowed = allowed
        self.position = position
        self.coverage_token = coverage_token
        self.revalue = revalue
        self.site_history = deque(maxlen=64)
        self.site = None
        self.last_coverage = None

    def threshold(self, now, inventory, remaining_steps, scale, opportunity):
        token = self.coverage_token()
        changed = token != self.last_coverage
        keep = deque(maxlen=64)
        for stamp, point, value in self.site_history:
            if not self.allowed(point, now):
                self.counts['ineligible_history_removed'] += 1
                continue
            if changed:
                value = min(value, max(0., float(self.revalue(point, now))))
            if value > 0:keep.append((stamp, point, value))
        self.site_history = keep
        self.last_coverage = token
        point = self.position() if self.site is None else self.site
        if point is not None and opportunity > 0 and self.allowed(point, now):
            entry = (now, tuple(map(float, point)), float(opportunity))
            if now - self.last_sample >= 24 or not self.site_history:
                self.site_history.append(entry)
                self.last_sample = now
            elif now == self.last_sample and opportunity > self.site_history[-1][2]:
                self.site_history[-1] = entry
        self.history.clear()
        self.history.extend(q[2] for q in self.site_history)
        sampled = self.last_sample
        # Use the native stock/time/quality formula without its anonymous
        # sample append; the site ledger above owns all sample provenance.
        self.last_sample = now
        try:
            return super().threshold(now, inventory, remaining_steps, scale, 0.)
        finally:
            self.last_sample = sampled
