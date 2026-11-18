"""V9: local exp001 evidence over the authoritative v8 four-state map.

Adapted from mapping-ray-update/1d1f300 (exp001 only). Probabilities are never
transmitted or added across peers. Classification, clocks, semantic protection
and radio tiles remain FourStateMapping's responsibility.
"""
from collections import Counter, deque
import math
import numpy as np

from swarm_rescue.solutions.components.four_state_mapping import (
    FourStateMapping, UNKNOWN, FREE, WALL, NON_WALL_OBSTACLE,
)

LOG_ODDS_MIN, LOG_ODDS_MAX = -4.0, 4.0
WALL_EVIDENCE, FREE_EVIDENCE = 0.90, -0.35
WALL_THRESHOLD, FREE_THRESHOLD = 1.25, -0.80


class ProbabilityMapping(FourStateMapping):
    # Repeated stationary observations are useful but not independent at the
    # mapping cadence (3 steps). Limit their rate; motion of one coarse cell or
    # a meaningful turn permits another sample, always at most once per step.
    REPEAT_STEPS = 12
    VIEW_ANGLE = 0.15

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_odds = np.zeros_like(self.state, dtype=np.float32)
        self.evidence_step = np.full_like(self.stamp, -10000)
        self.evidence_x = np.zeros_like(self.log_odds)
        self.evidence_y = np.zeros_like(self.log_odds)
        self.evidence_heading = np.zeros_like(self.log_odds)
        self.probability_counts = Counter()
        self.evidence_traces = {}
        self._observation_view = None
        self._current_speed = 0.0  # 新增：记录当前步的速度

    def observe(self, position, heading, lidar, angles, semantic, now, source, known_bombs=()):
        valid = (position is not None and heading is not None and lidar is not None
                 and np.isfinite(position).all() and math.isfinite(heading))

        if valid:
            # Diagnostic only: displacement per physics step (px/timestep, the
            # same unit measured_velocity() returns). observe() runs at the
            # mapping cadence, so divide by that period, not by wall time.
            if getattr(self, '_last_pos', None) is not None:
                displacement = float(np.linalg.norm(np.asarray(position) - self._last_pos))
                self._current_speed = displacement / max(1, int(self.p.mapping_period))
            self._last_pos = np.asarray(position)

        self._observation_view = (np.asarray(position), heading) if valid else None
        try:
            # Reuse ray projection, per-scan cell deduplication, semantic masks
            # and explicit non-wall corrections, without copying ray geometry.
            return super().observe(position, heading, lidar, angles, semantic, now, source, known_bombs)
        finally:
            self._observation_view = None

    def _apply(self, flat, values, stamps, sources, now, local=False, semantic=None):
        if local and semantic is None and self._observation_view is not None:
            position, heading = self._observation_view
            return self.accumulate(flat, values, position, heading, now, self.identifier)
        # Incoming classification and explicit semantic updates do not create
        # independent local probability evidence. Reset obsolete local odds
        # only when an accepted external update changes state/semantic epoch.
        flat = np.asarray(flat, dtype=int)
        old = self.state.ravel()[flat].copy()
        proof = self.semantic_stamp.ravel()[flat].copy()
        gained = super()._apply(flat, values, stamps, sources, now, local=local, semantic=semantic)
        changed = (old != self.state.ravel()[flat]) | (proof != self.semantic_stamp.ravel()[flat])
        self.log_odds.ravel()[flat[changed]] = 0.
        self.probability_counts['external_evidence_resets'] += int(np.count_nonzero(changed))
        return gained

    def accumulate(self, flat, values, position, heading, now, source):
        """One bounded local observation; commits only through four-state LWW."""
        flat = np.asarray(flat, dtype=int)
        values = np.asarray(values, dtype=np.uint8)
        if not len(flat):
            return 0
        unique, inverse = np.unique(flat, return_inverse=True)
        raw = np.zeros(len(unique), dtype=np.uint8)
        np.maximum.at(raw, inverse, values)  # same-scan WALL takes precedence
        self.probability_counts['duplicate_cells'] += len(flat) - len(unique)
        old = self.state.ravel()[unique]
        usable = ((raw == FREE) | (raw == WALL)) & (old != NON_WALL_OBSTACLE)
        self.probability_counts['nonwall_samples_excluded'] += int(np.count_nonzero(old == NON_WALL_OBSTACLE))
        flat, raw = unique[usable], raw[usable]
        if not len(flat):
            return 0
        last = self.evidence_step.ravel()[flat]
        x, y = position
        moved = ((x - self.evidence_x.ravel()[flat]) ** 2
                 + (y - self.evidence_y.ravel()[flat]) ** 2 >= self.p.resolution ** 2)
        turn = np.abs((heading - self.evidence_heading.ravel()[flat] + math.pi) % (2 * math.pi) - math.pi)
        accept = (now > last) & ((now - last >= self.REPEAT_STEPS) | moved | (turn >= self.VIEW_ANGLE))
        self.probability_counts['correlated_samples_skipped'] += int(np.count_nonzero(~accept))
        flat, raw = flat[accept], raw[accept]
        if not len(flat):
            return 0
        old = self.state.ravel()[flat].copy()
        before = self.log_odds.ravel()[flat].copy()
        odds = np.clip(before + np.where(raw == WALL, WALL_EVIDENCE, FREE_EVIDENCE), LOG_ODDS_MIN, LOG_ODDS_MAX)
        self.log_odds.ravel()[flat] = odds
        self.evidence_step.ravel()[flat] = now
        self.evidence_x.ravel()[flat] = x
        self.evidence_y.ravel()[flat] = y
        self.evidence_heading.ravel()[flat] = heading
        self.probability_counts['accepted_samples'] += len(flat)
        # Classification stays on the fixed thresholds until a speed-dependent
        # variant is shown to beat it on fixed-input replays; see
        # UNADOPTED_ALGORITHMS.md for why a computed-but-unused gate is worse
        # than none at all.
        confirmed = (odds >= WALL_THRESHOLD) | (odds <= FREE_THRESHOLD)
        predicted = np.where(odds >= WALL_THRESHOLD, WALL, FREE).astype(np.uint8)
        commit = flat[confirmed]
        gained = super()._apply(commit, predicted[confirmed],
            np.full(len(commit), now, np.int32), np.full(len(commit), source, np.int16), now, local=True)
        after = self.state.ravel()[flat]
        self.probability_counts['known_promotions'] += int(np.count_nonzero((old == UNKNOWN) & (after != UNKNOWN)))
        self.probability_counts['wall_to_free'] += int(np.count_nonzero((old == WALL) & (after == FREE)))
        self.probability_counts['free_to_wall'] += int(np.count_nonzero((old == FREE) & (after == WALL)))
        # A few local cell series explain actual evidence; bounded, no truth or
        # full observation stream. Reserve slots for observed WALL corrections.
        for mask, limit in [((raw == WALL), 3), ((old == WALL) & (after == FREE), 6), ((raw == FREE), 1)]:
            if len(self.evidence_traces) >= limit:
                continue
            for cell in flat[mask]:
                self.evidence_traces.setdefault(int(cell), deque(maxlen=128))
                if len(self.evidence_traces) >= limit:
                    break
        for cell, trace in self.evidence_traces.items():
            index = np.searchsorted(flat, cell)
            if index < len(flat) and flat[index] == cell and (before[index] != odds[index] or old[index] != after[index]):
                trace.append(dict(step=int(now),raw=int(raw[index]),log_odds=float(odds[index]),
                    state=int(after[index]),position=[float(x),float(y)]))
        return gained

    def probability_diagnostics(self):
        return dict(counts=dict(self.probability_counts), repeat_steps=self.REPEAT_STEPS,
            viewpoint_distance=self.p.resolution, viewpoint_angle=self.VIEW_ANGLE,
            odds_bounds=[LOG_ODDS_MIN,LOG_ODDS_MAX], evidence=[FREE_EVIDENCE,WALL_EVIDENCE],
            thresholds=[FREE_THRESHOLD,WALL_THRESHOLD],
            traces=[dict(cell=list(divmod(cell,self.cols)),events=list(events))
                    for cell,events in self.evidence_traces.items()])
