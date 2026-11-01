"""Private regional discovery potential, separate from deployable wall value.

Blocks are soft, overlapping preferences, never assignments or blast borders.
H1/H2 only propose where to explore. They cannot create map facts, deployment
gain, inventory reservations or transmitted walls.
"""
from collections import Counter, deque
import math
import cv2
import numpy as np

from swarm_rescue.solutions.components.fused_v5_navigation import SemanticCyclePlanner
from swarm_rescue.solutions.components.wall_review import ReviewNavigation


class RegionalPotential:
    CADENCE = 12  # H07 (local round 7): 24 -> 12; dose 24/12/6 = 335.33/337.51/336.22

    def __init__(self, field, hypotheses=True):
        self.field, self.hypotheses = field, hypotheses
        self.last = -10000
        self.last_unknown = None
        self.regions = []
        self.counts = Counter()
        self.events = deque(maxlen=48)

    def refresh(self, grid, obs, events, now):
        if now-self.last < self.CADENCE or self.field.remaining is None:
            return
        self.last = now
        self.last_unknown = float((grid.state == 0).mean())
        res, radius = grid.p.resolution, self.field.radius
        rr = max(2, round(radius/res))
        self.block = max(2, round(1.5*radius/res))
        state = grid.state
        potential = self.field.remaining.copy()
        if self.hypotheses:
            wall = (state == 2).astype(np.float32)
            n = 2*rr
            yy, xx = np.mgrid[-n:n+1, -n:n+1]
            disk = (xx*xx+yy*yy <= n*n).astype(np.float32)
            known = ((state != 0) & (state != 3) & ~grid.nonwall.mask).astype(np.float32)
            hits = cv2.filter2D(wall, -1, disk, borderType=cv2.BORDER_CONSTANT)
            count = cv2.filter2D(known, -1, disk, borderType=cv2.BORDER_CONSTANT)
            density = np.clip(1.5*hits/np.maximum(count, 8), 0, .85)
            interior = wall.copy()
            interior[:2, :] = interior[-2:, :] = 0
            interior[:, :2] = interior[:, -2:] = 0
            sides = np.zeros_like(state, np.uint8)
            for axis in (0, 1):
                for side in (-1, 1):
                    kernel = np.zeros((1, 2*n+1), np.float32)
                    kernel[0, :n] = int(side < 0)
                    kernel[0, n+1:] = int(side > 0)
                    if axis:
                        kernel = kernel.T
                    sides += cv2.filter2D(interior, -1, kernel, borderType=cv2.BORDER_CONSTANT) > .5
            closing = max(1, round(rr/4))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*closing+1,)*2)
            closed = cv2.morphologyEx(interior.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            flood = np.pad(closed, 1)
            cv2.floodFill(flood, None, (0, 0), 1)
            enclosed = np.maximum(np.where(sides == 4, .9, np.where(sides == 3, .55, 0)),
                                  .9*(flood[1:-1, 1:-1] == 0))
            # Observed FREE is counterevidence. No mass is inferred in FREE or
            # semantic obstacles, and both hypotheses share one residual union.
            q = (density+(1-density)*enclosed)*(state == 0)*(~grid.nonwall.mask)
            q *= 1-self.field.covered
            for record in self.field.ledger.blocking(now):
                x, y = record[4]
                q[(grid.cx-x)**2+(grid.cy-y)**2 <= radius*radius] = 0
            yy, xx = np.mgrid[-rr:rr+1, -rr:rr+1]
            blast = ((xx*res)**2+(yy*res)**2 <= max(res, radius-8)**2).astype(np.float32)
            expected = cv2.filter2D((q*res*res).astype(np.float32), -1, blast,
                                   borderType=cv2.BORDER_CONSTANT)
            potential += expected
            self.counts['hypothesis_updates'] += int(np.any(q > 0))
        b = self.block
        self.regions = []
        for r in range(0, grid.rows, b):
            for c in range(0, grid.cols, b):
                values = potential[r:r+b, c:c+b]
                valid = np.isin(state[r:r+b, c:c+b], [0, 1])
                peak = float(np.max(np.where(valid, values, 0)))
                self.regions.append((r//b, c//b, peak))
        self.counts['updates'] += 1

    def value(self, cell):
        br, bc = cell[0]//self.block, cell[1]//self.block
        neighbors = [(v, math.exp(-((r-br)**2+(c-bc)**2)/1.5))
                     for r, c, v in self.regions if abs(r-br) <= 1 and abs(c-bc) <= 1]
        return sum(v*w for v, w in neighbors)/max(1e-9, sum(w for _, w in neighbors))


class RegionalPlanner(ReviewNavigation, SemanticCyclePlanner):
    # Comparability envelope / boost cap for the regional re-rank. The
    # defaults are the long-standing values; wide variants override them.
    REG_ENVELOPE = 48.
    REG_BOOST = 40.

    def _rank_candidates(self, candidates, search, position, heading, now):
        ranked = super()._rank_candidates(candidates, search, position, heading, now)
        model = self.regional
        if self.inventory <= 0 or not ranked or not model.regions:
            return ranked
        select = lambda scores: max(scores, key=lambda c: (scores[c][0], -c[0], -c[1]))
        before = select(ranked)
        best_score = ranked[before][0]
        # Reuse the original opportunity planner's comparable-exploration
        # envelope. Regional predictions must not promote a substantially
        # worse exploration frontier or displace information delivery tasks.
        eligible = sorted(ranked, key=lambda c: (-ranked[c][0], c))[:16]
        for cell in eligible:
            score, anchor = ranked[cell]
            if score < best_score-self.REG_ENVELOPE:
                continue
            value = model.value(cell)
            ranked[cell] = (score+self.REG_BOOST*value/(self.field.scale+value), anchor)
        after = select(ranked)
        model.counts['rankings'] += 1
        model.counts['changed_goal'] += int(before != after)
        model.events.append(dict(step=now, original=before, selected=after,
                                 hypothesis=model.hypotheses))
        return ranked
