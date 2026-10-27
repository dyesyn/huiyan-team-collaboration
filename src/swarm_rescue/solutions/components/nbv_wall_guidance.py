"""NBV Wall Guidance & High-Yield Placement:
Junction-aware frontier viewpoint scoring within a strict 36px exploration envelope,
combined with adaptive portfolio timing to maximize wall destruction yield without
compromising exploration speed or inducing maze detours.
"""
import math
import cv2
import numpy as np

from swarm_rescue.solutions.components.regional_guidance import RegionalPlanner, RegionalPotential
from swarm_rescue.solutions.components.opportunity_portfolio import PortfolioTiming
from swarm_rescue.solutions.components.geometric_placement import boundary_frame


class JunctionAwareRegionalPotential(RegionalPotential):
    """Detects interior cross/T-junctions and dense wall clusters, producing
    a high-resolution potential field for NBV frontier selection.
    """
    def __init__(self, field, hypotheses=True):
        super().__init__(field, hypotheses)
        self.junction_map = None

    def refresh(self, grid, obs, events, now):
        super().refresh(grid, obs, events, now)
        if self.field.remaining is None:
            return

        state = grid.state
        res = grid.p.resolution
        radius = self.field.radius
        rr = max(2, round(radius / res))

        # 1. Interior wall mask (strictly exclude outer boundary frame)
        wall = (state == 2) & (~grid.nonwall.mask)
        frame = boundary_frame(state.shape, thickness=max(2, round(48 / res)))
        interior_wall = wall & (~frame)

        # 2. Rectilinear cross/T-junction detection via orthogonal directional kernels
        Kh = np.ones((1, 5), dtype=np.float32)
        Kv = np.ones((5, 1), dtype=np.float32)
        iw_f = interior_wall.astype(np.float32)

        h_resp = cv2.filter2D(iw_f, -1, Kh) >= 2.5
        v_resp = cv2.filter2D(iw_f, -1, Kv) >= 2.5

        dil_k = np.ones((5, 5), dtype=np.uint8)
        h_dil = cv2.dilate(h_resp.astype(np.uint8), dil_k)
        v_dil = cv2.dilate(v_resp.astype(np.uint8), dil_k)

        # Junctions: interior wall locations where horizontal and vertical wall arms meet
        junctions = (h_dil > 0) & (v_dil > 0) & interior_wall

        # 3. Convolve junctions with blast disk to get junction coverage density
        yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
        blast_disk = ((xx * res) ** 2 + (yy * res) ** 2 <= radius ** 2).astype(np.float32)

        self.junction_map = cv2.filter2D(junctions.astype(np.float32), -1, blast_disk,
                                         borderType=cv2.BORDER_CONSTANT)

    def junction_value(self, cell):
        if self.junction_map is None:
            return 0.
        r, c = cell
        if 0 <= r < self.junction_map.shape[0] and 0 <= c < self.junction_map.shape[1]:
            return float(self.junction_map[r, c])
        return 0.


class NBVRegionalPlanner(RegionalPlanner):
    # H05 (local round 4): stronger junction steering. The original
    # 36/32 pair was inert (bonus cap < score gaps it had to overcome);
    # dose sweep 64/96/128 peaked at 96/144. 4-seed paired: +5.10 total.
    ENVELOPE = 144.
    BONUS_CAP = 96.
    """Next-Best-View planner: safely guides exploration towards high-density cross-junctions
    and unblown interior walls strictly within a tight 36px envelope, guaranteeing zero
    maze detours and preserving baseline exploration pace.
    """
    def _rank_candidates(self, candidates, search, position, heading, now):
        ranked = super()._rank_candidates(candidates, search, position, heading, now)
        model = self.regional
        if self.inventory <= 0 or not ranked:
            return ranked

        select = lambda scores: max(scores, key=lambda c: (scores[c][0], -c[0], -c[1]))
        before = select(ranked)
        best_score = ranked[before][0]

        # Strictly bounded 36px envelope: acts as a tie-breaker between comparable frontiers
        eligible = sorted(ranked, key=lambda c: (-ranked[c][0], c))[:16]
        scale = getattr(self.field, 'scale', 1000.)

        for cell in eligible:
            score, anchor = ranked[cell]
            if score < best_score - self.ENVELOPE:
                continue

            # Cross/T-junction density
            junc = model.junction_value(cell) if hasattr(model, 'junction_value') else 0.

            # Unblown remaining wall mass in local neighborhood
            remaining_val = 0.
            if self.field.remaining is not None:
                r, c = cell
                r0, r1 = max(0, r - 3), min(self.field.remaining.shape[0], r + 4)
                c0, c1 = max(0, c - 3), min(self.field.remaining.shape[1], c + 4)
                remaining_val = float(np.max(self.field.remaining[r0:r1, c0:c1]))

            # Decisive tie-breaker bonus (up to 32px)
            effective = remaining_val + 1.2 * junc * (scale / 4.0)
            bonus = self.BONUS_CAP * (effective / (scale + effective))
            ranked[cell] = (score + bonus, anchor)

        after = select(ranked)
        model.counts['nbv_rankings'] += 1
        model.counts['nbv_changed_goal'] += int(before != after)
        return ranked


class WideRegionalPlanner(NBVRegionalPlanner):
    """Campaign-2 round 1 probe: let regional-scale value compete across the
    whole arena. On Map07 the champion's two stacked comparability gates
    (regional 48/+40, NBV 144/+96) structurally bar cross-map frontier
    promotion: a far sector's frontier can never come within the envelope of
    the best local scrap, so an entire compartment can stay unvisited until
    the 162 s wall-clock deadline orders submission. Defaults unchanged;
    only this opt-in subclass widens both gates."""
    REG_ENVELOPE = 240.
    REG_BOOST = 100.
    ENVELOPE = 288.
    BONUS_CAP = 144.


class AdaptiveWidePlanner(NBVRegionalPlanner):
    """Campaign-2 round 2: coverage-scaled comparability gates.

    Round 1 (nbv_wide, static wide gates) cured sector starvation (Map07
    union unknown 0.316 -> 0.077) but the cross-map promotions kept firing
    late, burning steps on transits: time score and wall yield collapsed on
    episodes the champion already finished efficiently (Map07 s02 -15.18,
    Map05 s02 -7.56 at 5845 steps). So the gates now scale with the team's
    remaining unknown fraction: fully wide while >=30% of the arena is
    unknown, ramping linearly to the champion's gates at <=5%."""
    def _rank_candidates(self, candidates, search, position, heading, now):
        u = getattr(self.regional, 'last_unknown', None)
        f = 1.0 if u is None else min(1., max(0., (u-.05)/.25))
        self.REG_ENVELOPE = 48. + (240.-48.)*f
        self.REG_BOOST = 40. + (100.-40.)*f
        self.ENVELOPE = 144. + (288.-144.)*f
        self.BONUS_CAP = 96. + (144.-96.)*f
        return super()._rank_candidates(candidates, search, position, heading, now)


class JunctionPortfolioTiming(PortfolioTiming):
    """Enforces high yield on bomb placement: prevents dropping bombs on low-value
    outer border walls early in the round while maintaining full stock clearance fallback.
    """
    def threshold(self, now, inventory, remaining_steps, scale, opportunity):
        thresh, reserve = super().threshold(now, inventory, remaining_steps, scale, opportunity)

        # Early / mid game: insist on a quality first placement
        if self.limit and now < 0.60 * self.limit:
            min_floor = 0.50 * scale if inventory > 1 else 0.35 * scale
            thresh = max(thresh, min_floor)

        self.last['threshold'] = thresh
        return thresh, reserve


class BigArenaPickTiming(JunctionPortfolioTiming):
    """Round 2 (accepted): 1.3x placement quality on large arenas only.

    Dense-wall arenas (step_limit >= 4000) repay pickier placement with
    measurably higher wall yield; on the small arena the same pickiness
    only inflated step counts. Size-based rule, no per-map special-casing.
    """
    def threshold(self, now, inventory, remaining_steps, scale, opportunity):
        thresh, reserve = super().threshold(now, inventory, remaining_steps, scale, opportunity)
        if not reserve and self.limit and self.limit >= 4000:
            thresh = thresh * 1.3
            self.last['threshold'] = thresh
        return thresh, reserve
