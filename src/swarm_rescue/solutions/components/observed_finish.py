"""A noise-scale operational finish view, separate from scored fact mapping.

This intentionally lowers the strict all-grid-edge requirement. It is not a
physical completeness certificate: it accepts a 16px observed-obstacle margin
and <=4-cell speckles, without writing either assumption into the fact map.
"""
import cv2
import numpy as np
from swarm_rescue.solutions.components.boundary_reactive import BoundaryPlanner, observed_boundary


def observed_finish_view(grid):
    state = grid.state
    res = float(grid.p.resolution)
    obstacle = (state == 2) | (state == 3)
    distance = cv2.distanceTransform((~obstacle).astype(np.uint8), cv2.DIST_L2, 5)
    distance = np.minimum(distance, max(state.shape)+1.) * res
    safe_free = (state == 1) & (distance >= 18.)
    # A margin comparable with pose/range noise is sufficient for the finish
    # view. Navigation and scoring still see every original cell unchanged.
    pending = (state == 0) & (distance > 16.)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pending.astype(np.uint8), connectivity=4)
    tiny = [i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA] <= 4
            and stats[i,cv2.CC_STAT_WIDTH]*res <= 16.
            and stats[i,cv2.CC_STAT_HEIGHT]*res <= 16.]
    accepted_speckle = np.isin(labels,tiny) if tiny else np.zeros_like(pending)
    pending &= ~accepted_speckle
    # Reach across at most 16px of uncertainty, but never through an observed
    # wall. This keeps a navigable narrow opening from disappearing solely
    # because its first unknown cell is inside the obstacle margin.
    contact = safe_free.astype(np.uint8)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    for _ in range(max(1,int(np.ceil(16./res)))):
        contact = cv2.dilate(contact,cross) * (~obstacle)
    frontier = pending & contact.astype(bool)
    raw = observed_boundary(state)
    certificate = dict(kind='noise_tolerant_observed_finish',complete=bool(safe_free.sum() >= 64 and not frontier.any()),
        open_edges=int(frontier.sum()),strict_open_edges=raw['open_edges'],
        free_cells=raw['free_cells'],unknown_cells=raw['unknown_cells'],safe_free_cells=int(safe_free.sum()),
        accepted_unknown_near_obstacle=int(np.count_nonzero((state==0)&(distance<=16.))),
        accepted_speckle_cells=int(accepted_speckle.sum()),
        obstacle_margin_px=16.,speckle_area_cells=4,
        guarantee='operational_observation_tolerance_not_physical_completeness')
    return certificate, frontier, obstacle


def observed_finish(grid):
    return observed_finish_view(grid)[0]


class ObservedFinishPlanner(BoundaryPlanner):
    def update_completion(self, grid, now):
        previous = bool(self.certificate.get('complete',False))
        self.certificate = observed_finish(grid)
        if self.certificate['complete']:
            if self.closed_since is None:self.closed_since=now
        else:self.closed_since=None
        if previous != self.certificate['complete']:
            self.path=[];self.last_plan=-999;self.counts['completion_transition']+=1
        return self.certificate

    def refresh(self, grid, state, obs, angles, now, wall_review):
        since=self.closed_since
        super().refresh(grid,state,obs,angles,now,wall_review)
        self.certificate=observed_finish(grid)
        self.closed_since=(now if since is None else since) if self.certificate['complete'] else None
