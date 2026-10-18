"""Small opportunity bias over existing BFS frontier paths and local reachability."""
from collections import deque

import numpy as np

from swarm_rescue.solutions.components.frontier_planner import (
    FrontierPlanner, reconstruct_path, GridSnapshot, traversable,
)


class OpportunityFrontierPlanner(FrontierPlanner):
    def __init__(self, identifier, field, parameters=None, preference=None):
        super().__init__(identifier, parameters, preference)
        self.field = field
        self.inventory = 0
        self.rank_trace = deque(maxlen=48)

    def _rank_candidates(self, candidates, search, position, heading, now):
        if self.inventory <= 0 or self.field.snapshot is None:
            return candidates
        original = max(candidates, key=lambda c: (candidates[c][0], -c[0], -c[1]))
        best = candidates[original][0]
        # Exploration retains dominance: only alternatives within 48 score
        # units qualify; placement adds at most 40. One shared BFS is reused.
        ranked = dict(candidates)
        rows = []
        eligible = sorted(candidates, key=lambda c: (-candidates[c][0], c))[:16]
        for cell in eligible:
            score, anchor = candidates[cell]
            if score < best-48:
                continue
            path = reconstruct_path(search, cell)
            samples = path[1:min(len(path), 31):4] or (cell,)
            path_value = max(self.field.value(self.snapshot.world(p)) for p in samples)
            endpoint = self.field.value(self.snapshot.world(cell))
            bonus = 40*min(1., (.75*path_value+.25*endpoint)/self.field.scale)
            ranked[cell] = (score+bonus, anchor)
            rows.append(dict(cell=cell, base=score, path_value=path_value, endpoint=endpoint, bonus=bonus))
        selected = max(ranked, key=lambda c: (ranked[c][0], -c[0], -c[1]))
        self.counts['opportunity_rankings'] += 1
        self.counts['opportunity_changed_goal'] += int(selected != original)
        self.rank_trace.append(dict(step=now, original=original, selected=selected, candidates=rows))
        return ranked


def nearby_opportunity(grid, obs, field, parameters, peers=(), identifier=0):
    """A radius-80px path budget; never search or assign global bomb targets.

    Lower-ID fresh peers with remaining stock impose a soft local penalty.
    This is independent fallback coordination, not an exclusive reservation.
    """
    snapshot = GridSnapshot.from_grid(grid)
    start = snapshot.cell(obs.position)
    if start is None:
        return None
    # Erode only a local crop with a halo, bounding the work independently of
    # arena size. Its boundary is blocked so unknown/unseen detours never enter.
    res = snapshot.resolution
    radius = int(80//res)
    halo = radius+6
    top, left = max(0, start[0]-halo), max(0, start[1]-halo)
    bottom, right = min(grid.rows, start[0]+halo+1), min(grid.cols, start[1]+halo+1)
    local_state = snapshot.state[top:bottom, left:right]
    local = GridSnapshot(local_state, res, local_state.shape[1]*res, local_state.shape[0]*res)
    safe = traversable(local, parameters)
    origin = (start[0]-top, start[1]-left)
    if not safe[origin]:
        return None
    queue = deque([(origin, 0)])
    seen = {origin}
    best = None
    while queue:
        cell, distance = queue.popleft()
        world = snapshot.world((cell[0]+top, cell[1]+left))
        if distance >= 2 and cell[0] % 2 == 0 and cell[1] % 2 == 0:
            value = field.value(world)
            peer_cost = .18*field.scale*sum(1 for peer in peers if peer[0] < identifier
                                          and peer[3] > 0 and np.linalg.norm(np.asarray(peer[2])-world) < 80)
            score = value-3*distance*res-peer_cost
            if best is None or score > best['score']:
                best = dict(target=world, value=value, cost=distance*res, score=score)
        if distance >= radius:
            continue
        for nxt in ((cell[0]-1,cell[1]),(cell[0]+1,cell[1]),(cell[0],cell[1]-1),(cell[0],cell[1]+1)):
            if (0 <= nxt[0] < safe.shape[0] and 0 <= nxt[1] < safe.shape[1]
                    and safe[nxt] and nxt not in seen):
                seen.add(nxt)
                queue.append((nxt, distance+1))
    return best
