"""V2 frontier novelty and forward, short placement detours over existing BFS."""
from collections import deque
import math

import numpy as np

from swarm_rescue.solutions.components.frontier_planner import (
    GridSnapshot, traversable, reachable_paths, reconstruct_path,
)
from swarm_rescue.solutions.components.fused_navigation import OpportunityFrontierPlanner


class FusedV2Planner(OpportunityFrontierPlanner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visits = deque(maxlen=64)
        self.peers = ()

    def update(self, grid, obs, now, peers=(), heading=None):
        self.peers = tuple(peers)
        if obs.position is not None and (not self.visits or now-self.visits[-1][0] >= 12):
            self.visits.append((now, np.asarray(obs.position).copy()))
        return super().update(grid, obs, now, peers, heading)

    def _rank_candidates(self, candidates, search, position, heading, now):
        original = max(candidates, key=lambda c: (candidates[c][0], -c[0], -c[1]))
        old = np.asarray([p for stamp,p in self.visits if 96 <= now-stamp <= 600]).reshape(-1,2)
        ranked, rows, without = {}, [], {}
        res = self.snapshot.resolution
        radius = int(math.ceil(100/res))
        for cell,(base,anchor) in candidates.items():
            r,c = anchor
            patch = self.snapshot.state[max(0,r-radius):r+radius+1,max(0,c-radius):c+radius+1]
            # This is an unknown-space estimate, not a sensor visibility claim.
            unknown = np.count_nonzero(patch == 0)
            novelty = getattr(self, 'novelty_weight', 85)*min(1., unknown/400.)
            point = np.asarray(self.snapshot.world(cell))
            revisit = 0. if not len(old) else getattr(self, 'revisit_weight', 70)*max(0., 1-float(np.linalg.norm(old-point,axis=1).min())/80.)
            crowd = sum(getattr(self, 'crowding_weight', 38)*max(0.,1-float(np.linalg.norm(point-np.asarray(p)))/160.) for p in self.peers)
            placement = 0.
            if self.inventory > 0 and self.field.snapshot is not None:
                path = reconstruct_path(search, cell)
                samples = path[1:min(len(path),25):4] or (cell,)
                peak = max(self.field.value(self.snapshot.world(p)) for p in samples)
                # Modest route inducement while frontier space is scarce. The
                # larger change is novelty/revisit handling, not a bigger gate.
                placement = 32*min(1., peak/self.field.scale)
            score = base+novelty-revisit-crowd+placement
            ranked[cell] = (score,anchor)
            without[cell] = score-placement
            if len(rows)<64:
                rows.append(dict(cell=cell,base=base,novelty=novelty,revisit=revisit,crowding=crowd,bonus=placement))
        selected = max(ranked, key=lambda c:(ranked[c][0],-c[0],-c[1]))
        # Isolate the placement contribution after the exploration corrections.
        unbiased = max(without,key=lambda c:(without[c],-c[0],-c[1]))
        self.counts['opportunity_rankings'] += int(self.inventory>0)
        self.counts['opportunity_changed_goal'] += int(selected != unbiased and self.inventory>0)
        self.counts['novelty_changed_goal'] += int(selected != original)
        self.rank_trace.append(dict(step=now,original=original,selected=selected,candidates=rows))
        return ranked


def forward_opportunity(grid, obs, field, parameters, goal, peers=(), identifier=0):
    """One local BFS, <=112px route and <=48px estimated extra detour."""
    snapshot = GridSnapshot.from_grid(grid)
    start = snapshot.cell(obs.position)
    if start is None or goal is None:
        return None
    res = snapshot.resolution
    halo = int(math.ceil(112/res))+6
    top,left = max(0,start[0]-halo),max(0,start[1]-halo)
    bottom,right = min(grid.rows,start[0]+halo+1),min(grid.cols,start[1]+halo+1)
    state = snapshot.state[top:bottom,left:right]
    local = GridSnapshot(state,res,state.shape[1]*res,state.shape[0]*res)
    safe = traversable(local,parameters)
    search = reachable_paths(safe,(start[0]-top,start[1]-left),safe.size)
    if search is None:
        return None
    cells = np.argwhere((search[0] >= 2) & (search[0]*res <= 112))
    if not len(cells):
        return None
    cells = cells[(cells[:,0]%2==0)&(cells[:,1]%2==0)]
    if not len(cells):
        return None
    rows,cols = cells[:,0]+top,cells[:,1]+left
    world = np.column_stack((grid.cx[rows,cols],grid.cy[rows,cols]))
    cost = search[0][cells[:,0],cells[:,1]]*res
    distance_now = np.linalg.norm(np.asarray(goal)-obs.position)
    detour = np.maximum(0.,cost+np.linalg.norm(world-goal,axis=1)-distance_now)
    valid = detour <= 48.
    if not valid.any():
        return None
    value = field.remaining[rows,cols]
    peer_penalty = np.zeros(len(cells))
    for peer in peers:
        if peer[0]<identifier and peer[3]>0:
            peer_penalty += .15*field.scale*np.maximum(0.,1-np.linalg.norm(world-np.asarray(peer[2]),axis=1)/80.)
    scores = value-2*cost-5*detour-peer_penalty
    scores[~valid] = -np.inf
    ix = int(np.argmax(scores))
    return dict(target=tuple(map(float,world[ix])),value=float(value[ix]),cost=float(cost[ix]),
                detour=float(detour[ix]),score=float(scores[ix]))
