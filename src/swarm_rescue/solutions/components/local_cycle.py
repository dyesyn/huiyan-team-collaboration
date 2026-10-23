"""Bounded low-gain orbit exit, leaving v2 steering and teammate weights intact."""
from collections import deque
import numpy as np

from swarm_rescue.solutions.components.fused_v2_navigation import FusedV2Planner


class CycleAwarePlanner(FusedV2Planner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args,**kwargs)
        self.cycle_samples=deque(maxlen=20)
        self.cycle_zones=deque(maxlen=8)
        self.cycle_events=deque(maxlen=16)

    def update(self, grid, obs, now, peers=(), heading=None):
        if self.suspended or obs.position is None:
            self.cycle_samples.clear()
        waypoint=super().update(grid,obs,now,peers,heading)
        if waypoint is None:
            return waypoint
        if not self.cycle_samples or now-self.cycle_samples[-1][0]>=12:
            self.cycle_samples.append((now,np.asarray(obs.position).copy(),grid.local_new))
        while self.cycle_samples and now-self.cycle_samples[0][0]>180:
            self.cycle_samples.popleft()
        if len(self.cycle_samples)<15 or now-self.cycle_samples[0][0]<168:
            return waypoint
        positions=np.asarray([r[1] for r in self.cycle_samples])
        gain=grid.local_new-self.cycle_samples[0][2]
        span=float(np.ptp(positions,axis=0).max())
        travel=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
        if gain<=max(8,int(.0005*grid.cell_count)) and span<=112 and travel>=80:
            center=tuple(map(float,np.mean(positions,axis=0)))
            self.cycle_zones.append((now+240,center))
            self.cycle_events.append(dict(step=now,center=center,gain=gain,span=span,travel=travel,goal=self.goal))
            self.cycle_samples.clear()
            self._clear('low_gain_local_cycle',now,failed=True)
            self.next_search=now+self.p.map_check_period
            return None
        return waypoint

    def _rank_candidates(self, candidates, search, position, heading, now):
        ranked=super()._rank_candidates(candidates,search,position,heading,now)
        self.cycle_zones=deque(((expiry,p) for expiry,p in self.cycle_zones if now<expiry),maxlen=8)
        if not self.cycle_zones:return ranked
        previous=max(ranked,key=lambda c:(ranked[c][0],-c[0],-c[1]))
        for cell,(score,anchor) in ranked.items():
            point=np.asarray(self.snapshot.world(cell))
            penalty=max(getattr(self, 'cycle_penalty_weight', 120)*max(0.,1-float(np.linalg.norm(point-np.asarray(p)))/96.) for _,p in self.cycle_zones)
            ranked[cell]=(score-penalty,anchor)
        selected=max(ranked,key=lambda c:(ranked[c][0],-c[0],-c[1]))
        self.counts['cycle_goal_changes']+=int(previous!=selected)
        self.rank_trace[-1]['selected']=selected
        return ranked
