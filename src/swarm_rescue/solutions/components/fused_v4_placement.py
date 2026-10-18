"""Exact local wall accounting at the final gate, from legal inputs only."""
import math

import cv2
import numpy as np

from swarm_rescue.solutions.components.fused_placement import ResidualWallValue, OpportunityTiming, measured_bomb_sites


class MarginalWallValue(ResidualWallValue):
    """Nominal confirmed circles fully remove wall mass, including their rim.

    Candidate footprints retain the old R-8 inward margin. Intents reserve the
    same cells with deterministic source priority; they never change occupancy.
    The final query is fresh and continuous, independent of the ranking cache.
    """
    def __init__(self, ledger):
        super().__init__()
        self.ledger = ledger
        self.intent_signature = None
        self.base_remaining = None

    def sites(self, obs, events):
        known = {(e[0], e[1]): e for e in events}
        # A received confirmed intent can bridge a missing native bomb record.
        for r in self.ledger.records.values():
            if r[6] == 'confirmed' and (r[0], r[7]) not in known:
                known[r[0], r[7]] = (r[0], r[7], r[5], r[4])
        return measured_bomb_sites(obs, tuple(known.values()))

    @staticmethod
    def mass(grid):
        res = grid.p.resolution
        rr, cc = np.indices(grid.state.shape)
        area = np.minimum(res, grid.height-rr*res)*np.minimum(res, grid.width-cc*res)
        edge = (rr == 0) | (cc == 0) | (rr == grid.rows-1) | (cc == grid.cols-1)
        return (area*np.where(edge, .5, 1.)*(grid.state == 2)).astype(np.float32)

    def refresh(self, grid, obs, events, now):
        sites = self.sites(obs, events)
        intents = self.ledger.blocking(now)
        signature = (sites, intents)
        if self.snapshot is not None and now-self.last_refresh < 18 and signature == self.signature:
            return
        from swarm_rescue.solutions.components.frontier_planner import GridSnapshot
        self.snapshot = GridSnapshot.from_grid(grid)
        self.signature, self.last_refresh = signature, now
        self.radius = int(round(.12*min(grid.width, grid.height)))
        res = grid.p.resolution
        self.scale = max(128., 2*self.radius*res)
        weights = self.mass(grid)
        self.covered = np.zeros_like(weights)
        for x,y in sites:
            self.covered[(grid.cx-x)**2+(grid.cy-y)**2 <= self.radius**2] = 1.
        planned = np.zeros_like(weights, dtype=bool)
        for r in intents:
            x,y = r[4]
            planned |= (grid.cx-x)**2+(grid.cy-y)**2 <= self.radius**2
        n = int(math.ceil(self.radius/res))
        yy,xx = np.mgrid[-n:n+1,-n:n+1]
        kernel = ((xx*res)**2+(yy*res)**2 <= max(res,self.radius-8)**2).astype(np.float32)
        self.total = np.maximum(0., cv2.filter2D(weights,-1,kernel,borderType=cv2.BORDER_CONSTANT))
        self.remaining = np.maximum(0., cv2.filter2D(weights*(1-self.covered)*(~planned),-1,kernel,
                                                   borderType=cv2.BORDER_CONSTANT))
        self.counts['refreshes'] += 1
        self.counts['intent_field_refreshes'] += int(bool(intents))

    def final(self, grid, obs, events, now):
        """Small crop: re-read current WALL and received coverage at pulse time."""
        if obs.position is None:
            return dict(total=0., confirmed_remaining=0., remaining=0., discounted=0.)
        x,y = obs.position
        radius = int(round(.12*min(grid.width, grid.height)))
        res = grid.p.resolution
        c0=max(0,int((x-radius+grid.width/2)//res)); c1=min(grid.cols,int((x+radius+grid.width/2)//res)+1)
        r0=max(0,int((grid.height/2-y-radius)//res)); r1=min(grid.rows,int((grid.height/2-y+radius)//res)+1)
        if c0>=c1 or r0>=r1:
            return dict(total=0., confirmed_remaining=0., remaining=0., discounted=0.)
        xx,yy=grid.cx[r0:r1,c0:c1],grid.cy[r0:r1,c0:c1]
        rr,cc=np.mgrid[r0:r1,c0:c1]
        edge=(rr==0)|(cc==0)|(rr==grid.rows-1)|(cc==grid.cols-1)
        mass=np.minimum(res,grid.height-rr*res)*np.minimum(res,grid.width-cc*res)*np.where(edge,.5,1.)*(grid.state[r0:r1,c0:c1]==2)
        candidate=(xx-x)**2+(yy-y)**2<=max(res,radius-8)**2
        confirmed=np.zeros_like(candidate); planned=np.zeros_like(candidate)
        for bx,by in self.sites(obs,events):
            confirmed |= (xx-bx)**2+(yy-by)**2<=radius**2
        for r in self.ledger.blocking(now):
            bx,by=r[4];planned |= (xx-bx)**2+(yy-by)**2<=radius**2
        total=float(mass[candidate].sum())
        base=float(mass[candidate&~confirmed].sum())
        remaining=float(mass[candidate&~confirmed&~planned].sum())
        return dict(total=total,confirmed_remaining=base,remaining=remaining,discounted=total-remaining)


class PositiveOpportunityTiming(OpportunityTiming):
    """Deadline relaxes quality, never makes known zero marginal gain useful."""
    def threshold(self, now, inventory, remaining_steps, scale, opportunity):
        threshold,reserve = super().threshold(now,inventory,remaining_steps,scale,opportunity)
        threshold = max(threshold, max(64., .12*scale))
        self.last['threshold'] = threshold
        return threshold,reserve
