"""V4 spatial marginal accounting with local semantic/clear-through exclusions."""
import numpy as np

from swarm_rescue.solutions.components.fused_v4_placement import MarginalWallValue


class VerifiedWallValue(MarginalWallValue):
    def __init__(self, ledger, verification):
        super().__init__(ledger)
        self.verification=verification
        self.evidence_signature=None

    def mass(self,grid):
        return super().mass(grid)*(~grid.nonwall.mask)*self.verification.weights()

    def refresh(self,grid,obs,events,now):
        signature=(grid.nonwall.revision,self.verification.revision)
        if signature!=self.evidence_signature:
            self.last_refresh=-10000
            self.evidence_signature=signature
        return super().refresh(grid,obs,events,now)

    def final(self,grid,obs,events,now,position=None):
        position=obs.position if position is None else position
        empty=dict(raw_total=0.,total=0.,confirmed_remaining=0.,remaining=0.,discounted=0.,refuted=0.)
        if position is None:return empty
        x,y=position;radius=round(.12*min(grid.width,grid.height));res=grid.p.resolution
        c0=max(0,int((x-radius+grid.width/2)//res));c1=min(grid.cols,int((x+radius+grid.width/2)//res)+1)
        r0=max(0,int((grid.height/2-y-radius)//res));r1=min(grid.rows,int((grid.height/2-y+radius)//res)+1)
        if c0>=c1 or r0>=r1:return empty
        crop=np.s_[r0:r1,c0:c1]
        xx,yy=grid.cx[crop],grid.cy[crop]
        raw=MarginalWallValue.mass(grid)[crop]
        mass=raw*(~grid.nonwall.mask[crop])*self.verification.weights()[crop]
        candidate=(xx-x)**2+(yy-y)**2<=max(res,radius-8)**2
        confirmed=np.zeros_like(candidate);planned=np.zeros_like(candidate)
        for bx,by in self.sites(obs,events):
            confirmed|=(xx-bx)**2+(yy-by)**2<=radius**2
        for record in self.ledger.blocking(now):
            bx,by=record[4];planned|=(xx-bx)**2+(yy-by)**2<=radius**2
        raw_total=float(raw[candidate].sum());total=float(mass[candidate].sum())
        base=float(mass[candidate&~confirmed].sum())
        remaining=float(mass[candidate&~confirmed&~planned].sum())
        return dict(raw_total=raw_total,total=total,confirmed_remaining=base,remaining=remaining,
                    discounted=total-remaining,refuted=raw_total-total)

    @staticmethod
    def disproved(gain):
        # Negative evidence only: no support/confidence requirement. Prevent a
        # deadline zero-threshold release on a specifically refuted footprint.
        return gain['raw_total']>=128 and gain['refuted']>=.75*gain['raw_total']
