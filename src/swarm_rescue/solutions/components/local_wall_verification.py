"""Few local wall representatives; unknown confidence has weight one.

Only repeated clear-through observations from separated measured poses can
suppress a patch. Occlusion and missing observations are not contradiction.
"""
from collections import Counter,deque
import math
import numpy as np


class LocalWallVerification:
    def __init__(self,grid):
        self.grid=grid
        self.records={}
        self.revision=0
        self.events=deque(maxlen=160)
        self.counts=Counter()
        self.last_step=-10000

    def representatives(self,position,covered=None):
        g=self.grid;res=g.p.resolution;radius=round(.12*min(g.width,g.height))-8
        use=(g.state==2)&~g.nonwall.mask&((g.cx-position[0])**2+(g.cy-position[1])**2<=radius**2)
        if covered is not None:use &= covered<.5
        cells=np.argwhere(use)
        if not len(cells):return ()
        # 24px patches approximate short segments, not whole wall components.
        groups={}
        for r,c in cells:groups.setdefault((int(r)//3,int(c)//3),[]).append((int(r),int(c)))
        chosen=[]
        for _,items in sorted(groups.items(),key=lambda p:(-len(p[1]),p[0]))[:6]:
            a=np.array(items);center=a.mean(axis=0);cell=tuple(map(int,a[np.argmin(np.sum((a-center)**2,axis=1))]))
            chosen.append(cell)
        return tuple(chosen)

    def observe(self,obs,angles,targets,now,covered=None):
        if now-self.last_step<6:return
        self.last_step=now
        expired=[c for c,r in self.records.items() if now-r['last_seen']>600]
        for cell in expired:
            if self.records[cell]['rejected']:self.revision+=1
            del self.records[cell]
        if any(getattr(obs,k) is None for k in ('position','heading','lidar')):return
        selected=set()
        for target in targets[:2]:selected.update(self.representatives(target,covered))
        for cell in sorted(selected):
            record=self.records.setdefault(cell,dict(score=0,rejected=False,poses=deque(maxlen=8),last_seen=now,support=0,against=0))
            record['last_seen']=now
            if any(np.linalg.norm(obs.position-p)<24 for p in record['poses']):
                self.counts['duplicate_view']+=1;continue
            target=np.array([self.grid.cx[cell],self.grid.cy[cell]])
            delta=target-obs.position;distance=float(np.linalg.norm(delta))
            if not 20<=distance<=self.grid.p.lidar_range-28:continue
            angle=math.atan2(delta[1],delta[0])-obs.heading
            gap=np.abs((np.asarray(angles)-angle+math.pi)%(2*math.pi)-math.pi)
            ids=np.argsort(gap)[:3]
            valid=np.isfinite(obs.lidar[ids])&(obs.lidar[ids]>0)
            if not valid.all():continue
            ends=obs.position+obs.lidar[ids,None]*np.column_stack((np.cos(obs.heading+angles[ids]),np.sin(obs.heading+angles[ids])))
            support=bool(np.any(np.linalg.norm(ends-target,axis=1)<=18))
            against=bool(np.all(obs.lidar[ids]>distance+24))
            if not support and not against:continue  # nearer occluder or ambiguous
            record['poses'].append(obs.position.copy())
            old=record['rejected']
            record['score']=int(np.clip(record['score']+(1 if support else -1),-2,2))
            record['support' if support else 'against']+=1
            if record['score']<=-2:record['rejected']=True
            elif record['score']>=0:record['rejected']=False
            self.revision+=int(old!=record['rejected'])
            self.counts['support' if support else 'against']+=1
            self.events.append(dict(step=now,cell=cell,position=obs.position.tolist(),distance=distance,
                evidence='support' if support else 'clear_through',score=record['score'],rejected=record['rejected']))
        if len(self.records)>128:
            oldest=sorted(self.records,key=lambda c:self.records[c]['last_seen'])[:len(self.records)-128]
            for c in oldest:
                if self.records[c]['rejected']:self.revision+=1
                del self.records[c]

    def weights(self):
        weights=np.ones_like(self.grid.state,dtype=np.float32)
        for (r,c),record in self.records.items():
            if record['rejected']:
                weights[max(0,r-1):r+2,max(0,c-1):c+2]=0
        return weights
