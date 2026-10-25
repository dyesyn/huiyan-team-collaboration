"""Measured weak-wall review; bounded private navigation waivers, native radio.

Adapted from the independently tested passage experiment. It feeds only actual
clear-through LiDAR observations to the existing rate-limited evidence filter.
"""
from collections import Counter, deque
import math
import cv2
import numpy as np

PARAMETERS = dict(review_period=6, review_range=176., weak_odds=1.8,
                  small_cells=6, clear_margin=20., view_separation=12., waiver_steps=42)

class ReviewView:
    def __init__(self, grid, state):
        self.grid, self.state = grid, state
    def __getattr__(self, name):
        return getattr(self.grid, name)

class Review:
    def __init__(self,owner):
        self.owner=owner;self.grid=owner.grid;self.records={};self.waivers={}
        self.events=deque(maxlen=96);self.counts=Counter();self.last=-10000;self.version=0;self.mask=None
    def observe(self,obs,angles,now):
        g=self.grid
        if now-self.last<PARAMETERS['review_period'] or obs.position is None or obs.lidar is None or obs.heading is None:return
        self.last=now
        wall=(g.state==2).astype(np.uint8)
        _,labels,stats,_=cv2.connectedComponentsWithStats(wall,connectivity=8)
        areas=stats[:,cv2.CC_STAT_AREA][labels]
        weak=(wall>0)&((areas<=PARAMETERS['small_cells'])|(g.log_odds<=0))&(g.log_odds<=PARAMETERS['weak_odds'])
        dist=np.hypot(g.cx-obs.position[0],g.cy-obs.position[1])
        cells=np.argwhere(weak&(dist>=20)&(dist<=PARAMETERS['review_range']))
        # Nearest hypotheses encountered on the existing route. No new mission.
        cells=sorted(cells,key=lambda c:float(dist[tuple(c)]))[:12]
        for r,c in cells:
            cell=int(r),int(c);rec=self.records.setdefault(cell,dict(poses=[],score=0,last=now))
            if any(math.dist(obs.position,p)<PARAMETERS['view_separation'] for p in rec['poses'][-3:]):continue
            point=np.array([g.cx[cell],g.cy[cell]]);delta=point-obs.position;distance=float(dist[cell])
            bearing=math.atan2(delta[1],delta[0])-obs.heading
            gaps=np.abs((np.asarray(angles)-bearing+math.pi)%(2*math.pi)-math.pi)
            ids=np.argsort(gaps)[:3];ranges=np.asarray(obs.lidar)[ids]
            if not (np.isfinite(ranges).all() and (ranges>0).all() and gaps[ids].max()<.10):continue
            endpoints=obs.position+ranges[:,None]*np.column_stack((np.cos(obs.heading+angles[ids]),np.sin(obs.heading+angles[ids])))
            support=bool((np.linalg.norm(endpoints-point,axis=1)<12).any())
            clear=bool((ranges>distance+PARAMETERS['clear_margin']).all())
            if not support and not clear:continue
            rec['poses'].append(tuple(obs.position));rec['poses']=rec['poses'][-4:];rec['last']=now
            rec['score']=int(np.clip(rec['score']+(1 if support else -1),-3,3))
            self.counts['support' if support else 'clear']+=1
            before=int(g.state[cell]);old_odds=float(g.log_odds[cell])
            if clear:
                # Actual clear-through measurement, normal log-odds and LWW.
                # The mapping cadence/view limiter can reject this extra input.
                g.accumulate([cell[0]*g.cols+cell[1]],[1],obs.position,obs.heading,now,int(self.owner.identifier))
            if support:
                self.waivers.pop(cell,None)
            elif rec['score']<=-2:
                self.waivers[cell]=(now+PARAMETERS['waiver_steps'],tuple(obs.position))
                self.counts['waivers_issued']+=1
            self.events.append(dict(step=now,event='review',cell=cell,position=tuple(map(float, obs.position)),distance=distance,
                evidence='support' if support else 'clear',score=rec['score'],old_state=before,new_state=int(g.state[cell]),old_odds=old_odds,new_odds=float(g.log_odds[cell])))
            self.counts['direct_wall_corrections']+=int(before==2 and g.state[cell]==1)
        self.waivers={cell:item for cell,item in self.waivers.items() if now<item[0] and g.state[cell]!=3 and math.dist(obs.position,item[1])<96}
        mask=np.zeros_like(g.state,bool)
        for cell in self.waivers:
            if g.state[cell]==2 and g.log_odds[cell]<=PARAMETERS['weak_odds']:mask[cell]=True
        if self.mask is None or not np.array_equal(mask,self.mask):self.version+=1
        self.mask=mask
        if len(self.records)>256:
            self.records=dict(sorted(self.records.items(),key=lambda p:-p[1]['last'])[:256])
    def view(self,grid):
        state=grid.state.copy()
        if self.mask is not None:state[self.mask]=1
        return ReviewView(grid,state)


class ReviewNavigation:
    """Recheck evidence-mask revisions before the native semantic/BFS update."""
    def update(self, grid, obs, now, peers=(), heading=None):
        review = self.review
        if getattr(self, 'review_version', None) != review.version:
            self.last_check = -10000
            self.review_version = review.version
            review.counts['planner_rechecks'] += 1
        return super().update(review.view(grid), obs, now, peers, heading)
