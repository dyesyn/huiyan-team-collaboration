"""Local non-scoring obstacle evidence from public semantic surface returns.

No UID, true object position, size template, map name or evaluator import.
The persistent scoring grid and team-v2 packets retain their original meaning.
"""
from collections import Counter, deque
import math

import cv2
import numpy as np

from swarm_rescue.solutions.components.mapping import RadarMapping


class NonWallSurfaces:
    def __init__(self, grid):
        self.grid=grid
        self.points={}
        self.mask=np.zeros_like(grid.state,dtype=bool)
        self.last_step=-10000
        self.revision=0
        self.counts=Counter()
        self.events=deque(maxlen=48)

    def update(self, position, heading, semantic, now):
        if now-self.last_step<6:return
        self.last_step=now
        self.points={c:p for c,p in self.points.items() if now-p[0]<1200}
        if position is not None and heading is not None:
            detections=[]
            for obj in semantic or ():
                if (getattr(obj.entity_type,'name',None)=='DISPOSAL_CENTER'
                        and math.isfinite(obj.distance) and 12<=obj.distance<=200
                        and math.isfinite(obj.angle)):
                    angle=heading+obj.angle
                    point=np.asarray(position)+obj.distance*np.array([math.cos(angle),math.sin(angle)])
                    rr,cc,valid=self.grid.indices(*point)
                    if bool(valid):
                        cell=int(rr),int(cc)
                        self.points[cell]=(now,tuple(map(float,point)))
                        detections.append((obj.angle,cell,point))
            self.counts['semantic_surface_returns']+=len(detections)
            # Join only adjacent semantic rays of the same observed class.
            # The public sensor has 35 rays over 2*pi, not a known object size.
            detections.sort(key=lambda p:p[0])
            for a,b in zip(detections,detections[1:]):
                if b[0]-a[0]<=1.6*2*math.pi/34 and np.linalg.norm(b[2]-a[2])<=80:
                    delta=np.asarray(b[1])-a[1];n=int(abs(delta).max())+1
                    for cell in np.rint(np.linspace(a[1],b[1],n)).astype(int):
                        self.points[tuple(cell)]=(now,(float(self.grid.cx[tuple(cell)]),float(self.grid.cy[tuple(cell)])))
        if len(self.points)>512:
            self.points=dict(sorted(self.points.items(),key=lambda p:p[1][0],reverse=True)[:512])
        seed=np.zeros_like(self.grid.state,dtype=np.uint8)
        for r,c in self.points:seed[r,c]=1
        connected=cv2.dilate(seed,np.ones((3,3),np.uint8))
        n,labels=cv2.connectedComponents(connected)
        filled=seed.copy()
        # A bounded convex hull of connected observed surface points; unseen
        # dimensions are never extrapolated from the official object geometry.
        for i in range(1,n):
            coords=np.argwhere((labels==i)&(seed!=0))
            if len(coords)>=3:
                hull=cv2.convexHull(coords[:,::-1].astype(np.int32))
                cv2.fillConvexPoly(filled,hull,1)
        mask=cv2.dilate(filled,np.ones((3,3),np.uint8)).astype(bool)
        if not np.array_equal(mask,self.mask):
            self.mask=mask;self.revision+=1
            self.events.append(dict(step=now,event='surface_mask',cells=int(mask.sum()),points=len(self.points)))
            self.counts['mask_changes']+=1


class SemanticMapping(RadarMapping):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.nonwall=NonWallSurfaces(self)
        self.semantic_counts=Counter()

    def observe(self,position,heading,lidar,angles,semantic,now,source,known_bombs=()):
        self.nonwall.update(position,heading,semantic,now)
        return super().observe(position,heading,lidar,angles,semantic,now,source,known_bombs)

    def _apply(self,flat,values,stamps,sources,now,local=False):
        if local and len(flat):
            # Neither FREE rays nor WALL endpoints may label observed non-wall
            # obstacle cells. Incoming map versions still use original LWW.
            keep=~self.nonwall.mask.ravel()[flat]
            self.semantic_counts['suppressed_wall']+=int(np.count_nonzero((values==2)&~keep))
            self.semantic_counts['suppressed_free']+=int(np.count_nonzero((values==1)&~keep))
            flat,values,stamps,sources=flat[keep],values[keep],stamps[keep],sources[keep]
        return super()._apply(flat,values,stamps,sources,now,local=local)

    def submission(self):
        output=super().submission()
        res=self.p.resolution
        excluded=np.repeat(np.repeat(self.nonwall.mask,res,axis=0),res,axis=1)[:self.height,:self.width]
        output[excluded]=0
        return output


class NavigationView:
    """Derived blocked view only; never broadcast or submitted as WALL."""
    def __init__(self,grid):
        self.grid=grid
        self.state=grid.state.copy()
        self.state[grid.nonwall.mask]=2
    def __getattr__(self,name):return getattr(self.grid,name)
