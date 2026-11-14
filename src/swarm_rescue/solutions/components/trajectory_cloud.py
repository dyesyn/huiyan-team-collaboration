"""Permanent measured trajectory samples and bounded, revocable wall evidence.

Spatial buckets index points; coverage rasters below are disposable queries.
Nothing in this module writes FREE/WALL/UNKNOWN or navigation state.
"""
from collections import deque
from dataclasses import dataclass, asdict
import hashlib
import json
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class CloudParameters:
    sample_spacing: float = 16.
    support_radius: float = 120.
    hypothesis_pitch: float = 24.
    minimum_hole_area: float = 8100.
    minimum_hole_span: float = 120.
    analysis_period: int = 48


class TrajectoryCloud:
    """An admitted point never moves or disappears. Source IDs survive relays."""
    def __init__(self, owner, parameters=CloudParameters()):
        self.owner=int(owner);self.p=parameters
        self.points={};self.records={};self.buckets={};self.seen={};self.sequence=0
        self.hypotheses={};self.hyp_sequence=0;self.events=[];self.revision=0
        self.last_local=None
        self.observed_positions={}

    def enter(self,position,now,origin=None,observation_stamp=None):
        """Entry refutation is independent of admitting another spaced point."""
        if position is None or np.shape(position)!=(2,) or not np.isfinite(position).all():return
        origin=self.owner if origin is None else int(origin)
        stamp=int(now if observation_stamp is None else observation_stamp)
        old=self.observed_positions.get(origin)
        if old is None or stamp>=old[1]:
            self.observed_positions[origin]=(tuple(map(float,position)),stamp)
        for key,row in list(self.hypotheses.items()):
            if not row['active']:continue
            x0,y0,x1,y1=row['bounds']
            if x0<=position[0]<x1 and y0<=position[1]<y1:
                self._hypothesis(key,row['position'],row['bounds'],'measured_entry',stamp,now,False)
                self.hypotheses[key]['evidence_origin']=origin

    def _bucket(self,position):
        return tuple(int(math.floor(float(x)/self.p.sample_spacing)) for x in position)

    def _near(self,position):
        b=self._bucket(position)
        return any(math.dist(position,self.points[key][2:4])<self.p.sample_spacing
            for dx in (-1,0,1) for dy in (-1,0,1)
            for key in self.buckets.get((b[0]+dx,b[1]+dy),()))

    def observe(self,position,now):
        if position is None or np.shape(position)!=(2,) or not np.isfinite(position).all():return None
        point=tuple(map(float,position))
        self.enter(point,now)
        if self.last_local is not None and math.dist(point,self.last_local)<self.p.sample_spacing:return None
        if self._near(point):return None
        self.sequence+=1;self.last_local=point
        row=(self.owner,self.sequence,*point,int(now))
        self.merge_points((row,),now)
        return row

    def merge_points(self,rows,now):
        accepted=0
        for row in rows:
            if len(row)!=5:continue
            origin,sequence,x,y,stamp=row
            if (type(origin) is not int or origin<0 or type(sequence) is not int or sequence<1
                or not all(math.isfinite(float(v)) for v in (x,y,stamp)) or not 0<=stamp<=now):continue
            key=(origin,sequence);seen=self.seen.setdefault(origin,set())
            if sequence in seen:continue
            seen.add(sequence)
            self.records[key]=(origin,sequence,float(x),float(y),int(stamp))
            self.enter((x,y),now,origin=origin,observation_stamp=stamp)
            if self._near((x,y)):continue
            self.points[key]=(origin,sequence,float(x),float(y),int(stamp))
            self.buckets.setdefault(self._bucket((x,y)),[]).append(key)
            self.revision+=1;accepted+=1
        return accepted

    def highwater(self):return {i:max(s,default=0) for i,s in self.seen.items()}

    def contains_versions(self,required):
        return all(all(k in self.seen.get(int(i),()) for k in range(1,int(v)+1)) for i,v in required.items())

    def merge_hypotheses(self,rows,now):
        for row in rows:
            if not isinstance(row,dict):continue
            key=row.get('region');version=row.get('version',())
            if (not isinstance(key,str) or len(version)!=3 or not 0<=version[0]<=now
                or len(row.get('bounds',()))!=4 or len(row.get('position',()))!=2
                or not all(math.isfinite(float(v)) for v in row['bounds']+list(row['position']))):continue
            old=self.hypotheses.get(key)
            if old is None or tuple(version)>tuple(old['version']):
                self.hypotheses[key]=dict(row);self.revision+=1

    def _hypothesis(self,key,position,bounds,basis,stamp,now,active=True):
        self.hyp_sequence+=1
        row=dict(region=key,position=list(map(float,position)),bounds=list(map(float,bounds)),
                 basis=basis,evidence_stamp=int(stamp),active=bool(active),
                 version=[int(now),self.owner,self.hyp_sequence])
        self.hypotheses[key]=row;self.revision+=1
        self.events.append(dict(step=int(now),event='hypothesis_created' if active else 'hypothesis_revoked',
                                region=key,basis=basis))

    def reconcile(self,grid,now):
        """Only bounded local regions are retracted; points are never touched."""
        res=grid.p.resolution
        for key,row in list(self.hypotheses.items()):
            if not row['active']:continue
            x0,y0,x1,y1=row['bounds'];x,y=row['position']
            r=int((grid.height/2-y)//res);c=int((x+grid.width/2)//res)
            free=(0<=r<grid.rows and 0<=c<grid.cols and grid.state[r,c] in (1,3)
                  and grid.stamp[r,c]>=row['evidence_stamp'])
            entered=(any(x0<=p[2]<x1 and y0<=p[3]<y1 for p in self.points.values())
                or any(x0<=p[0]<x1 and y0<=p[1]<y1 for p,stamp in self.observed_positions.values()))
            if free or entered:
                self._hypothesis(key,row['position'],row['bounds'],
                    'measured_entry' if entered else 'map_nonwall_counterevidence',now,now,False)

    def propose_walls(self,grid,unexplained,now):
        pitch=max(1,int(round(self.p.hypothesis_pitch/grid.p.resolution)))
        res=grid.p.resolution
        for r0 in range(0,grid.rows,pitch):
            for c0 in range(0,grid.cols,pitch):
                sl=np.s_[r0:min(grid.rows,r0+pitch),c0:min(grid.cols,c0+pitch)]
                if not unexplained[sl].any():continue
                key=f'wall:{r0//pitch}:{c0//pitch}'
                old=self.hypotheses.get(key)
                if old is not None and old['active']:continue
                block=grid.state[sl];walls=np.argwhere((block==2)&unexplained[sl])
                basis='observed_wall';stamp=-1
                if len(walls):
                    rr,cc=map(int,walls[len(walls)//2]);r,c=r0+rr,c0+cc
                    stamp=int(grid.stamp[r,c])
                else:
                    r=min(grid.rows-1,r0+pitch//2);c=min(grid.cols-1,c0+pitch//2)
                    if grid.state[r,c]!=0:continue
                    sides=[grid.state[max(0,r-pitch),c],grid.state[min(grid.rows-1,r+pitch),c],
                           grid.state[r,max(0,c-pitch)],grid.state[r,min(grid.cols-1,c+pitch)]]
                    if sum(v==2 for v in sides)<3:continue
                    basis='three_sided_local_hypothesis'
                    stamp=max(int(grid.stamp[max(0,r-pitch),c]),int(grid.stamp[min(grid.rows-1,r+pitch),c]),
                              int(grid.stamp[r,max(0,c-pitch)]),int(grid.stamp[r,min(grid.cols-1,c+pitch)]))
                if old is not None and stamp<=old['evidence_stamp']:continue
                x=(c+.5)*res-grid.width/2;y=grid.height/2-(r+.5)*res
                footprint=walls if len(walls) else np.argwhere(block==0)
                br0=r0+int(footprint[:,0].min());br1=r0+int(footprint[:,0].max())+1
                bc0=c0+int(footprint[:,1].min());bc1=c0+int(footprint[:,1].max())+1
                # Bind to the evidenced local solid/unknown footprint, rather
                # than an entire spatial bucket that may include free floor.
                bounds=[bc0*res-grid.width/2,grid.height/2-br1*res,
                        bc1*res-grid.width/2,grid.height/2-br0*res]
                if (any(bounds[0]<=p[2]<bounds[2] and bounds[1]<=p[3]<bounds[3] for p in self.points.values())
                    or any(bounds[0]<=p[0]<bounds[2] and bounds[1]<=p[1]<bounds[3]
                           for p,stamp in self.observed_positions.values())):continue
                self._hypothesis(key,(x,y),bounds,basis,stamp,now)

    def digest(self):
        body=[sorted((i,sorted(s)) for i,s in self.seen.items()),
              sorted((k,v['version'],v['active']) for k,v in self.hypotheses.items())]
        return hashlib.sha256(json.dumps(body,separators=(',',':')).encode()).hexdigest()[:20]


def geodesic_support(grid,points,limit=None):
    """Temporary four-neighbour query; known walls never transmit support."""
    state=np.asarray(grid.state);h,w=state.shape;res=grid.p.resolution
    blocked=(state==2)|(state==3)
    distances=np.full((h,w),np.inf,np.float32);queue=deque()
    for point in points:
        x,y=point[-3:-1] if len(point)==5 else point[:2]
        r=int((grid.height/2-y)//res);c=int((x+grid.width/2)//res)
        if 0<=r<h and 0<=c<w and not blocked[r,c] and distances[r,c]!=0:
            distances[r,c]=0;queue.append((r,c))
    while queue:
        r,c=queue.popleft();d=float(distances[r,c])+res
        if limit is not None and d>limit:continue
        for a,b in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if 0<=a<h and 0<=b<w and not blocked[a,b] and d<distances[a,b]:
                distances[a,b]=d;queue.append((a,b))
    return distances


class HoleAnalyzer:
    def __init__(self,parameters=CloudParameters()):self.p=parameters;self.last={};self.last_step=-999

    def analyze(self,cloud,grid,now,create_hypotheses=True):
        cloud.reconcile(grid,now)
        distances=geodesic_support(grid,cloud.points.values(),self.p.support_radius)
        unexplained=~np.isfinite(distances)
        unexplained[grid.state==3]=False
        # Ceil-sized storage may extend past the public physical rectangle.
        xs=(np.arange(grid.cols)+.5)*grid.p.resolution-grid.width/2
        ys=grid.height/2-(np.arange(grid.rows)+.5)*grid.p.resolution
        unexplained[:,(xs>=grid.width/2)|(xs< -grid.width/2)]=False
        unexplained[(ys<=-grid.height/2)|(ys>grid.height/2),:]=False
        if create_hypotheses:cloud.propose_walls(grid,unexplained,now)
        res=grid.p.resolution
        for row in cloud.hypotheses.values():
            if not row['active']:continue
            x0,y0,x1,y1=row['bounds']
            r0=max(0,int((grid.height/2-y1)//res));r1=min(grid.rows,int(math.ceil((grid.height/2-y0)/res)))
            c0=max(0,int((x0+grid.width/2)//res));c1=min(grid.cols,int(math.ceil((x1+grid.width/2)/res)))
            sl=np.s_[r0:r1,c0:c1];eligible=grid.state[sl]==2
            if row['basis']=='three_sided_local_hypothesis':eligible|=grid.state[sl]==0
            unexplained[sl]&=~eligible
        self.query_unexplained=unexplained.copy()  # disposable query, rebuilt from points each analysis
        count,labels,stats,centres=cv2.connectedComponentsWithStats(unexplained.astype(np.uint8),connectivity=4)
        holes=[]
        for i in range(1,count):
            c,r,width,height,size=map(int,stats[i]);area=size*res**2;span=max(width,height)*res
            significant=area>=self.p.minimum_hole_area and span>=self.p.minimum_hole_span
            if significant:
                cx,cy=centres[i];holes.append(dict(area=area,span=span,
                    position=[(cx+.5)*res-grid.width/2,grid.height/2-(cy+.5)*res],
                    bounds=[c,r,width,height]))
        holes.sort(key=lambda x:(x['area'],x['span']),reverse=True)
        self.last=dict(step=int(now),complete=bool(cloud.points and not holes),
            real_points=len(cloud.points),active_hypotheses=sum(v['active'] for v in cloud.hypotheses.values()),
            holes=holes,largest_area=max((v['area'] for v in holes),default=0),
            largest_span=max((v['span'] for v in holes),default=0),parameters=asdict(self.p))
        self.last_step=now
        return self.last
