"""Independent observation-source side ledger; no writes to the fact map.

State changes, not relay/publication clocks, create origin versions. The
observer's own accepted inverse-sensor samples are accumulated independently
of incoming LWW classifications. Native map traffic remains unchanged.
"""
from collections import Counter,deque
import hashlib,zlib
import cv2
import numpy as np
from swarm_rescue.solutions.components.submission_output import submission_grid
from swarm_rescue.solutions.components.geometric_placement import boundary_frame


def pixel_contributions(submit,supports,public=None):
    allowed=np.asarray(submit,bool).copy()
    if public is not None:allowed &= ~np.asarray(public,bool)
    union=np.zeros_like(allowed);areas=[]
    for mask in supports:
        overlap=allowed&np.asarray(mask,bool);areas.append(int(overlap.sum()));union|=overlap
    return areas,int(union.sum())


class SourceSupport:
    def __init__(self,grid):
        self.grid=grid;self.owner=0;self.n=5;shape=grid.state.shape
        self.values={};self.clocks={};self.versions={};self.max_version={};self.source_time={}
        self.local_odds=np.zeros(shape,np.float32);self.local_version=0;self.revision=0
        self.intervals=deque(maxlen=64);self.last_delivery={};self.events=[];self.counts=Counter()
        self.area_cache=None;self.area_step=-999

    def plane(self,i):
        if i not in self.values:
            self.values[i]=np.zeros_like(self.grid.state,np.uint8)
            self.clocks[i]=np.full_like(self.grid.stamp,-1)
            self.versions[i]=np.zeros_like(self.grid.stamp)
        return self.values[i],self.clocks[i],self.versions[i]

    def local_change(self,flat,values,now,source):
        self.owner=int(source);v,t,k=self.plane(self.owner)
        flat=np.asarray(flat,int);values=np.asarray(values,np.uint8)
        use=(values!=0)&(v.ravel()[flat]!=values)&(now>=t.ravel()[flat])
        flat=flat[use];values=values[use]
        if not len(flat):return
        self.local_version+=1
        v.ravel()[flat]=values;t.ravel()[flat]=now;k.ravel()[flat]=self.local_version
        self.max_version[self.owner]=self.local_version
        self.source_time[self.owner]=max(int(now),self.source_time.get(self.owner,-1));self.revision+=1
        self.counts['original_content_changes']+=len(flat)

    def samples(self,flat,raw,now,source):
        v,_,_=self.plane(int(source));flat=np.asarray(flat,int);raw=np.asarray(raw,np.uint8)
        use=(v.ravel()[flat]!=3)&np.isin(raw,(1,2));flat=flat[use];raw=raw[use]
        if not len(flat):return
        g=self.grid
        odds=np.clip(self.local_odds.ravel()[flat]+np.where(raw==2,g.WALL_EVIDENCE,g.FREE_EVIDENCE),-4.,4.)
        self.local_odds.ravel()[flat]=odds
        known=(odds>=g.WALL_THRESHOLD)|(odds<=g.FREE_THRESHOLD)
        self.local_change(flat[known],np.where(odds[known]>=g.WALL_THRESHOLD,2,1),now,source)

    def tile(self,tile):
        sl=self.grid._slice(tile);parts=[]
        for i in sorted(self.values):
            if not self.versions[i][sl].any():continue
            raw=self.values[i][sl].tobytes()+self.clocks[i][sl].astype('<i4').tobytes()+self.versions[i][sl].astype('<i4').tobytes()
            parts.append((i,zlib.compress(raw,3)))
        return tuple(parts)

    def absorb(self,tile,parts,now,relay):
        """Called only after this exact native map tile has really been fused."""
        sl=self.grid._slice(tile);shape=self.grid.state[sl].shape;n=int(np.prod(shape));updates=[]
        for i,compressed in parts:
            if type(i) is not int or not 0<=i<self.n or i==self.owner:continue
            try:
                obj=zlib.decompressobj();raw=obj.decompress(compressed,9*n+1)
                if len(raw)!=9*n or obj.unconsumed_tail or not obj.eof:continue
                val=np.frombuffer(raw[:n],np.uint8).reshape(shape)
                stamp=np.frombuffer(raw[n:5*n],'<i4').reshape(shape)
                ver=np.frombuffer(raw[5*n:],'<i4').reshape(shape)
                if np.any(val>3) or np.any(stamp>now) or np.any((ver>0)&((val==0)|(stamp<0))) or np.any(ver<0):continue
                v,t,k=self.plane(i);use=(ver>k[sl])&(val!=0)
                if not use.any():continue
                # Each source version here originated in a real local content
                # change; unchanged retransmissions never enter this branch.
                v[sl][use]=val[use];t[sl][use]=stamp[use];k[sl][use]=ver[use]
                oldtime=self.source_time.get(i,-1);newtime=int(stamp[use].max())
                self.source_time[i]=max(oldtime,newtime)
                self.max_version[i]=max(self.max_version.get(i,0),int(ver[use].max()))
                self.revision+=1;self.counts['effectively_fused_source_cells']+=int(use.sum())
                if newtime>oldtime:
                    if i in self.last_delivery:self.intervals.append(now-self.last_delivery[i])
                    self.last_delivery[i]=now
                event=dict(step=int(now),origin_id=i,origin_observation_step=self.source_time[i],origin_version=self.max_version[i],
                    last_relay_id=int(relay),receive_step=int(now),cells=int(use.sum()),tile=int(tile),time_advanced=newtime>oldtime)
                self.events.append(event);updates.append(event)
            except (ValueError,TypeError,zlib.error):self.counts['invalid_payload']+=1
        return updates

    def fresh_limit(self):
        return 216. if len(self.intervals)<4 else max(108.,float(np.percentile(self.intervals,75)))

    def areas(self,now,force=False):
        if not force and self.area_cache is not None and now-self.area_step<48:return self.area_cache
        g=self.grid;r=g.p.resolution
        expand=lambda a:np.repeat(np.repeat(a,r,0),r,1)[:g.height,:g.width]
        output=submission_grid(g).astype(bool);public=boundary_frame(output.shape).astype(bool)
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13));supports=[]
        for i in range(self.n):
            values=self.values.get(i)
            support=np.zeros_like(output) if values is None else cv2.dilate(expand(values==2).astype(np.uint8),kernel).astype(bool)
            supports.append(support)
        counts,union=pixel_contributions(output,supports,public)
        self.area_cache=dict(contribution=counts,unique_union=union,submit_area=int(output.sum()),public_generated_area=int(np.count_nonzero(output&public)))
        self.area_step=now;return self.area_cache

    def status(self,now):
        return dict(**self.areas(now),source_time=[self.source_time.get(i) for i in range(self.n)],
            fused_version=[self.max_version.get(i,0) for i in range(self.n)],T_fresh=self.fresh_limit())


class SourceTraceMap:
    """Read-only taps; super methods alone decide authoritative map writes."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.origin_support=SourceSupport(self)

    def accumulate(self,flat,values,position,heading,now,source):
        flat=np.asarray(flat,int);values=np.asarray(values,np.uint8)
        unique,inverse=np.unique(flat,return_inverse=True);raw=np.zeros(len(unique),np.uint8)
        np.maximum.at(raw,inverse,values);before=self.evidence_step.ravel()[unique].copy()
        result=super().accumulate(flat,values,position,heading,now,source)
        accepted=(self.evidence_step.ravel()[unique]==now)&(before!=now)
        self.origin_support.samples(unique[accepted],raw[accepted],now,source)
        return result

    def classify(self,flat,value,now,source):
        result=super().classify(flat,value,now,source)
        flat=np.asarray(flat,int)
        valid=(self.state.ravel()[flat]==value)&(self.stamp.ravel()[flat]==now)
        self.origin_support.local_change(flat[valid],np.full(int(valid.sum()),value,np.uint8),now,source)
        self.origin_support.local_odds.ravel()[flat[valid]]=0.
        return result


def tile_digest(tile):
    h=hashlib.blake2s(digest_size=12)
    for part in tile[1:]:h.update(part)
    return h.digest()
