"""V6 coarse grid: 0 unknown, 1 free, 2 scoring wall, 3 non-wall obstacle.

One additional version plane records explicit semantic classification/correction.
Ordinary rays cannot revoke it. Both the state and this source-clock version
survive event snapshots and relay; no evaluator/entity geometry is consulted.
"""
from collections import Counter
from types import SimpleNamespace
import numpy as np

from swarm_rescue.solutions.components.mapping import RadarMapping
from swarm_rescue.solutions.components.nonwall_semantics import NonWallSurfaces
from swarm_rescue.solutions.components.local_wall_verification import LocalWallVerification

UNKNOWN, FREE, WALL, NON_WALL_OBSTACLE = range(4)
ENCODING='four-state-v1'


class NonWallContradictions(LocalWallVerification):
    """Reuse the v5 separated-view clear-through check to revoke noisy cells."""
    def representatives(self,position,covered=None):
        g=self.grid
        distance=(g.cx-position[0])**2+(g.cy-position[1])**2
        cells=np.argwhere((g.state==NON_WALL_OBSTACLE)&(distance<=self.grid.p.lidar_range**2))
        cells=sorted(cells,key=lambda c:float(distance[tuple(c)]))
        result=[];patches=set()
        for r,c in cells:
            patch=int(r)//3,int(c)//3
            if patch not in patches:
                result.append((int(r),int(c)));patches.add(patch)
            if len(result)==6:break
        return tuple(result)


class GridObstacleAccess:
    """Compatibility accessors: the authoritative mask is the fourth STATE."""
    def __init__(self,grid):self.grid=grid
    @property
    def mask(self):return self.grid.state==NON_WALL_OBSTACLE
    @property
    def revision(self):return self.grid.semantic_revision
    @property
    def counts(self):return self.grid.surface_builder.counts
    @property
    def events(self):return self.grid.surface_builder.events
    @property
    def points(self):return self.grid.surface_builder.points
    def update(self,position,heading,semantic,now):
        g=self.grid;b=g.surface_builder
        previous=b.counts['semantic_surface_returns']
        b.update(position,heading,semantic,now)
        if b.counts['semantic_surface_returns']>previous:
            # Only the bounded geometry obtained from actual semantic surface
            # observations is used. The grid class persists after its sparse
            # construction cache ages out; no unseen object size is guessed.
            flat=np.flatnonzero(b.mask)
            # An old hull alone cannot undo a later clear-through correction.
            # Reclassification then needs a fresh nearby semantic surface hit.
            fresh=np.zeros_like(g.state,np.uint8)
            for cell,(stamp,_) in b.points.items():
                if stamp==now:fresh[cell]=1
            import cv2
            fresh=cv2.dilate(fresh,np.ones((3,3),np.uint8))
            use=(g.state.ravel()[flat]==3)|(g.semantic_stamp.ravel()[flat]==0)|(fresh.ravel()[flat]!=0)
            flat=flat[use]
            g.classify(flat,NON_WALL_OBSTACLE,now,g.identifier)


class FourStateMapping(RadarMapping):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.semantic_stamp=np.zeros_like(self.stamp)
        #: Every cell ever committed as WALL, kept after the live state demotes
        #: it to FREE. Evidence accounting only -- it is *not* what gets
        #: submitted. It exists to answer, with numbers, whether "a wall our own
        #: bomb removed" should still be reported: replaying Map06 (mem06b)
        #: showed 78 % of these cells are ordinary corrections, not blast
        #: damage, and reporting them costs 0.17-3.06 map points per drone
        #: (doc/复赛-我方改动记录.md §15.2). Planning and submission both read
        #: ``state``; ``wall_cells()`` is the accumulated view for audits.
        self.wall_memory=np.zeros_like(self.state,bool)
        self.semantic_revision=0
        self.identifier=0  # replaced from runtime identifier before control
        self.semantic_counts=Counter()
        self.surface_builder=NonWallSurfaces(self)
        self.nonwall=GridObstacleAccess(self)
        self.nonwall_verifier=NonWallContradictions(self)

    def classify(self,flat,value,now,source):
        """Explicit semantic observation or separated clear-through correction."""
        flat=np.asarray(flat,dtype=int)
        if not len(flat):return 0
        if value==FREE:
            # The one statement that can retire accumulated wall evidence: an
            # explicit correction (clear-through verification), never a ray.
            self.wall_memory.ravel()[flat]=False
        return self._apply(flat,np.full(len(flat),value,np.uint8),
            np.full(len(flat),now,np.int32),np.full(len(flat),source,np.int16),now,local=True,
            semantic=np.full(len(flat),now+1,np.int32))  # zero means no proof

    def _apply(self,flat,values,stamps,sources,now,local=False,semantic=None):
        if not len(flat):return 0
        values=np.asarray(values);stamps=np.asarray(stamps);sources=np.asarray(sources)
        old=self.state.ravel()[flat];clock=self.semantic_stamp.ravel()[flat]
        incoming=(clock.copy() if local else np.zeros(len(flat),np.int32)) if semantic is None else semantic
        old_t=self.stamp.ravel()[flat];old_s=self.source.ravel()[flat]
        newer=(stamps>old_t)|((stamps==old_t)&((values>old)|((values==old)&(sources<old_s))))
        # Equal semantic epoch still protects a confirmed physical obstacle.
        # A later explicit FREE correction carries a strictly newer epoch.
        blocked=(old==NON_WALL_OBSTACLE)&(values!=NON_WALL_OBSTACLE)&(incoming<=clock)
        accept=(values!=UNKNOWN)&~blocked&((incoming>clock)|((incoming==clock)&((old==UNKNOWN)|newer)))
        self.semantic_counts['ordinary_overwrites_blocked']+=int(np.count_nonzero(blocked))
        flat,values,stamps,sources,incoming,old,clock=(a[accept] for a in (flat,values,stamps,sources,incoming,old,clock))
        if not len(flat):return 0
        new=int(np.count_nonzero(old==UNKNOWN))
        self.semantic_counts['nonwall_written' if local else 'nonwall_received']+=int(np.count_nonzero((values==3)&(old!=3)))
        self.semantic_counts['explicit_corrections']+=int(np.count_nonzero((old==3)&(values!=3)))
        self.semantic_revision+=int(np.any(incoming!=clock) or np.any((old==3)!=(values==3)))
        self.wall_changes+=int(np.count_nonzero((values==WALL)&(old!=WALL)))
        if np.any(values==WALL):
            self.wall_memory.ravel()[flat[values==WALL]]=True
        self.state.ravel()[flat]=values;self.stamp.ravel()[flat]=stamps
        self.source.ravel()[flat]=sources;self.semantic_stamp.ravel()[flat]=incoming
        self.known_count+=new
        if new:
            self.recent.append((now,new))
            if local:
                self.local_new+=new;self.local_recent.append((now,new))
            else:self.remote_new+=new
        self._mark_dirty(flat)
        return new

    def observe(self,position,heading,lidar,angles,semantic,now,source,known_bombs=()):
        self.identifier=source
        self.nonwall.update(position,heading,semantic,now)
        super().observe(position,heading,lidar,angles,semantic,now,source,known_bombs)
        if position is None or heading is None or lidar is None:return
        obs=SimpleNamespace(position=position,heading=heading,lidar=lidar)
        self.nonwall_verifier.observe(obs,angles,[position],now)
        for cell,record in list(self.nonwall_verifier.records.items()):
            if record['rejected'] and self.state[cell]==NON_WALL_OBSTACLE:
                self.classify([cell[0]*self.cols+cell[1]],FREE,now,source)
                del self.nonwall_verifier.records[cell]

    def tile(self,tile):
        region=self._slice(tile)
        return (tile,self.state[region].tobytes(),self.stamp[region].astype('<i4').tobytes(),
                self.source[region].astype('<i2').tobytes(),self.semantic_stamp[region].astype('<i4').tobytes())

    def packet(self):
        return tuple(self.tile(tile[0]) for tile in super().packet())

    def merge(self,tiles,now):
        gained=0
        for record in tiles:
            if len(record)!=5:continue
            tile,raw,times,origins,semantic=record
            if not isinstance(tile,int) or not 0<=tile<self.tile_rows*self.tile_cols:continue
            rows,cols=self._slice(tile);n=(rows.stop-rows.start)*(cols.stop-cols.start)
            if tuple(map(len,(raw,times,origins,semantic)))!=(n,4*n,2*n,4*n):continue
            values=np.frombuffer(raw,np.uint8);stamps=np.frombuffer(times,'<i4')
            sources=np.frombuffer(origins,'<i2');proof=np.frombuffer(semantic,'<i4')
            if (np.any(values>3) or np.any(stamps>now) or np.any(stamps<0) or np.any(proof<0)
                    or np.any(proof>stamps+1) or np.any((values==3)&(proof==0))):continue
            rr,cc=np.mgrid[rows,cols]
            gained+=self._apply((rr*self.cols+cc).ravel(),values,stamps,sources,now,semantic=proof)
        return gained

    def submission(self):
        # Strict state conversion: FREE, UNKNOWN and NON_WALL_OBSTACLE cannot
        # become scoring walls through the old final padding operation.
        r=self.p.resolution
        return np.repeat(np.repeat((self.state==WALL).astype(np.uint8),r,0),r,1)[:self.height,:self.width]

    def wall_cells(self):
        """Live walls plus every wall ever confirmed here (see ``wall_memory``)."""
        return (self.state==WALL)|self.wall_memory

    def build_submission(self,now,evidence):
        return super().build_submission(now,evidence)*self.submission()
