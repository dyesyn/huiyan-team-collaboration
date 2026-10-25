"""Soft spatial staffing over existing reachable Frontier candidates.

All state is per drone. The existing source-group claims dictionary transports
small immutable intent snapshots; it neither publishes map cells nor confirms
tile delivery. Unknown area is a geometric workload PRIOR, not traversability.
"""
from collections import Counter
import math
import numpy as np

NAMES=('E','NE','N','NW','W','SW','S','SE')
ANGLES=np.arange(8)*math.pi/4
VECTORS=np.column_stack((np.cos(ANGLES),np.sin(ANGLES)))
KIND='exploration-staffing-v1'


def sectors(points,origin):
    d=np.asarray(points)-np.asarray(origin)
    return (np.floor((np.arctan2(d[...,1],d[...,0])+math.pi/8)/(math.pi/4)).astype(int)%8)


def marginal(volume,cost,n,scale,shared=0.):
    return np.asarray(volume)/(scale+np.asarray(cost))/(1.+n)/(1.+.4*n+.2*shared)


def allocate(volume,cost,entries,count,scale):
    """Five (runtime count) successive marginal gains; no preset head counts."""
    n=np.zeros(8);assignment=[];rows=[]
    for drone in range(count):
        shared=np.zeros(8)
        for j in range(8):
            shared[j]=sum(n[k] for k in range(8) if k!=j and np.linalg.norm(entries[j]-entries[k])<48.)
        values=marginal(volume,cost,n,scale,shared)
        chosen=int(np.argmax(values))
        assignment.append(chosen);rows.append(values.tolist());n[chosen]+=1
    return assignment,n.astype(int).tolist(),rows


class ExplorationCoordinator:
    PERIOD=24
    TTL=480
    FADE=360.
    ROLE_HOLD=144
    DIRECTION_BONUS=300.
    DUPLICATE_PENALTY=170.

    def __init__(self,owner):
        self.d=owner;self.id=int(owner.identifier);self.n=owner._team_size
        self.birth=None;self.opening=None;self.role=None;self.role_since=-10000
        self.last_publish=-10000;self.last_task=None;self.last_known=0;self.last_refresh=-10000
        self.observation=None;self.volume=None;self.centers=None;self.geometry_origin=None
        self.events=[];self.rank_events=[];self.snapshots=[];self.counts=Counter()
        self.last_direct=np.zeros(8,int);self.last_peer_versions={}
        self.known_progress=0;self.remaining=None
        self.last_result=None;self.last_local=0

    def log(self,event,now,**values):
        self.events.append(dict(step=int(now),event=event,**values));self.counts[event]+=1

    def geometry(self,origin,state=None):
        g=self.d.grid
        xx=g.cx;yy=g.cy
        points=np.column_stack((xx.ravel(),yy.ravel()));labels=sectors(points,origin)
        res=g.p.resolution
        wx=np.maximum(0.,np.minimum(xx+res/2,g.width/2)-np.maximum(xx-res/2,-g.width/2))
        wy=np.maximum(0.,np.minimum(yy+res/2,g.height/2)-np.maximum(yy-res/2,-g.height/2))
        weights=(wx*wy).ravel()
        if state is not None:weights*=state.ravel()==0
        volume=np.bincount(labels,weights=weights,minlength=8).astype(float)
        centers=[]
        for j in range(8):
            mask=(labels==j)&(weights>0)
            centers.append(np.average(points[mask],axis=0,weights=weights[mask]) if mask.any()
                           else np.asarray(origin)+VECTORS[j]*g.p.resolution)
        return volume,np.asarray(centers)

    def opening_plan(self,obs,now,angles):
        origin=np.round(np.asarray(obs.position),1)
        volume,centers=self.geometry(origin)
        # Before F1 has published facts there are no fact-map Frontiers. Use
        # only short straight entries certified by the CURRENT measured fan.
        # These are cost probes, never injected as navigation/map targets.
        probes=[]
        for angle in ANGLES:
            gap=np.abs((angles+obs.heading-angle+math.pi)%(2*math.pi)-math.pi)
            mask=(gap<=math.pi/10)&np.isfinite(obs.lidar)
            clearance=float(np.min(obs.lidar[mask])) if mask.any() else 0.
            length=min(64.,max(0.,clearance-25.))
            if length>=12.:probes.append((origin+length*np.array([math.cos(angle),math.sin(angle)]),length))
        if not probes:
            assignment,counts,steps=allocate(volume,np.zeros(8),np.tile(origin,(8,1)),self.n,64.)
            return dict(id=f'opening:{self.id}:{now}',creator=self.id,created=int(now),origin=origin.tolist(),
                V=volume.tolist(),C=[0.]*8,entries=[origin.tolist()]*8,
                assignment=assignment,counts=counts,marginals=steps,
                cost_basis='NO_VISIBLE_ENTRY_PRIOR_ONLY')
        entries=[];cost=[]
        for j in range(8):
            point,length=min(probes,key=lambda q:(np.linalg.norm(q[0]-centers[j]),q[1]))
            entries.append(point);cost.append(length)
        assignment,counts,steps=allocate(volume,np.array(cost),np.array(entries),self.n,64.)
        return dict(id=f'opening:{self.id}:{now}',creator=self.id,created=int(now),origin=origin.tolist(),
            V=np.round(volume,2).tolist(),C=np.round(cost,2).tolist(),entries=np.round(entries,1).tolist(),
            assignment=assignment,counts=counts,marginals=steps,cost_basis='MEASURED_FREE_STRAIGHT_ENTRY')

    def peer_claims(self,now):
        peers={}
        for row in self.d.source_network.claims.values():
            if row.get('kind')!=KIND:continue
            peer=row.get('owner')
            if type(peer) is not int or not 0<=peer<self.n or peer==self.id:continue
            if not 0<=row.get('created',now+1)<=now<row.get('expires',0):continue
            if not (isinstance(row.get('birth'),(list,tuple)) and len(row['birth'])==2):continue
            if not np.isfinite(row['birth']).all():continue
            old=peers.get(peer)
            if old is None or row['version']>old['version']:peers[peer]=row
        return peers

    def observe(self,obs,now,angles):
        self.observation=obs
        if obs.position is None or obs.heading is None or obs.lidar is None:return
        if self.birth is None:
            self.birth=np.round(np.asarray(obs.position),1)
            self.opening=self.opening_plan(obs,now,angles)
            self.role=int(self.opening['assignment'][self.id]);self.role_since=now
            self.log('opening_local',now,birth=self.birth.tolist(),plan=self.opening)
        peers=self.peer_claims(now)
        choices=[self.opening]
        for row in peers.values():
            plan=row.get('opening')
            if (isinstance(plan,dict) and type(plan.get('creator')) is int
                    and 0<=plan['creator']<self.n and len(plan.get('assignment',()))==self.n
                    and len(plan.get('origin',()))==2 and np.isfinite(plan['origin']).all()
                    and all(type(j) is int and 0<=j<8 for j in plan['assignment'])):
                choices.append(plan)
        selected=min(choices,key=lambda p:(p['creator'],p['created'],p['id']))
        if selected['id']!=self.opening['id']:
            self.opening=selected
            # Startup agreement happens through real received claims. Never
            # cancel an accepted mission to enforce a newly received plan.
            if now<144:
                self.role=int(selected['assignment'][self.id]);self.role_since=now
            self.geometry_origin=None
            self.log('opening_adopted',now,plan=selected,received_owners=sorted(peers))
        if now-self.last_refresh>=48:
            self.last_refresh=now
            self.known_progress=max(0,self.d.grid.local_new-self.last_local)
            self.last_local=self.d.grid.local_new
            self.last_known=self.d.grid.known_count
        versions={i:r['version'] for i,r in peers.items()}
        if versions!=self.last_peer_versions:
            self.counts['received_intent_updates']+=sum(v!=self.last_peer_versions.get(i) for i,v in versions.items())
            self.last_peer_versions=versions

    def publish(self,now):
        if self.birth is None:return
        active=self.d.missions.active;task=None if active is None else active.task
        key=None if task is None else task.key
        if key!=self.last_task:
            previous=self.d.missions.records.get(self.last_task)
            self.last_result=None if previous is None else dict(task=self.last_task,
                state=previous.status,reason=previous.reason,step=int(now))
            self.log('actual_task',now,key=key,kind=None if task is None else task.kind,
                target=None if task is None else task.target,direction=NAMES[self.role],
                previous=self.last_task,previous_status=None if previous is None else previous.status,
                previous_reason=None if previous is None else previous.reason)
            self.last_task=key
        if now-self.last_publish<self.PERIOD:return
        self.last_publish=now
        context=getattr(self.d.motion,'context',None)
        remaining=None if context is None else context.get('remaining')
        self.remaining=float(remaining) if remaining is not None and math.isfinite(remaining) else None
        self.d.source_network.claims[f'exploration:{self.id}']=dict(
            id=f'exploration:{self.id}',kind=KIND,owner=self.id,created=int(now),expires=int(now+self.TTL),version=int(now),
            birth=self.birth.tolist(),opening=self.opening,role=int(self.role),
            task=key,phase='idle' if task is None else task.kind,
            target=None if task is None else list(map(float,task.target)),
            state='released' if task is None else active.status,
            progress=int(self.known_progress),remaining=self.remaining,last_result=self.last_result)

    def workloads(self,planner,candidates,search,position):
        origin=np.asarray(self.opening['origin'])
        # Every ranking is already a bounded original Frontier search. Reuse
        # that snapshot and its one BFS; no second regional map or route search.
        volume,centers=self.geometry(origin,planner.snapshot.state)
        cells=list(candidates);points=np.asarray([planner.snapshot.world(c) for c in cells])
        labels=sectors(points,origin)
        cost=np.array([search[0][c]*planner.snapshot.resolution for c in cells],float)
        unique=[len({candidates[c][1] for c,l in zip(cells,labels) if l==j}) for j in range(8)]
        entry_cost=[];entries=[];direct=[];proxy=[]
        for j in range(8):
            ids=np.flatnonzero(labels==j)
            direct.append(len(ids))
            if len(ids):chosen=min(ids,key=lambda i:(cost[i],cells[i]));proxy.append(False)
            else:
                chosen=min(range(len(cells)),key=lambda i:(np.linalg.norm(points[i]-centers[j]),cost[i],cells[i]));proxy.append(True)
            entries.append(points[chosen]);entry_cost.append(cost[chosen])
        # Obstacle/unknown correction is based on actually supported frontiers.
        # A shadowed direction keeps a reduced potential prior, never fake FREE.
        effective=volume*np.where(np.asarray(direct)>0,1.,.4)
        effective+=np.asarray(unique)*32.*planner.snapshot.resolution**2
        self.volume=effective;self.centers=centers
        return cells,points,labels,cost,np.asarray(entry_cost),np.asarray(entries),np.asarray(direct),proxy

    def rank(self,planner,candidates,search,position,now):
        if self.opening is None or not candidates:return candidates
        cells,points,labels,cost,entry_cost,entries,direct,proxy=self.workloads(planner,candidates,search,position)
        peers=self.peer_claims(now);staff=np.zeros(8)
        for peer in range(self.n):
            if peer==self.id:continue
            row=peers.get(peer)
            if row is not None:
                age=now-row['created'];weight=max(0.,1.-age/self.FADE)
                role=row.get('role')
                if type(role) is int and 0<=role<8:
                    staff[role]+=weight*(1. if row.get('phase')=='frontier' else .25)
            elif now<240:
                staff[self.opening['assignment'][peer]]+=max(0.,1.-max(0,now-120)/120.)
        scale=max(64.,.12*math.sqrt(self.d.grid.width*self.d.grid.height))
        shared=np.array([sum(staff[k] for k in range(8) if k!=j and np.linalg.norm(entries[j]-entries[k])<48.) for j in range(8)])
        values=marginal(self.volume,entry_cost,staff,scale,shared)
        best=int(np.argmax(values));old=int(self.role)
        opened=bool(np.any((direct>0)&(self.last_direct==0)))
        exhausted=self.volume[old]<=self.d.grid.p.resolution**2*32
        communicated=any(now-r['created']<=72 for r in peers.values())
        if (now-self.role_since>=self.ROLE_HOLD and (communicated or opened or exhausted)
                and (values[best]>1.3*values[old] or exhausted) and best!=old):
            self.role=best;self.role_since=now
            self.log('direction_changed',now,old=NAMES[old],new=NAMES[best],
                marginal_stay=float(values[old]),marginal_switch=float(values[best]),
                reason='work_exhausted' if exhausted else 'new_route' if opened else 'received_staffing',staff=staff.tolist())
        self.last_direct=direct.copy();role=int(self.role)
        destination=self.centers[role]
        progress=(np.linalg.norm(np.asarray(position)-destination)-np.linalg.norm(points-destination,axis=1))/np.maximum(32.,cost)
        direct_role=(labels==role)
        advance=bool(np.any(progress>0.) or direct_role.any())
        # Different slots within a computed multi-drone direction share work
        # without pretending that their local region IDs describe the same task.
        allocation=self.opening['assignment'];members=[i for i,j in enumerate(allocation) if j==role]
        offset=0.
        if self.id in members:
            offset=(members.index(self.id)-(len(members)-1)/2)*math.pi/4/max(1,len(members))
        vector=np.array([math.cos(ANGLES[role]+offset),math.sin(ANGLES[role]+offset)])
        deltas=points-np.asarray(self.opening['origin']);norm=np.maximum(16.,np.linalg.norm(deltas,axis=1))
        alignment=(deltas @ vector)/norm
        bonus=self.DIRECTION_BONUS*(.7*np.clip(progress,-1.,1.)+.3*alignment)+70.*direct_role
        if not advance:
            bonus[:]=0.;self.counts['no_directional_task_fallback']+=1
        duplicate=np.zeros(len(cells))
        for peer,row in peers.items():
            if row.get('phase')!='frontier' or row.get('state') not in ('active','paused'):continue
            target=row.get('target')
            if target is None or len(target)!=2 or not np.isfinite(target).all():continue
            strength=max(0.,1.-(now-row['created'])/self.FADE)*(1. if peer<self.id else .35)
            duplicate+=self.DUPLICATE_PENALTY*strength*np.maximum(0.,1.-np.linalg.norm(points-target,axis=1)/96.)
        original=max(cells,key=lambda c:(candidates[c][0],-c[0],-c[1]))
        ranked={c:(float(candidates[c][0]+bonus[i]-duplicate[i]),candidates[c][1]) for i,c in enumerate(cells)}
        selected=max(cells,key=lambda c:(ranked[c][0],-c[0],-c[1]))
        self.counts['rankings']+=1;self.counts['changed_frontier']+=int(selected!=original)
        self.rank_events.append(dict(step=int(now),direction=NAMES[role],original=planner.snapshot.world(original),
            selected=planner.snapshot.world(selected),changed=selected!=original,candidate_count=len(cells),
            all_candidates_preserved=set(ranked)==set(candidates),proxy=bool(proxy[role]),
            selected_direction=NAMES[int(sectors(np.asarray(planner.snapshot.world(selected)),self.opening['origin']))],
            V=self.volume.tolist(),C=entry_cost.tolist(),marginal=values.tolist(),staff=staff.tolist(),
            selected_cost=float(cost[cells.index(selected)]),duplicate_penalty=float(duplicate[cells.index(selected)])))
        return ranked
