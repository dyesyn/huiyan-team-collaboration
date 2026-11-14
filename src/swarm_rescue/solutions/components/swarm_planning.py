"""Small joint trajectory search with a reconfigurable, range-limited tree.

Every node owns its state. The logical leader sees only forwarded reports.
No per-agent best action or control force is combined by this planner.
"""
from collections import Counter
import hashlib
import itertools
import json
import math
import cv2
import numpy as np

from swarm_rescue.solutions.components.frontier_planner import (
    GridSnapshot,extract_frontiers,reachable_paths,reconstruct_path)
from swarm_rescue.solutions.components.continuous_tracking import predict_reference,route_reference


def connected(graph):
    if not graph:return False
    reached={0};stack=[0]
    while stack:
        i=stack.pop()
        for j in graph[i]:
            if j not in reached:reached.add(j);stack.append(j)
    return len(reached)==len(graph)


def communication_tree(positions,radius=250.):
    graph=[[] for _ in positions];roots=list(range(len(positions)))
    def root(i):
        while roots[i]!=i:i=roots[i]
        return i
    edges=sorted((float(np.linalg.norm(np.asarray(positions[i])-positions[j])),i,j)
                 for i,j in itertools.combinations(range(len(positions)),2))
    for distance,i,j in edges:
        a,b=root(i),root(j)
        if distance<=radius and a!=b:
            roots[a]=b;graph[i].append(j);graph[j].append(i)
    if not connected(graph):return None
    parent={0:None};stack=[0]
    while stack:
        i=stack.pop(0)
        for j in sorted(graph[i]):
            if j not in parent:parent[j]=i;stack.append(j)
    return parent


def joint_search(reports,now,team_size,range_limit=250.):
    """Reject static/pair collision and disconnected predictions before gain."""
    if sorted(reports)!=list(range(team_size)):return None,dict(reason='missing_members',tested=0)
    rr=[reports[i] for i in range(team_size)]
    if any(not 0<=now-r['stamp']<=16 for r in rr):return None,dict(reason='stale_members',tested=0)
    if any(not 0<=now-r.get('candidate_stamp',r['stamp'])<=28 for r in rr):
        return None,dict(reason='stale_candidate_forecast',tested=0)
    banks=[r['candidates'][:4] for r in rr]
    if any(not b for b in banks):return None,dict(reason='missing_candidates',tested=0)
    pair={};times=range(19)
    for i,j in itertools.combinations(range(team_size),2):
        for a,ca in enumerate(banks[i]):
            for b,cb in enumerate(banks[j]):
                ia=np.arange(19)+now-rr[i].get('candidate_stamp',rr[i]['stamp'])
                ib=np.arange(19)+now-rr[j].get('candidate_stamp',rr[j]['stamp'])
                if ia[-1]>=len(ca['prediction']) or ib[-1]>=len(cb['prediction']):
                    pair[i,j,a,b]=(False,np.zeros(19,bool));continue
                pa=np.asarray(ca['prediction'])[ia];pb=np.asarray(cb['prediction'])[ib]
                distance=np.linalg.norm(pa-pb,axis=1)
                margin=24.+min(24.,2.8*max(now-rr[i]['stamp'],now-rr[j]['stamp']))
                pair[i,j,a,b]=(bool(np.all(distance>=29.)),distance<=range_limit-margin)
    best=None;feasible=[];tested=admissible=collision_rejected=network_rejected=0
    for choice in itertools.product(*(range(len(b)) for b in banks)):
        tested+=1;selected=[banks[i][choice[i]] for i in range(team_size)]
        if any(not c.get('feasible',False) for c in selected):collision_rejected+=1;continue
        edges=[];safe=True
        for i,j in itertools.combinations(range(team_size),2):
            ok,links=pair[i,j,choice[i],choice[j]]
            if not ok:safe=False;break
            edges.append((i,j,links))
        if not safe:collision_rejected+=1;continue
        for t in times:
            graph=[[] for _ in rr]
            for i,j,links in edges:
                if links[t]:graph[i].append(j);graph[j].append(i)
            if not connected(graph):safe=False;break
        if not safe:network_rejected+=1;continue
        admissible+=1;bits=0
        for c in selected:bits|=int(c['gain_bits'],16)
        gain=bits.bit_count();cost=sum(c['cost'] for c in selected)
        changes=sum(c['changed'] for c in selected)
        # Union gain is primary; within two query cells prefer stability/cost.
        advance=sum(max(0.,float(c.get('arc_progress',[0.]*len(c['prediction']))[
            18+now-rr[i].get('candidate_stamp',rr[i]['stamp'])])-
            float(c.get('arc_progress',[0.]*len(c['prediction']))[
            now-rr[i].get('candidate_stamp',rr[i]['stamp'])])) for i,c in enumerate(selected))
        feasible.append((gain,changes,cost,selected,advance))
    if feasible:
        maximum_gain=max(v[0] for v in feasible)
        best=min((v for v in feasible if v[0]>=maximum_gain-2),key=lambda v:(v[2],v[1],-v[4],-v[0]))
    diagnostics=dict(tested=tested,admissible=admissible,collision_rejected=collision_rejected,
                     network_rejected=network_rejected,reason='admitted' if best else 'no_feasible_joint')
    if best is None:return None,diagnostics
    assignments={str(i):c for i,c in enumerate(best[3])}
    parent=communication_tree([c['prediction'][now-rr[i].get('candidate_stamp',rr[i]['stamp'])]
                               for i,c in enumerate(best[3])],250.)
    diagnostics.update(gain=best[0],maximum_gain=maximum_gain,changes=best[1],cost=best[2],
                       route_advance=best[4],tree=parent)
    return assignments,diagnostics


class CandidatePlanner:
    def __init__(self,owner):
        self.d=owner;self.snapshot=None;self.walk=None;self.search=None
        self.last_map=-999;self.target=None;self.target_since=-999;self.failed={}
        self.path=[];self.key=None;self.counts=Counter();self.last={};self.events=[]
        self.active_kind=None

    def refresh(self,grid,position,now):
        state=np.array(grid.state,copy=True)
        if hasattr(grid,'nonwall'):state[grid.nonwall.mask]=3
        if hasattr(self.d,'wall_review'):state[(state==2)&self.d.wall_review.mask]=1
        state.setflags(write=False)
        self.snapshot=GridSnapshot(state,float(grid.p.resolution),grid.width,grid.height)
        pixels=cv2.distanceTransform(((state!=2)&(state!=3)).astype(np.uint8),cv2.DIST_L2,5)
        distance=np.minimum(pixels,max(state.shape)+1)*grid.p.resolution
        self.walk=(state==1)&(distance>=18.)
        self.distance=distance
        cell=self.snapshot.cell(position);safe=np.argwhere(self.walk)
        if cell is None or not len(safe):self.search=None;return
        if not self.walk[cell]:
            world=np.column_stack(((safe[:,1]+.5)*grid.p.resolution-grid.width/2,
                                   grid.height/2-(safe[:,0]+.5)*grid.p.resolution))
            k=int(np.argmin(np.linalg.norm(world-np.asarray(position),axis=1)))
            if np.linalg.norm(world[k]-position)>48:self.search=None;return
            cell=tuple(map(int,safe[k]))
        self.search=reachable_paths(self.walk,cell,50000);self.last_map=now

    def route(self,target,position):
        if self.search is None:return None
        cell=self.snapshot.cell(target)
        if cell is None:return None
        if self.search[0][cell]<0:
            safe=np.argwhere(self.search[0]>=0)
            if not len(safe):return None
            k=int(np.argmin(np.linalg.norm(safe-np.asarray(cell),axis=1)))
            if np.linalg.norm(safe[k]-cell)*self.snapshot.resolution>56:return None
            cell=tuple(map(int,safe[k]))
        cells=reconstruct_path(self.search,cell)
        if not cells:return None
        path=[tuple(map(float,position))]+[self.snapshot.world(c) for c in cells]
        # Keep bends, not every 8px cell. Reference geometry stays on the path.
        result=[path[0]]
        for i in range(1,len(path)-1):
            a=np.asarray(path[i])-path[i-1];b=np.asarray(path[i+1])-path[i]
            if abs(float(a[0]*b[1]-a[1]*b[0]))>1e-6:result.append(path[i])
        result.append(path[-1]);return result

    def gain_bits(self,path,cloud):
        if self.snapshot is None:return '0'
        state=self.snapshot.state;res=self.snapshot.resolution
        query=24.;cols=math.ceil(self.d.grid.width/query);rows=math.ceil(self.d.grid.height/query)
        centres=path[::max(1,len(path)//3)]+[path[-1]];bits=0
        for point in centres:
            cr=int((self.d.grid.height/2-point[1])/query);cc=int((point[0]+self.d.grid.width/2)/query)
            for r in range(max(0,cr-5),min(rows,cr+6)):
                for c in range(max(0,cc-5),min(cols,cc+6)):
                    target=np.array([(c+.5)*query-self.d.grid.width/2,self.d.grid.height/2-(r+.5)*query])
                    if np.linalg.norm(target-point)>144:continue
                    samples=np.linspace(point,target,max(2,int(np.linalg.norm(target-point)/res)+1))
                    rr=np.clip(((self.d.grid.height/2-samples[:,1])/res).astype(int),0,state.shape[0]-1)
                    co=np.clip(((samples[:,0]+self.d.grid.width/2)/res).astype(int),0,state.shape[1]-1)
                    if np.any((state[rr[:-1],co[:-1]]==2)|(state[rr[:-1],co[:-1]]==3)):continue
                    unexplained=getattr(self.d.holes,'query_unexplained',None)
                    if unexplained is not None and unexplained[rr[-1],co[-1]]:bits|=1<<(r*cols+c)
        return format(bits,'x')

    def candidates(self,state,now,cloud,holes,hits=(),placement=None,reports=None):
        d=self.d;position=np.asarray(state[:2]);self.refresh(d.grid,position,now)
        hold=dict(key='hold',target=position.tolist(),path=[position.tolist()],cost=0.,changed=False,kind='hold')
        proposed=[]
        if placement is not None:
            # Wall-surface targets use live obstacle risk in the sole executor.
            proposed=[dict(key=placement.key,target=list(placement.target),path=[position.tolist(),list(placement.target)],
                           cost=float(np.linalg.norm(position-placement.target)),changed=False,kind='placement')]
        elif self.search is not None:
            if (self.target is not None and self.active_kind!='hold'
                and self.failed.get(tuple(self.target),-1)<now):
                path=self.route(self.target,position)
                if path:proposed.append(dict(key=self.key,target=list(self.target),path=path,
                    cost=sum(math.dist(a,b) for a,b in zip(path,path[1:])),changed=False,kind='explore'))
            stable=bool(proposed and now-self.target_since<48 and np.linalg.norm(position-self.target)>24)
            choices=[]
            if not stable:
                for frontier in extract_frontiers(d.grid.state):
                    centre=np.mean(frontier.cells,axis=0);cell=tuple(map(int,frontier.cells[int(np.argmin(np.linalg.norm(frontier.cells-centre,axis=1)))]))
                    target=self.snapshot.world(cell);path=self.route(target,position)
                    if path and math.dist(path[-1],position)>32:
                        cost=sum(math.dist(a,b) for a,b in zip(path,path[1:]));choices.append((len(frontier.cells)/max(32.,cost),path))
                for hole in holes.get('holes',())[:2]:
                    path=self.route(hole['position'],position)
                    if path and math.dist(path[-1],position)>32:choices.append((hole['area']/max(1.,sum(math.dist(a,b) for a,b in zip(path,path[1:])))/256,path))
                for _,path in sorted(choices,key=lambda q:q[0],reverse=True):
                    target=tuple(path[-1])
                    if self.failed.get(target,-1)>=now or any(math.dist(target,c['target'])<48 for c in proposed):continue
                    proposed.append(dict(key=f'branch:{int(target[0])}:{int(target[1])}',target=list(target),path=path,
                        cost=sum(math.dist(a,b) for a,b in zip(path,path[1:])),changed=True,kind='explore'))
                    if len(proposed)>=3:break
            # A map-feasible adjustment may replace a low-value branch; no
            # separate relay controller is allowed to override its joint choice.
            if reports:
                peers=[r['position'] for i,r in reports.items() if i!=int(d.identifier)]
                if peers:
                    target=np.mean(peers,axis=0);path=self.route(target,position)
                    if path and math.dist(path[-1],position)>32:
                        proposed=proposed[:2]
                        proposed.append(dict(key='relay-adjust',target=list(path[-1]),path=path,
                            cost=sum(math.dist(a,b) for a,b in zip(path,path[1:])),changed=True,kind='relay'))
            # A common advance is an option in the joint search, not a force
            # or an obligation to follow D0. Safe alternate branches remain.
            leader=(reports or {}).get(0,{})
            direction=leader.get('primary_direction')
            if direction is None and d.swarm.proposal is not None:
                direction=d.swarm.proposal.get('primary_direction')
            if direction is not None and np.linalg.norm(direction)>1:
                vector=np.asarray(direction)/np.linalg.norm(direction)
                path=self.route(position+96*vector,position)
                if path and math.dist(path[-1],position)>32:
                    advance=dict(key='team-advance',target=list(path[-1]),path=path,
                        cost=sum(math.dist(a,b) for a,b in zip(path,path[1:])),changed=True,kind='advance')
                    proposed=proposed[:2]+[advance]
        if not proposed:
            # Explicit missing-route recovery from live measured free corridors.
            # These points are intentions only, never written into the map.
            for angle in (state[4],state[4]+math.pi/2,state[4]-math.pi/2,state[4]+math.pi):
                target=position+56*np.array([math.cos(angle),math.sin(angle)])
                segment=np.linspace(position,target,12)
                if len(hits) and min(float(np.min(np.linalg.norm(np.asarray(hits)-p,axis=1))) for p in segment)<18:continue
                cell=self.snapshot.cell(target) if self.snapshot is not None else None
                if cell is None or self.snapshot.state[cell] in (2,3):continue
                proposed.append(dict(key=f'local-corridor:{round(angle,1)}',target=target.tolist(),
                    path=[position.tolist(),target.tolist()],cost=56.,changed=True,kind='recovery'))
                if len(proposed)>=3:break
        bank=proposed[:3]+[hold]
        for candidate in bank:
            # 16-step relay age + 12-step generation cadence + 18-step joint
            # horizon requires 46 future samples, not merely 18 or 36.
            prediction=predict_reference(state,candidate['path'],speed=1.8 if candidate['kind']=='placement' else 2.5,horizon=48,
                                         executor=d.motion,hits=hits,links=d.swarm.tree_links(state,now))
            candidate['prediction']=prediction
            # Terminal views are explicitly future potential along the supplied
            # executable route. They never create points or completion credit.
            candidate['gain_bits']=self.gain_bits(candidate['path'],cloud)
            remaining=[route_reference(np.asarray(p),candidate['path'])[1] for p in prediction]
            candidate['arc_progress']=[round(max(0.,remaining[0]-r),2) for r in remaining]
            candidate['feasible']=True
            if len(hits) and candidate['kind']!='hold':
                clear=np.min(np.linalg.norm(np.asarray(prediction)[:,None,:]-np.asarray(hits)[None,:,:],axis=2),axis=1)
                # Initially uncertain overlap may be exited, never rewarded
                # by a fictitious projection or deeper predicted penetration.
                if np.min(clear)<min(14.,float(clear[0]))-.5:candidate['feasible']=False
            if self.snapshot is not None and candidate['kind'] not in ('hold','placement'):
                for point in prediction[1:]:
                    cell=self.snapshot.cell(point)
                    if cell is None or self.snapshot.state[cell] in (2,3):candidate['feasible']=False;break
            candidate['path']=candidate['path'][:64]
        self.last=dict(step=now,candidates=len(bank));return bank

    def accept(self,candidate,now):
        # A joint pause or a temporary relay must not erase a worker's held
        # exploration intent and force a new local-gain assignment next cycle.
        if candidate['kind'] in ('hold','relay','placement'):return
        target=tuple(candidate['target'])
        if self.target!=target:self.target_since=now;self.counts['target_changes']+=1
        self.target=target;self.key=candidate['key'];self.path=candidate['path']
        self.active_kind=candidate['kind']

    def invalidate(self,now,reason):
        if self.target is not None:self.failed[tuple(self.target)]=now+96
        self.events.append(dict(step=now,event='replan',reason=reason,key=self.key))
        self.target=None;self.key=None;self.path=[];self.counts['replans']+=1
