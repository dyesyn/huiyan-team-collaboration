"""Bounded time-ordered data-mule plans on the native mobility/radio interfaces.

References: FilipKlaesson/cops graph.py (transition vs connectivity edges),
constr_flow.py (carrier-backed temporal flow), problem.py (source/sink plans).
This is a project-specific depth-two enumeration, not a port of its MILP solver.
Only received reports, own safe BFS and original-source fusion receipts are used.
"""
import itertools,math
from collections import deque
import numpy as np
from swarm_rescue.solutions.components.source_group_radio import SourceGroupRadio,digest
from swarm_rescue.solutions.components.timed_group_network import TimedGroupNetwork
from swarm_rescue.solutions.components.autonomous_return import AutonomousReturn
from swarm_rescue.solutions.components.frontier_planner import reachable_paths
from swarm_rescue.solutions.components.mission_manager import NavigationTask,TERMINAL
from swarm_rescue.solutions.components.marginal_finish import time_score


class CollectionNetwork(TimedGroupNetwork):
    def __init__(self,d):
        super().__init__(d);self.collection_log=[]

    def decorate_context(self,context,now):
        super().decorate_context(context,now)
        context['event_tiles']=0 if self.id not in self.d.radio.events else self.d.radio.events[self.id][1]

    def decorate_group(self,body,now):
        super().decorate_group(body,now)
        body['collection']=self.schedule(body,now)

    def schedule(self,body,now):
        """Enumerate sink + depth-two arborescences, then schedule leaf-first.

        Each contact has exactly two participants. Capacity and transit between
        successive contacts are included; unrelated carriers need not gather.
        Shared plans are executable only after the existing group-body ACK.
        """
        d=self.d;g=d.grid;p=d.planner;members=body['members'];W=d.marginal_finish.window
        if p.snapshot is None or p.walkable is None:return None
        walk=p.walkable;safe=np.argwhere(walk)
        if not len(safe):return None
        world=np.column_stack((g.cx[safe[:,0],safe[:,1]],g.cy[safe[:,0],safe[:,1]]))
        nearest=lambda point:tuple(safe[int(np.argmin(np.linalg.norm(world-np.asarray(point),axis=1)))])
        searches={};positions={};starts={}
        for i in members:
            point=self.peers[i]['position'];cell=nearest(point)
            if math.dist(p.snapshot.world(cell),point)>64:return None
            s=reachable_paths(walk,cell,p.p.max_expansions)
            if s is None:return None
            searches[i]=s[0];positions[i]=point;starts[i]=cell
        edges={};speed=max(1.,d.p.cruise_speed)
        for a,b in itertools.permutations(members,2):
            da=searches[a][safe[:,0],safe[:,1]];db=searches[b][safe[:,0],safe[:,1]]
            valid=(da>=0)&(db>=0)
            if not valid.any():continue
            # Among known safe points, jointly minimize movement to real radio
            # contact. No Euclidean path is substituted for a BFS distance.
            mid=(np.asarray(positions[a])+positions[b])/2
            cost=np.where(valid,np.maximum(da,db)+.15*(da+db)+.01*np.linalg.norm(world-mid,axis=1),np.inf)
            k=int(np.argmin(cost));cell=tuple(safe[k]);target=tuple(map(float,world[k]))
            travel=1.4*max(float(da[k]),float(db[k]))*g.p.resolution/speed
            edges[a,b]=dict(target=target,cell=cell,travel=travel,cost=float(da[k]+db[k])*g.p.resolution/speed)
        plans=[self.peers[i].get('time_plan') for i in members];plans=[x for x in plans if x]
        if not plans:return None
        finish=min(x['nominal'] for x in plans)-W/2
        finish=min(finish,.93*(d._misc_data.max_timestep_limit or finish)-24)
        # Transmission rate is the native packet capacity, not unconstrained
        # instantaneous sharing. Reserve future observed tiles using public size.
        expected=max([self.peers[i].get('event_tiles',0) for i in members]+[g.tile_rows*g.tile_cols/max(1,len(members))])
        transfer=int(np.clip(math.ceil(expected/max(1,d.p.packet_tiles))*d.p.burst_period+24,36,2*W))
        best=None;meeting_search={}
        for sink in members:
            others=[i for i in members if i!=sink]
            for choices in itertools.product(*[[j for j in members if j!=i] for i in others]):
                parent=dict(zip(others,choices));depth={sink:0};valid=True
                for i in others:
                    path=[i];j=i
                    while j!=sink and len(path)<=3:
                        j=parent.get(j,sink)
                        if j in path:break
                        path.append(j)
                    if j!=sink or len(path)>3:valid=False;break
                    depth[i]=len(path)-1
                if not valid or any((i,parent[i]) not in edges for i in others):continue
                order=sorted(others,key=lambda i:(-depth[i],i))
                # Sequential two-agent windows and BFS movement of a carrier
                # from its previous contact impose temporal information order.
                ready=0.;last={};legs=[];movement=0.
                for k,i in enumerate(order):
                    j=parent[i];edge=edges[i,j];transit=edge['travel']
                    for actor in (i,j):
                        if actor in last:
                            oldcell=last[actor]
                            if oldcell not in meeting_search:meeting_search[oldcell]=reachable_paths(walk,oldcell,p.p.max_expansions)
                            s=meeting_search[oldcell]
                            if s is None or s[0][edge['cell']]<0:valid=False;break
                            transit=max(transit,1.4*float(s[0][edge['cell']])*g.p.resolution/speed)
                    if not valid:break
                    # Count forward-carried original sources; no relay creates
                    # its own copy of another source's origin identity.
                    carried=[i]+[x for x in others if x!=i and parent.get(x)==i]
                    capacity=transfer+int((len(carried)-1)*d.p.burst_period*math.ceil(expected/max(1,d.p.packet_tiles)/2))
                    ready+=transit+12
                    legs.append(dict(index=k,sender=i,receiver=j,sources=carried,target=edge['target'],offset=ready,duration=capacity,travel=transit))
                    ready+=capacity;movement+=edge['cost'];last[i]=last[j]=edge['cell']
                if not valid:continue
                start=finish-ready
                if start<now+72:continue
                # Movement/occupation + lost exploration, with a dynamic received
                # information preference. These are proxies, never true Credit.
                burden=sum(max(0,self.peers[i].get('region',0.)) for i in others)
                owned=sum(self.peers[sink]['status']['contribution'])/max(1,g.width*g.height)
                score=movement+.15*ready+W*.05*burden-W*owned
                if best is None or score<best[0]:
                    for leg in legs:
                        leg['window']=[int(start+leg['offset']),int(start+leg['offset']+leg['duration'])]
                        leg.pop('offset')
                        leg['id']=f"{body['id']}:{leg['index']}"
                    best=(score,dict(id=body['id'],generated=now,members=list(members),sink=sink,finish=int(finish),legs=legs,
                        rate=dict(tiles=d.p.packet_tiles,period=d.p.burst_period),meaning='ACKed two-agent windows; leaves before relay-to-sink; actual fusion required'))
        return None if best is None else best[1]

    def observe(self,obs,now):
        super().observe(obs,now)
        if self.context is None:return
        # Plan while still mutually connected, not after separation. Reuse the
        # exact immutable proposal/body ACK machinery; no new all-team barrier.
        members=sorted({self.id}|{i for i,t in self.direct.items() if now-t<=12 and i in self.peers and self.id in self.peers[i]['seen']})
        busy_plan=any(g['body'].get('collection') and now<g['body']['collection']['finish'] and self.id in g['body']['members'] for g in self.groups.values())
        if len(members)<2 or members[0]!=self.id or now-self.last_group<2*self.d.marginal_finish.window or busy_plan:return
        if any(p['body']['coordinator']==self.id and now<p['expires'] for p in self.proposals.values()):return
        self.group_seq+=1;key=f'{self.id}:ic:{self.group_seq}'
        body=dict(id=key,version=1,coordinator=self.id,members=members,created=now,separation_step=now,
            region=dict(center=self.context['position'],radius=190.),departures={str(i):dict(position=self.peers[i]['position'],direction=self.peers[i]['direction'],task=self.peers[i]['task'],report_step=self.peers[i]['step'],declared_versions=self.peers[i]['status']['fused_version']) for i in members})
        self.decorate_group(body,now)
        if body['collection'] is None:return
        self.proposals[key]=dict(body=body,hash=digest(body),expires=now+72);self.acks[key]={self.id};self.last_group=now
        self.log('collection_proposed',now,id=key,members=members,sink=body['collection']['sink'])


class CollectionRadio(SourceGroupRadio):
    """Keep native evidence transport; prioritize genuinely missing cached tiles."""
    def __init__(self,base,network):
        super().__init__(base,network);object.__setattr__(self,'peer_inventory',{})
    def receive(self,messages,now):
        messages=tuple(messages)
        super().receive(messages,now)
        for _,m in messages:
            if isinstance(m,tuple) and len(m)==10 and m[0]=='team-v2' and self.base.received_seq.get(m[1])==m[2]:
                self.peer_inventory[m[1]]=(now,{pub:(ver,mask) for pub,ver,total,mask in m[5]})
    def prepare(self,now,*a,**kw):
        flow=self.network.d.return_flow;active=getattr(flow,'active',None)
        if active is not None:
            peer=active['receiver'];recent=self.peer_inventory.get(peer)
            if recent is not None and now-recent[0]<=24:
                inv=recent[1]
                def key(t):
                    pub,ver,tid=t;seen=inv.get(pub)
                    missing=seen is None or seen[0]!=ver or not ((seen[1]>>tid)&1)
                    # Native publisher inventory is a send scheduler hint only,
                    # never an original-source delivery certificate.
                    return (not missing,pub==self.network.id)
                self.base.pending=deque(sorted(self.base.pending,key=key))
        super().prepare(now,*a,**kw)


class CollectionFlow(AutonomousReturn):
    def __init__(self,d,n):
        super().__init__(d,n);self.contract=None;self.done=set();self.leg_base={};self.progress={};self.gate_start=None

    def public_plan(self,now):
        a=self.active
        if a is None:return None
        return dict(id=a['request'],origin=self.id,generated=now,expires=a['expires'],state=self.state,
            receiver=a['receiver'],candidate=a['sink'],target=a['route']['target'],expected_contact=a['window'][0],
            delivery_eta=a['window'][1],route_valid=True,benefit_proxy=a['benefit_proxy'],source_version=self.store.local_version,started=a['started'],kind='INFORMATION_CONSISTENT')

    def close_leg(self,now,reason):
        a=self.active
        if a is None:return
        partial=bool(a.get('fused_sources'))
        if a['key'] is not None:self.d.missions.finish(a['key'],now,'succeeded' if partial else 'cancelled',reason)
        self.finished.append({**a,'ended':now,'success':partial,'reason':reason,'delivery_scope':'RELAY_DELIVERED_PARTIAL' if partial else None})
        self.log('collection_leg_end',now,leg=a['leg_id'],receiver=a['receiver'],sources=sorted(a.get('fused_sources',[])),reason=reason,partial=partial)
        self.done.add(a['leg_id']);self.active=None;self.transition('EXPLORE',now,reason)

    def update(self,obs,now):
        self.delivery_ack(now)
        if now>=self.next_update:
            self.next_update=now+24
            self.forecast.update(now,self.d._misc_data.max_timestep_limit or now+1000,self.d.marginal_finish.last,self.d.grid.known_count,self.d.grid.cell_count,self.d.carried_bombs_count(),list(self.net.plans.values()))
        self.net.observe(obs,now)
        # Install one confirmed plan at a time. Relayed awareness does not make
        # a nonmember an original participant or authorize its movement.
        if self.contract is None or now>self.contract['finish']:
            if self.active is not None:self.close_leg(now,'CONTRACT_ENDED')
            options=[g['body']['collection'] for g in self.net.groups.values() if g['body'].get('collection') and self.id in g['body']['members'] and now<g['body']['collection']['finish']]
            if options:
                self.contract=min(options,key=lambda c:(c['generated'],c['id']))
                self.log('collection_installed',now,id=self.contract['id'],sink=self.contract['sink'],legs=len(self.contract['legs']))
        if self.active is not None:
            a=self.active;leg=a['leg'];peer=a['receiver'];is_receiver=self.id==leg['receiver']
            direct=self.net.direct.get(peer,-9999)
            if now-direct<=12 and direct>=a['started']:
                if a['linked'] is None:
                    a['linked']=now;self.log('collection_contact',now,leg=leg['id'],peer=peer,position=None if obs.position is None else tuple(map(float,obs.position)))
                self.transition('DELIVERY_PENDING',now,'ACTUAL_RADIO_CONTACT')
            for origin in leg['sources']:
                who=self.id if is_receiver else peer
                receipt=self.net.receipts.get(f'{who}:{origin}')
                if receipt is not None and receipt['generated']>=a['started'] and receipt['cells_total']>a['base_cells'].get(origin,0):
                    if origin not in a['fused_sources']:
                        a['fused_sources'].append(origin);self.log('collection_native_fusion',now,leg=leg['id'],origin=origin,receiver=who,original_step=receipt['original_step'],scope='SINK_CANDIDATE_PARTIAL' if who==a['sink'] else 'RELAY_PARTIAL',position=None if obs.position is None else tuple(map(float,obs.position)))
            rec=self.d.missions.records.get(a['key'])
            if now>=a['expires']:self.close_leg(now,'PLANNED_WINDOW_ENDED')
            elif rec is None or rec.status in TERMINAL:self.close_leg(now,'MISSION_'+('MISSING' if rec is None else rec.reason))
        if self.active is None and self.contract is not None:
            pending=[l for l in self.contract['legs'] if self.id in (l['sender'],l['receiver']) and l['id'] not in self.done]
            for leg in pending:
                start,end=leg['window']
                if now>=end:self.done.add(leg['id']);self.log('collection_missed_window',now,leg=leg['id']);continue
                route=self.contact_route(obs,leg,now)
                if route is None:continue
                # Each participant knows the agreed region and time before
                # separation and can depart without a remote recall message.
                depart=start-route['travel_time']-max(24,self.W/2)
                self.time_state=dict(now_step=now,team_finish_nominal=self.contract['finish'],latest_return_step=depart,contact_route=route,meeting_window=leg['window'])
                if now<depart:break
                if self.busy():break
                if now+route['travel_time']+12>=end:
                    self.done.add(leg['id']);self.log('collection_unreachable_in_window',now,leg=leg['id']);continue
                self.start_leg(leg,route,now);break

    def contact_route(self,obs,leg,now):
        p=self.d.planner;g=self.d.grid
        if obs is None or obs.position is None or p.snapshot is None or p.walkable is None:return None
        c=p.snapshot.cell(obs.position);goal=p.snapshot.cell(leg['target'])
        if c is None or goal is None:return None
        # Cache at most one short-lived per-leg BFS result; original path search.
        old=self.progress.get(leg['id'])
        if old is not None and now-old[0]<12:return old[1]
        s=reachable_paths(p.walkable,c,p.p.max_expansions)
        if s is None or s[0][goal]<0:return None
        t=float(s[0][goal])*g.p.resolution/max(1.,self.d.p.cruise_speed)
        route=dict(target=leg['target'],travel_time=1.4*t,path_pC=t,path_debt=t,transfer_time=leg['duration'],window=leg['window'])
        self.progress[leg['id']]=(now,route);return route

    def start_leg(self,leg,route,now):
        peer=leg['receiver'] if self.id==leg['sender'] else leg['sender'];deadline=int(leg['window'][1]);key='ic:'+leg['id']+':'+str(self.id)
        self.d.offer_navigation(NavigationTask(key,'information-consistent','handoff',tuple(leg['target']),160.,route['path_pC']*self.d.p.cruise_speed,
            now,deadline,deadline,interruptible=False,radius=48.,min_hold=12,max_active=deadline-now,success_event='native-fusion-window',failure_conditions=('unreachable','no_progress')))
        base={}
        receiver=leg['receiver']
        for origin in leg['sources']:base[origin]=self.net.receipts.get(f'{receiver}:{origin}',{}).get('cells_total',0)
        value=50.*sum(self.net.peers.get(i,{}).get('status',{}).get('contribution',[0]*self.net.n)[i] for i in leg['sources'])/max(1,self.d.grid.width*self.d.grid.height)
        self.active=dict(request=key,key=key,leg_id=leg['id'],leg=leg,receiver=peer,sink=self.contract['sink'],started=now,expires=deadline,
            window=leg['window'],route=route,base_cells=base,fused_sources=[],linked=None,source_version=self.store.local_version,benefit_proxy=value)
        self.log('collection_task_started',now,leg=leg['id'],peer=peer,sink=self.contract['sink'],window=leg['window'],target=leg['target'],expected_travel=route['travel_time'])
        self.transition('RETURN_CONTACT',now,'ACKED_TIME_ORDERED_COLLECTION_LEG')

    def gate(self,now):
        if self.gate_start is None:self.gate_start=now
        limit=self.d._misc_data.max_timestep_limit;live=[]
        # Only actually confirmed, imminent commitments can hold S1. A distant
        # historical point or an unacknowledged proposal has no waiting power.
        if self.contract is not None:
            for leg in self.contract['legs']:
                if leg['receiver']!=self.id or leg['id'] in self.done:continue
                start,end=leg['window']
                if not now<end<=now+2*self.W:continue
                if self.contact_route(getattr(self.d,'_finish_observation',None),leg,now) is None:continue
                benefit=50.*sum(self.net.peers.get(i,{}).get('status',{}).get('contribution',[0]*self.net.n)[i] for i in leg['sources'])/max(1,self.d.grid.width*self.d.grid.height)
                cost=.1*(time_score(now,limit)-time_score(end,limit))
                if benefit>cost:live.append(leg['id'])
        for intent in self.net.intents.values():
            if now<intent['expires'] and intent['candidate']!=self.id and now-self.net.direct.get(intent['candidate'],-9999)<=24 and intent.get('waiting'):
                live.extend(intent['waiting'])
        wait=bool(live and now-self.gate_start<2*self.W)
        if wait:
            key=f'ic-submit:{self.id}'
            self.net.intents[key]=dict(id=key,created=self.gate_start,expires=self.gate_start+2*self.W,version=now,candidate=self.id,state='PREPARE',waiting=list(set(live)))
        self.log('collection_submit_gate',now,wait=wait,plans=list(set(live)),spent=now-self.gate_start)
        return wait
