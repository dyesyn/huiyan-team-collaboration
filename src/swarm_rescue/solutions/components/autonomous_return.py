"""One high-level return producer, native MissionManager is the sole navigation arbiter.

Facts, probabilities, motion, BFS and original S1 score proxies are untouched.
All peers/plans/receipts here came through successful native wireless reception.
"""
import math
import numpy as np
from swarm_rescue.solutions.components.timed_group_network import support_token
from swarm_rescue.solutions.components.return_timing import FinishForecast,delivery_duration,latest_departure
from swarm_rescue.solutions.components.frontier_planner import reachable_paths
from swarm_rescue.solutions.components.mission_manager import NavigationTask,TERMINAL


def source_requests(status,now,n):
    mid=float(np.median(status['contribution']));out=[]
    for i in range(n):
        stamp=status['source_time'][i];age=None if stamp is None else now-stamp
        branch='FRESH' if age is not None and age<=status['T_fresh'] else ('STALE_LOW' if status['contribution'][i]<=mid else 'STALE_HIGH')
        out.append(dict(origin=i,source_time=stamp,age=age,branch=branch,need=branch!='FRESH',
            contribution=status['contribution'][i],C_mid=mid,T_fresh=status['T_fresh'],freshness='UNKNOWN_STALE' if stamp is None else ('FRESH' if branch=='FRESH' else 'STALE')))
    return out


class AutonomousReturn:
    def __init__(self,d,net):
        self.d=d;self.net=net;self.store=net.store;self.id=net.id;self.W=d.marginal_finish.window
        self.forecast=FinishForecast(self.W);self.time_state={};self.state='EXPLORE'
        self.active=None;self.episode=None;self.events=[];self.decisions=[];self.finished=[]
        self.seq=0;self.next_update=0;self.cooldown=0;self.blacklist={};self.last_contact_check=None
        self.last_effective_delivery=None;self.last_delivered_version=0;self.acknowledged_by={}
        self.return_times=[];self.prepare=None;self.wait_used=0;self.last_gate=None;self.arbitration=[]

    def log(self,event,now,**kw):self.events.append(dict(step=int(now),event=event,**kw))
    def transition(self,state,now,reason,**kw):
        if self.state!=state:self.log('state',now,old=self.state,new=state,reason=reason,**kw)
        self.state=state

    def plan(self,now):
        f=self.forecast.last
        if not f:
            limit=self.d._misc_data.max_timestep_limit or max(2*now,1000)
            f=self.forecast.update(now,limit,{},self.d.grid.known_count,self.d.grid.cell_count,self.d.carried_bombs_count(),[])
        # last now_step is the generation time, not forwarding/serialization time.
        return dict(origin=self.id,generated=f['now_step'],early=f['team_finish_early'],nominal=f['team_finish_nominal'],
            own_early=f['local_early'],own_nominal=f['local_nominal'],version=f['now_step'])

    def public_plan(self,now):
        a=self.active
        if a is None:return None
        return dict(id=a['request'],origin=self.id,generated=a.get('report_step',a['started']),
            expires=a['expires'],state=self.state,receiver=a['receiver'],target=a['route']['target'],
            expected_contact=a['expected_contact'],delivery_eta=a['delivery_eta'],route_valid=True,
            benefit_proxy=a['benefit_proxy'],candidate=a['receiver'],source_version=a['source_version'],
            started=a['started'],last_progress=a.get('last_progress',a['started']),kind=a['kind'])

    def busy(self):
        return any(r.task.kind=='placement' and r.status not in TERMINAL for r in self.d.missions.records.values()) or self.d.pending_pulse is not None or bool(self.d.intents.active(int(self.d.elapsed_timestep)))

    def local_value(self):
        s=self.d.marginal_finish.last
        return max(0.,s.get('map_gain',0.)+s.get('buffer_gain',0.))+s.get('bomb_gain',0.)

    def pending_delay(self,now):
        stamps=list(self.d.grid.pose_pending)
        return max(0.,96-(now-max(stamps))) if stamps else 0.

    def delivery_ack(self,now):
        for r in self.net.receipts.values():
            if r['origin']!=self.id or r['receiver']==self.id:continue
            old=self.acknowledged_by.get(r['receiver'])
            if old is not None and r['generated']<=old['generated']:
                old['tile_tokens']=dict(r.get('tile_tokens',{}));continue
            self.acknowledged_by[r['receiver']]=r.copy()
            self.last_delivered_version=max(self.last_delivered_version,r['fused_version'])
            self.last_effective_delivery=r['generated']
            self.log('fusion_receipt',now,**r)
        # Actual direct communication and data age are separate clocks. Direct
        # metadata is only a contact check, never a content/fusion acknowledgement.
        if self.net.direct:self.last_contact_check=max(self.net.direct.values())

    def source_debt(self):
        own=self.store.values.get(self.id);clocks=self.store.clocks.get(self.id)
        last=max([r['original_step'] for r in self.acknowledged_by.values()],default=-1)
        changed=walls=0
        # A largest received cell version is NOT a full-source ACK. Only an
        # exact native-fused source tile token acknowledges its current content.
        if own is not None:
            for tid in range(self.d.grid.tile_rows*self.d.grid.tile_cols):
                sl=self.d.grid._slice(tid)
                if not self.store.versions[self.id][sl].any():continue
                token=support_token(self.store,self.id,tid)
                delivered=any(r.get('tile_tokens',{}).get(str(tid),[''])[0]==token for r in self.acknowledged_by.values())
                if not delivered:
                    changed+=int(np.count_nonzero(own[sl]));walls+=int(np.count_nonzero(own[sl]==2))
        area=walls*self.d.grid.p.resolution**2
        # This is a delivery opportunity proxy, not Known==Credit. Sender cannot
        # know overlap with the receiver's hidden map; the final audit measures it.
        value=50.*area/max(1,self.d.grid.width*self.d.grid.height)
        return dict(changed_cells=changed,wall_cells=walls,area_proxy=area,value_proxy=value,
            local_version=self.store.local_version,delivered_version=self.last_delivered_version,last_delivered_time=last)

    def contacts(self,now):
        out=[]
        for key,g in self.net.groups.items():
            b=g['body'];tm=b.get('time_protocol')
            if tm is None or self.id not in b['members'] or now>=tm['expires']:continue
            start,end=tm['window'];reliable=tm['reliability']=='AGREED_WINDOW'
            # An accepted timed body, not just a historical point, supplies a
            # bounded meeting opportunity. Nonparticipants never act as members.
            other=[i for i in b['members'] if i!=self.id]
            if not other:continue
            receiver=tm['anchor'] if tm['anchor']!=self.id else max(other,key=lambda i:self.net.peers.get(i,{}).get('step',-1))
            out.append(dict(receiver=receiver,point=b['region']['center'],key='group:'+key,
                window=(start,end),reliable=reliable,stamp=tm['generated'],anchor=tm['anchor']==self.id,
                radius=120. if reliable else 190.))
        for i,p in self.net.peers.items():
            if i==self.id:continue
            age=now-p['step']
            # Older reports remain weak one-attempt search clues, never timed reservations.
            out.append(dict(receiver=i,point=p['position'],key=f'peer:{i}:{p["step"]//self.W}',window=None,
                reliable=now-self.net.direct.get(i,-10000)<=24,stamp=p['step'],anchor=False,radius=190.))
        return out

    def route_options(self,obs,now):
        g=self.d.grid;p=self.d.planner
        if obs.position is None or p.snapshot is None or p.walkable is None:return [],'NO_SAFE_NAVIGATION_SNAPSHOT'
        start=p.snapshot.cell(obs.position)
        if start is None:return [],'NO_SAFE_START'
        search=reachable_paths(p.walkable,start,p.p.max_expansions)
        if search is None:return [],'NO_SAFE_REACHABLE_START'
        cells=np.argwhere(search[0]>=0)
        if not len(cells):return [],'NO_REACHABLE_CELLS'
        xy=np.column_stack((g.cx[cells[:,0],cells[:,1]],g.cy[cells[:,0],cells[:,1]]))
        steps=search[0][cells[:,0],cells[:,1]]*g.p.resolution/max(1.,self.d.p.cruise_speed)
        active=self.d.missions.active;f=None;pF=0.
        if active is not None and active.task.kind=='frontier' and active.status not in TERMINAL:
            f=p.snapshot.cell(active.task.target)
            if f is not None and search[0][f]>=0:pF=float(search[0][f])*g.p.resolution/max(1.,self.d.p.cruise_speed)
            else:f=None
        resume=None if f is None else reachable_paths(p.walkable,f,p.p.max_expansions)
        options=[]
        for c in self.contacts(now):
            if now<self.blacklist.get(c['key'],0):continue
            dist=np.linalg.norm(xy-np.asarray(c['point']),axis=1);ix=np.flatnonzero(dist<=c['radius'])
            if not len(ix):continue
            # Earliest point that can enter 250px radio range, with 60px reserve.
            pick=int(ix[np.argmin(steps[ix]+.05*dist[ix])]);target=tuple(map(float,xy[pick]));cell=tuple(cells[pick])
            travel=float(steps[pick]);CF=0.
            if f is not None:
                if resume is None or resume[0][cell]<0:continue
                CF=float(resume[0][cell])*g.p.resolution/max(1.,self.d.p.cruise_speed)
            debt=max(0.,travel+CF-pF) if f is not None else travel
            # Native event inventory measures real packet work; it is not an ACK.
            event=self.d.radio.events.get(self.id);tiles=0 if event is None else event[1]
            transfer=max(20.,math.ceil(tiles/max(1,self.d.p.packet_tiles))*self.d.p.burst_period)
            transfer=min(2*self.W,transfer)
            wait=0. if c['window'] is None else max(0.,c['window'][0]-(now+1.4*travel))
            reliability=c['reliable'];risk=.15 if reliability else min(.85,.35+(now-c['stamp'])/(6.*self.W))
            relay=0. if self.potential_submitter(c['receiver'],now) else min(2*self.W,travel*.5+self.W/2)
            pending=self.pending_delay(now)
            duration=delivery_duration(1.4*travel,wait,transfer,relay,pending)
            margin=max(24.,self.W/2)+risk*travel
            # No hidden peer lookup: submitter status is a received announcement
            # or the most complete received summary, never an offline best map.
            options.append(dict(**c,target=target,path_pC=travel,path_CF=CF,path_pF=pF,path_debt=debt,
                travel_time=1.4*travel,wait_cost=wait,transfer_time=transfer,relay_time=relay,
                pending_delay=pending,return_margin=margin,delivery_duration=duration,
                task_occupation_cost=min(self.W,pF),failure_risk=risk,return_needed=f is not None,
                route_cost=debt+wait+transfer+relay+risk*travel))
        return options,None if options else 'NO_CREDIBLE_REACHABLE_CONTACT'

    def potential_submitter(self,i,now):
        ready=[x for x in self.net.intents.values() if now<x['expires'] and x.get('state')=='PREPARE']
        if ready:return any(x.get('candidate')==i for x in ready)
        summaries=[(sum(p['status']['contribution']),j) for j,p in self.net.peers.items()]
        return bool(summaries and max(summaries)[1]==i)

    def finish(self,now,reason,success=False,scope=None):
        a=self.active
        if a is None:return
        if a['key'] is not None:self.d.missions.finish(a['key'],now,'succeeded' if success else 'cancelled',reason)
        self.finished.append({**a,'ended':now,'reason':reason,'success':success,'delivery_scope':scope})
        self.log('return_finished',now,request=a['request'],receiver=a['receiver'],started=a['started'],reason=reason,success=success,delivery_scope=scope)
        self.net.results[a['request']]=dict(id=a['request'],created=now,expires=now+2*self.W,version=now,
            state='DELIVERED_PARTIAL' if success else 'UNRESOLVED',origin=self.id,receiver=a['receiver'],scope=scope,reason=reason)
        self.net.return_plans.pop(a['request'],None)
        if not success:self.blacklist[a['route']['key']]=float('inf') # same stale clue cannot restart
        self.active=None;self.cooldown=now+self.W
        self.transition('DELIVERY_CONFIRMED' if success else 'RETURN_FAILED',now,reason,scope=scope)

    def tick_active(self,obs,now):
        a=self.active
        if a is None:return
        record=None if a['key'] is None else self.d.missions.records.get(a['key'])
        if now>=a['expires'] or a['key'] is not None and (record is None or record.status in TERMINAL):
            self.finish(now,'DEADLINE' if now>=a['expires'] else 'MISSION_'+('MISSING' if record is None else record.reason));return
        gap=math.dist(obs.position,a['route']['target']) if obs.position is not None else float('inf')
        if gap<a['best_distance']-12:a['best_distance']=gap;a['last_progress']=now
        if a['key'] is not None and now-a['last_progress']>self.W*2:
            self.finish(now,'NO_ROUTE_PROGRESS');return
        receiver=a['receiver'];direct=self.net.direct.get(receiver,-9999)
        if a['key'] is None and now-direct>36:
            self.finish(now,'OPPORTUNISTIC_LINK_LOST');return
        if now-direct<=24 and direct>=a['started']:
            if a['linked'] is None:
                a['linked']=now;a['linked_version']=self.store.local_version
                self.log('contact_restored',now,receiver=receiver,predicted=a['expected_contact'],request=a['request'])
            self.transition('DELIVERY_PENDING',now,'REAL_WIRELESS_CONTACT_NOT_YET_FUSION')
            ack=self.acknowledged_by.get(receiver)
            if ack is not None and ack['generated']>=a['started'] and ack['cells_total']>a['base_receipt_cells']:
                scope='RELAY_DELIVERED' # final submitter identity is not an online-known fact
                self.log('receiver_role_estimate',now,receiver=receiver,potential_candidate=self.potential_submitter(receiver,now),request=a['request'])
                # Receiver is a currently announced/local potential submitter,
                # not necessarily the eventual global submitter. Final audit
                # resolves that distinction with the actual selected drone.
                self.finish(now,'REAL_SOURCE_FUSION_RECEIPT_PARTIAL',True,scope);return
            if now-a['linked']>=a['route']['transfer_time']+self.W:
                self.finish(now,'CONTACT_NO_CONFIRMED_NEW_SOURCE_FUSION');return
        elif gap<=24:
            a['arrived']=now if a['arrived'] is None else a['arrived']
            window=a['route']['window'];until=window[1] if window is not None and a['route']['reliable'] else a['arrived']+36
            if now>until:self.finish(now,'TIMED_RECEIVER_ABSENT' if window else 'EMPTY_OLD_CONTACT_REGION');return
        a['report_step']=now

    def start(self,route,now,debt,kind='AUTONOMOUS_RETURN'):
        # No unbounded retries. Cost includes navigation uncertainty and actual
        # native packet opportunity; original mission deadlines remain absolute.
        hard=self.d._misc_data.max_timestep_limit or now+1000
        forecast=self.forecast.last
        deadline=int(min(hard-24,now+max(self.W,route['delivery_duration']+route['return_margin']),forecast['team_finish_nominal']+self.W))
        if deadline<=now+route['travel_time']+20:return False
        self.seq+=1;key=f'auto-return:{self.id}:{self.seq}'
        already_linked=now-self.net.direct.get(route['receiver'],-9999)<=24
        if not already_linked:self.d.offer_navigation(NavigationTask(key,'autonomous-return','handoff',route['target'],
            120.,route['path_pC']*self.d.p.cruise_speed,now,deadline,deadline,interruptible=False,
            radius=24.,min_hold=12,max_active=deadline-now,success_event='source-fused',failure_conditions=('unreachable','no_progress')))
        ack=self.acknowledged_by.get(route['receiver'],{})
        self.active=dict(request=key,key=None if already_linked else key,receiver=route['receiver'],started=now,expires=deadline,route=route,
            expected_contact=now+route['travel_time']+route['wait_cost'],delivery_eta=now+route['delivery_duration'],
            source_version=self.store.local_version,base_receipt_cells=ack.get('cells_total',0),
            best_distance=float('inf'),last_progress=now,linked=None,arrived=None,
            benefit_proxy=debt['value_proxy'],report_step=now,kind=kind)
        self.log('return_started',now,**self.active,decision='SELF_NO_CONFIRMED_REMOTE_HELPER',time_state=self.time_state.copy(),debt=debt)
        self.transition('DELIVERY_PENDING' if already_linked else 'RETURN_CONTACT',now,'ALREADY_LINKED_CONTINUE_NATIVE_TASK' if already_linked else 'LATEST_DELIVERY_TIME_OR_LOW_COST_OPPORTUNITY')
        return True

    def update(self,obs,now):
        self.delivery_ack(now)
        self.tick_active(obs,now)
        if now<self.next_update:
            self.net.observe(obs,now);return
        self.next_update=now+24
        limit=self.d._misc_data.max_timestep_limit or now+1000
        f=self.forecast.update(now,limit,self.d.marginal_finish.last,self.d.grid.known_count,self.d.grid.cell_count,
            self.d.carried_bombs_count(),[p for i,p in self.net.plans.items() if i!=self.id])
        debt=self.source_debt();options,reason=self.route_options(obs,now)
        for r in options:
            r['schedule']=latest_departure(now,f['team_finish_early'],r['travel_time'],r['window'] if r['reliable'] else None,
                r['transfer_time'],r['relay_time'],r['pending_delay'],r['return_margin'],f['team_finish_nominal'])
        feasible=[r for r in options if r['schedule']['feasible']]
        route=min(feasible,key=lambda r:(not r['reliable'],r['route_cost'],r['receiver'])) if feasible else None
        if options and not feasible:reason='NO_FEASIBLE_TIMED_DELIVERY'
        self.time_state={**f,'estimated_contact_time':None if route is None else route['travel_time'],
            'estimated_relay_time':None if route is None else route['relay_time'],'pending_map_delay':self.pending_delay(now),
            'meeting_window':None if route is None else route['window'],'return_margin':None if route is None else route['return_margin'],
            'latest_return_step':None if route is None else route['schedule']['latest_return_step'],
            'return_state':self.state,'information_debt':debt,'region_value':self.local_value(),
            'contact_route':route,'route_failure':reason,'last_effective_delivery':self.last_effective_delivery}
        self.return_times.append(self.time_state.copy())
        if self.active is None and now>=self.cooldown:
            if self.state in ('RETURN_FAILED','DELIVERY_CONFIRMED'):self.transition('EXPLORE',now,'BOUNDED_TERMINAL_COOLDOWN_FINISHED')
            if route is None:
                if debt['changed_cells'] and f['team_finish_early']-now<=2*self.W:self.log('return_unavailable',now,reason=reason,debt=debt)
            else:
                latest=self.time_state['latest_return_step'];slack=latest-now
                due=slack<=0;approaching=slack<=self.W
                worthwhile=debt['changed_cells']>0
                anchor=route['anchor'] and route['reliable'] and route['window'] is not None and now+route['travel_time']>=route['window'][0]-self.W/2
                opportunity=worthwhile and route['reliable'] and route['path_debt']<=12 and self.local_value()<=max(.05,self.d.marginal_finish.last.get('time_cost',0.))
                if (worthwhile and approaching) or anchor:self.transition('RETURN_PREPARE',now,'DELIVERY_SLACK_APPROACHING',latest=latest)
                elif self.state=='RETURN_PREPARE':self.transition('EXPLORE',now,'FORECAST_OR_ROUTE_SLACK_RECOVERED')
                if (worthwhile and (due or opportunity)) or anchor:
                    if self.busy():self.log('return_deferred',now,reason='FINISH_EXISTING_CONTACT_PLACEMENT',latest=latest)
                    elif route['delivery_duration']>max(0.,limit-now-24):self.log('return_unavailable',now,reason='NO_REMAINING_DELIVERY_BUDGET',debt=debt)
                    else:self.start(route,now,debt,'TIMED_GROUP_ANCHOR' if anchor else 'AUTONOMOUS_RETURN')
        self.net.observe(obs,now)

    def arbitrate(self,now):
        # Called after the one native manager tick. This is diagnostic only:
        # no second control vector and no late override of Motion outputs.
        a=self.d.missions.active
        self.arbitration.append(dict(step=now,state=self.state,owner=None if a is None else a.task.key,
            kind=None if a is None else a.task.kind,reason='NATIVE_SINGLE_MISSION_MANAGER',
            return_key=None if self.active is None else self.active['key']))

    def gate(self,now):
        if self.prepare is None:
            status=self.store.status(now);status.update(self.store.areas(now,True))
            self.prepare=dict(started=now,expires=now+2*self.W,id=f'prepare:{self.id}:{now}',requests=[])
            self.log('submit_prepare',now,time_state=self.time_state.copy(),source_status=status)
            for r in source_requests(status,now,self.net.n):
                self.decisions.append(dict(step=now,**r))
                if r['need']:
                    p=self.net.peers.get(r['origin'],{});method='RESTORE_LOW_SOURCE' if r['branch']=='STALE_LOW' else ('KEEP_DEEP_EXPLORER_REQUEST_HELPER' if p.get('progress') and p.get('region',0.)>.5 else 'TIMED_MEETING_OR_LAST_DIRECTION')
                    direct=self.net.direct.get(r['origin'],-9999)
                    checked=now-direct<=24 and p.get('local_version',0)<=self.store.max_version.get(r['origin'],0)
                    self.prepare['requests'].append({**r,'method':method,'state':'CONTACT_CHECKED' if checked else 'ACCEPTED'})
                    self.log('source_contact_requirement',now,**r,method=method,
                        result='CONTACT_CHECKED_NO_NEW_CONTENT' if checked else 'ACCEPTED',contact_step=direct if direct>=0 else None)
        pr=self.prepare
        # Only actual fresh route commitments justify waiting. Old unmet needs
        # alone have zero waiting authority. Waiting budget never renews.
        live=[]
        for p in self.net.return_plans.values():
            if p['origin']==self.id or p['receiver']!=self.id or not p.get('route_valid') or now>=p['expires']:continue
            if now-p['generated']>self.W or p['delivery_eta']>pr['expires']:continue
            if p['state'] not in ('RETURN_CONTACT','DELIVERY_PENDING'):continue
            horizon=max(1.,p['delivery_eta']-now)
            L=self.d._misc_data.max_timestep_limit
            from swarm_rescue.solutions.components.marginal_finish import time_score
            cost=.1*(time_score(now,L)-time_score(now+horizon,L))
            if p['benefit_proxy']>cost and p['delivery_eta']>=now:live.append(p)
        if self.active is not None:
            a=self.active
            p=self.net.peers.get(a['receiver'])
            if p is not None:
                gap=max(0,sum(p['status']['contribution'])-sum(self.store.status(now)['contribution']))
                benefit=50.*gap/max(1,self.d.grid.width*self.d.grid.height)
                horizon=max(1.,a['delivery_eta']-now)
                from swarm_rescue.solutions.components.marginal_finish import time_score
                cost=.1*(time_score(now,self.d._misc_data.max_timestep_limit)-time_score(now+horizon,self.d._misc_data.max_timestep_limit))
                if benefit>cost and a['delivery_eta']<=pr['expires']:live.append(self.public_plan(now))
        # A known component's real collection operation also prevents another
        # candidate from independently ending that same executable exchange.
        for intent in self.net.intents.values():
            candidate=intent.get('candidate')
            if candidate==self.id or now>=intent['expires'] or intent.get('state')!='PREPARE':continue
            if now-self.net.direct.get(candidate,-9999)>24:continue
            for key in intent.get('waiting',()):
                p=self.net.return_plans.get(key)
                if p is not None and now<p['expires'] and now-p['generated']<=self.W and p['delivery_eta']<=pr['expires']:
                    if p['state'] in ('RETURN_CONTACT','DELIVERY_PENDING'):live.append(p)
        wait=bool(live and now<pr['expires'] and self.wait_used<2*self.W)
        if wait:
            if self.last_gate is not None:self.wait_used+=now-self.last_gate
            self.log('submit_wait_executable',now,plans=[p['id'] for p in live],spent=self.wait_used,deadline=pr['expires'])
            self.net.intents[pr['id']]=dict(id=pr['id'],created=pr['started'],expires=pr['expires'],version=now,
                candidate=self.id,state='PREPARE',waiting=[p['id'] for p in live],requests=pr['requests'])
        else:
            for req in pr['requests']:
                if req['state']=='ACCEPTED':
                    req['state']='UNRESOLVED'
                    self.log('source_requirement_unresolved',now,origin=req['origin'],branch=req['branch'],reason='NO_EXECUTABLE_TIMED_PLAN' if not live else 'WAIT_BUDGET_EXHAUSTED')
            self.log('submit_allowed',now,reason='NO_WORTHWHILE_EXECUTABLE_DELIVERY' if not live else 'BOUNDED_WAIT_EXHAUSTED',spent=self.wait_used)
        self.last_gate=now
        return wait


class ReturnTaskArbiter:
    """Admission only; original manager still ranks and executes every accepted task."""
    def __init__(self,base,flow):self.base=base;self.flow=flow
    def __getattr__(self,k):return getattr(self.base,k)
    def offer(self,task,now):
        f=self.flow
        if task.kind=='frontier' and task.key not in self.base.records and f.state=='RETURN_PREPARE':
            latest=f.time_state.get('latest_return_step')
            if latest is not None and task.cost/max(1.,f.d.p.cruise_speed)>max(12.,latest-now):
                f.log('new_long_task_not_committed',now,key=task.key,target=task.target,latest=latest)
                return None
        return self.base.offer(task,now)
