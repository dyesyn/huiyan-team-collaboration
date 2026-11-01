"""One measured-map candidate pool, one path owner, no evaluator imports."""
from collections import Counter,deque
from dataclasses import dataclass,replace
import math
import cv2
import numpy as np

from swarm_rescue.solutions.components.frontier_planner import (
    GridSnapshot,traversable,reachable_paths,reconstruct_path,extract_frontiers,line_is_clear,Waypoint)
from swarm_rescue.solutions.components.nonwall_semantics import NavigationView
from swarm_rescue.solutions.components.path_navigation import WaypointMotion
from swarm_rescue.solutions.components.placement_intents import ACTIVE
from swarm_rescue.solutions.components.fused_v2_policy import physical_release_margin
from swarm_rescue.solutions.experiment_mapping import wrap
from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR


class PriorityMotion(WaypointMotion):
    """Only ordinary turn-hold yields; Motion still executes emergency/escape first."""
    priority_until=0
    priority_clearance=24.

    def _planned_command(self,obs,ranges,angles,now,ahead):
        if now>=self.priority_until:return super()._planned_command(obs,ranges,angles,now,ahead)
        if self.waypoint is None:return None
        delta=np.asarray(self.waypoint.position)-obs.position
        angle=math.atan2(delta[1],delta[0])
        desired=self.clearance(ranges,angles,wrap(angle-obs.heading))
        clearance=min(ahead,desired) if desired is not None else 0.
        if clearance<=max(self.p.emergency_distance,self.priority_clearance):return None
        speed=min(self.waypoint.speed,max(.2,float(np.linalg.norm(delta))/10.))
        if clearance<self.p.obstacle_distance:
            speed=min(speed,self.p.turn_speed*(clearance-self.p.emergency_distance)/(self.p.obstacle_distance-self.p.emergency_distance))
        self.travel_angle=angle;self.modes['priority_guide']+=1;self.guided_steps+=1
        return self._feedback(obs,angle,speed)


@dataclass
class Candidate:
    cell: tuple
    pose: tuple
    tags: set
    task_id: str|None = None
    score: float = -math.inf


class SharedGraph:
    def __init__(self):
        self.snapshot=None;self.safe=None;self.search=None;self.start=None
        self.parameters=None;self.checked=-10000;self.revision=0;self.status='initial';self.searched=-10000;self.terminal_key=None
        self.potentials={};self.optimistic=None

    def update(self,grid,obs,now,parameters,force=False,terminals=(),terminal_margin=1.,terminal_radius=48.):
        changed=False
        key=(tuple(tuple(t) for t in terminals),terminal_margin,terminal_radius)
        if self.snapshot is None or parameters!=self.parameters or key!=self.terminal_key or force or now-self.checked>=parameters.map_check_period:
            snapshot=GridSnapshot.from_grid(NavigationView(grid));self.checked=now
            if self.snapshot is None or parameters!=self.parameters or key!=self.terminal_key or not np.array_equal(snapshot.state,self.snapshot.state):
                self.snapshot=snapshot;self.safe=traversable(snapshot,parameters)
                # Terminal cells join THIS graph. Exact cell centres need only
                # half a cell diagonal; ordinary arbitrary-cell tracking retains
                # the original full-cell allowance. Never erode below real hull.
                if terminals:
                    res=snapshot.resolution;radius=max(17.,parameters.robot_radius)+terminal_margin+math.sqrt(2)*res/2
                    n=math.ceil(radius/res);rr,cc=np.mgrid[-n:n+1,-n:n+1]
                    kernel=((rr*rr+cc*cc)*res*res<=radius*radius).astype(np.uint8)
                    local=cv2.erode((snapshot.state==1).astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
                    rows,cols=np.indices(snapshot.state.shape)
                    for target in terminals:
                        xx=(cols+.5)*res-snapshot.width/2-target[0];yy=snapshot.height/2-(rows+.5)*res-target[1]
                        self.safe|=local&(xx*xx+yy*yy<=terminal_radius*terminal_radius)
                self.terminal_key=key
                self.potentials={};self.optimistic=None
                self.parameters=parameters;self.revision+=1;changed=True
        start=None if obs.position is None else self.snapshot.cell(obs.position)
        if start is None or not self.safe[start]:
            self.start=start;self.search=None;self.status='unsafe_start';return changed
        if changed or start!=self.start or (self.search is None and now-self.searched>=parameters.retry_period):
            self.start=start;self.search=reachable_paths(self.safe,start,parameters.max_expansions)
            self.searched=now
        self.status='reachable' if self.search is not None else 'budget_exhausted'
        return changed

    def reachable(self,cell):
        return cell is not None and self.search is not None and self.safe[cell] and self.search[0][cell]>=0

    def potential(self,target):
        """Scoring heuristic through UNKNOWN, never an executable route.

        Euclidean attraction cannot tell which end of an observed barrier leads
        to a task. This field detours around known obstacles while the single
        executable graph still admits only observed FREE cells.
        """
        key=tuple(target)
        if key in self.potentials:return self.potentials[key]
        s=self.snapshot;res=s.resolution
        if self.optimistic is None:
            radius=self.parameters.robot_radius+self.parameters.safety_margin+math.sqrt(2)*res/2
            n=math.ceil(radius/res);rr,cc=np.mgrid[-n:n+1,-n:n+1]
            kernel=((rr*rr+cc*cc)*res*res<=radius*radius).astype(np.uint8)
            self.optimistic=cv2.erode((s.state!=2).astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        cell=s.cell(target);field=None
        if cell is not None:
            options=[]
            for dr in range(-2,3):
                for dc in range(-2,3):
                    r,c=cell[0]+dr,cell[1]+dc
                    if 0<=r<s.state.shape[0] and 0<=c<s.state.shape[1] and self.optimistic[r,c]:
                        options.append((math.dist(s.world((r,c)),target),(r,c)))
            if options:
                search=reachable_paths(self.optimistic,min(options)[1],self.parameters.max_expansions)
                if search is not None:field=search[0]
        self.potentials[key]=field
        return field

    def estimated_distance(self,field,cell,point,target):
        if field is not None and cell is not None and field[cell]>=0:return float(field[cell])*self.snapshot.resolution
        return math.dist(point,target)


class SharedMissionPolicy:
    def __init__(self,drone,inputs):
        self.d=drone;self.inputs=inputs;self.graph=SharedGraph()
        self.jobs=[];self.by_id={};self.pending_job=None;self.current=None
        self.selected=None;self.path=[];self.index=0;self.planned=-10000;self.owner_since=0
        self.progress_at=0;self.progress_position=None;self.next_recovery=0
        self.settled=0;self.visits=deque(maxlen=2048);self.visited_goals={};self.failed={}
        self.counts=Counter();self.events=deque(maxlen=256)
        self.last_gate={};self.last_route={};self.last_candidates=[]
        self.service=None;self.service_since=0
        self.service_progress_at=0;self.service_distance=math.inf

    def reset(self):
        self.graph=SharedGraph();self.selected=None;self.path=[];self.planned=-10000
        self.d.motion.priority_until=0

    def ingest(self,now):
        new=False
        for request in self.inputs.requests:
            if request.identifier in self.by_id:continue
            job=dict(id=request.identifier,key='job:'+request.identifier,target=list(request.target),
                     raw_target=list(request.wall_anchor),issued=request.issued_step,deadline=request.deadline_step,
                     confirmed=None,status='pending',revision=0)
            self.jobs.append(job);self.by_id[job['id']]=job;new=True
            self.events.append(dict(step=now,event='request_received',id=job['id']))
        return new

    def confirmed(self,now):
        if self.pending_job is not None:
            self.pending_job.update(confirmed=now,status='confirmed')
            self.events.append(dict(step=now,event='inventory_confirmed',id=self.pending_job['id']))
            self.pending_job=None;self.current=None;self.selected=None;self.path=[];self.settled=0
            self.d.motion.priority_until=0

    def pending(self,now):
        for job in self.jobs:
            if job['status']=='pending' and now>=job['deadline']:job['status']='expired'
        return [j for j in self.jobs if j['status']=='pending']

    def candidates(self,obs,now,pending):
        d=self.d;cfg=d.unified_parameters;g=self.graph;s=g.snapshot;res=s.resolution
        pool={}
        def add(cell,tag,pose=None,job=None):
            if not g.reachable(cell):return
            if now<self.failed.get((g.revision,cell),-1):return
            point=tuple(s.world(cell) if pose is None else pose)
            key=(cell,point,job)
            if key not in pool:pool[key]=Candidate(cell,point,set(),job)
            pool[key].tags.add(tag)
        if self.inputs.goal is not None:
            goalcell=s.cell(self.inputs.goal);add(goalcell,'finish',self.inputs.goal)
        for job in pending:
            cell=s.cell(job['target']);add(cell,'task',job['target'],job['id'])
            if cell is None:continue
            n=int(math.ceil(cfg['execution_radius']/res))+1
            r,c=cell
            for rr in range(max(0,r-n),min(s.state.shape[0],r+n+1)):
                for cc in range(max(0,c-n),min(s.state.shape[1],c+n+1)):
                    pose=s.world((rr,cc))
                    if math.dist(pose,job['target'])<=cfg['execution_radius']:add((rr,cc),'task',pose,job['id'])
        groups=extract_frontiers(s.state,d.PLANNER_PARAMETERS.min_frontier_cells)
        groups.sort(key=lambda f:float(np.min(np.sum((f.cells-np.array(g.start))**2,axis=1))))
        costs=g.search[0];radius=d.PLANNER_PARAMETERS.standoff_cells
        for group in groups[:d.PLANNER_PARAMETERS.max_frontiers]:
            for n in np.linspace(0,len(group.cells)-1,min(d.PLANNER_PARAMETERS.samples_per_frontier,len(group.cells))).astype(int):
                r,c=map(int,group.cells[n]);top,left=max(0,r-radius),max(0,c-radius)
                patch=costs[top:r+radius+1,left:c+radius+1]
                options=np.argwhere(patch>=0)+[top,left]
                if not len(options):continue
                cell=tuple(map(int,min(options,key=lambda q:float(np.sum((q-[r,c])**2)))))
                if line_is_clear(s.state==1,cell,(r,c)):add(cell,'frontier')
        mass=(d.grid.state==2)&(~d.grid.nonwall.mask)
        rows,cols=np.indices(mass.shape)
        xx=(cols+.5)*res-d.grid.width/2;yy=d.grid.height/2-(rows+.5)*res
        blast=round(.12*min(d.grid.width,d.grid.height))
        for site in d.wall_value.sites(obs,tuple(d.radio.bombs.values())):
            mass=mass&((xx-site[0])**2+(yy-site[1])**2>blast**2)
        n=int(math.ceil(blast/res));kr,kc=np.mgrid[-n:n+1,-n:n+1]
        kernel=((kr*kr+kc*kc)*res*res<=blast*blast).astype(np.float32)
        field=cv2.filter2D(mass.astype(np.float32),-1,kernel)
        reachable=np.where(costs>=0,field,-1.)
        flat=reachable.ravel();count=min(d.PLANNER_PARAMETERS.max_frontiers,len(flat))
        for index in np.argpartition(flat,-count)[-count:]:
            cell=tuple(map(int,np.unravel_index(index,field.shape)))
            if flat[index]>0:add(cell,'wall')
        maximum=max(1.,float(field.max()))
        clearance=cv2.distanceTransform((s.state==1).astype(np.uint8),cv2.DIST_L2,3)*res
        finish_potential=None if self.inputs.goal is None else g.potential(self.inputs.goal)
        task_potentials={j['id']:g.potential(j['target']) for j in pending}
        for candidate in pool.values():
            point=candidate.pose;distance=math.dist(obs.position,point)
            if 'task' not in candidate.tags and 'finish' not in candidate.tags:
                if distance<=d.PLANNER_PARAMETERS.goal_radius or now<self.visited_goals.get(candidate.cell,-1):continue
            info=self.information(point)
            wall=float(field[candidate.cell])/maximum if d.carried_bombs_count()>0 else 0.
            finish_cost=0. if self.inputs.goal is None else cfg['goal_weight']*g.estimated_distance(finish_potential,candidate.cell,point,self.inputs.goal)/100.
            value=-finish_cost+cfg['information_weight']*info+cfg['wall_weight']*wall
            value-=cfg['travel_weight']*float(costs[candidate.cell])*res/max(.2,d.p.cruise_speed)/30.
            value-=cfg['risk_weight']*max(0.,(50.-float(clearance[candidate.cell]))/50.)
            revisit=max((math.exp(-math.dist(point,pos)/max(1,d.p.visit_radius)) for stamp,pos in self.visits
                         if now-stamp<d.p.visit_min_age),default=0.)
            value-=cfg['revisit_weight']*revisit
            if pending:
                values=[]
                for job in pending:
                    potential=task_potentials[job['id']]
                    current=g.estimated_distance(potential,g.start,obs.position,job['target'])
                    future=g.estimated_distance(potential,candidate.cell,point,job['target'])
                    urgency=1.+min(2.,(now-job['issued'])/180.)
                    benefit=(current-future)/max(100.,current)
                    if candidate.task_id==job['id']:benefit+=1.+math.exp(-(math.dist(point,job['target'])/14.)**2)
                    values.append((cfg['task_weight']*urgency*benefit,job['id']))
                benefit,service=max(values)
                value+=benefit
                if candidate.task_id is None:candidate.task_id=service
            candidate.score=value
        return [c for c in pool.values() if math.isfinite(c.score)]

    def information(self,point):
        s=self.graph.snapshot;res=s.resolution
        angles=np.linspace(-math.pi,math.pi,16,endpoint=False)
        distances=np.arange(res,MAX_RANGE_LIDAR_SENSOR,res*2)
        x=point[0]+np.cos(angles)[:,None]*distances;y=point[1]+np.sin(angles)[:,None]*distances
        rr=np.floor((s.height/2-y)/res).astype(int);cc=np.floor((x+s.width/2)/res).astype(int)
        valid=(rr>=0)&(cc>=0)&(rr<s.state.shape[0])&(cc<s.state.shape[1])
        r=np.clip(rr,0,s.state.shape[0]-1);c=np.clip(cc,0,s.state.shape[1]-1)
        visible=~np.maximum.accumulate((~valid)|(s.state[r,c]==2),axis=1)
        unknown=visible&(s.state[r,c]==0)
        return len(np.unique(r[unknown]*s.state.shape[1]+c[unknown]))/max(1,unknown.size)

    def recovery(self,obs,angles,sites,now):
        d=self.d;cfg=d.unified_parameters
        ranges=d.motion._navigation_lidar(obs,angles,sites)
        choices=[]
        for angle in np.linspace(-math.pi,math.pi,16,endpoint=False):
            clear=d.motion.clearance(ranges,angles,wrap(angle-obs.heading)) or 0.
            if clear<=21.:continue
            length=min(cfg['recovery_distance'],max(3.,clear-21.))
            point=obs.position+length*np.array([math.cos(angle),math.sin(angle)])
            merit=min(clear,100.)-(0. if self.inputs.goal is None else .03*math.dist(point,self.inputs.goal))
            choices.append((merit,tuple(point)))
        self.counts['local_recovery']+=1
        if not choices:return None
        point=max(choices)[1]
        return Waypoint(point,point,cfg['recovery_speed'])

    def command(self,obs,now,angles,sites):
        d=self.d;cfg=d.unified_parameters;fresh=self.ingest(now);pending=self.pending(now)
        if any(getattr(obs,k) is None for k in ('position','heading','velocity','lidar')):
            command,d.ordinary_mode=d.path_motion.command(d.motion,obs,d.grid,d.radio.positions(now),now,angles,sites,None)
            return command
        if now%d.p.visit_period==0:self.visits.append((now,tuple(obs.position)))
        while self.visits and now-self.visits[0][0]>max(d.p.visit_min_age,d.p.revisit_cooldown):self.visits.popleft()
        changed=self.graph.update(d.grid,obs,now,d.PLANNER_PARAMETERS,terminals=[j['target'] for j in pending],
                                  terminal_margin=cfg['terminal_margin'],terminal_radius=cfg['terminal_radius'])
        if changed:d.motion.priority_until=0
        waypoint=None;hold=False;phase='ordinary';reason=self.graph.status
        immediate=[j for j in pending if math.dist(obs.position,j['target'])<=cfg['arrival_radius']
                   and physical_release_margin(obs,d.wall_value.sites(obs,tuple(d.radio.bombs.values())))]
        if immediate:
            job=min(immediate,key=lambda j:j['issued'])
            self.current=job;self.selected=Candidate(self.graph.snapshot.cell(obs.position),tuple(job['target']),{'task'},job['id'])
            self.path=[];hold=True;phase='execution';reason='current_physical_site'
            waypoint=Waypoint(tuple(obs.position),tuple(job['target']),0.)
        elif self.graph.search is not None:
            offpath=bool(self.path) and min(math.dist(obs.position,p) for p in self.path)>d.PLANNER_PARAMETERS.off_path_distance
            invalid=self.selected is not None and (not self.graph.reachable(self.selected.cell) or offpath)
            reached=self.selected is not None and 'task' not in self.selected.tags and math.dist(obs.position,self.selected.pose)<=d.PLANNER_PARAMETERS.goal_radius
            stalled=self.progress_position is not None and now-self.progress_at>=min(cfg['stall_replan_steps'],d.PLANNER_PARAMETERS.progress_timeout)
            if self.selected is not None and (invalid or stalled):
                self.failed[(self.graph.revision,self.selected.cell)]=now+d.PLANNER_PARAMETERS.failure_ttl
            self.failed={key:until for key,until in self.failed.items() if until>now and key[0]==self.graph.revision}
            if reached:
                self.visited_goals[self.selected.cell]=now+d.p.revisit_cooldown;self.selected=None
            if fresh or changed or invalid or reached or stalled or self.selected is None or now-self.planned>=cfg['candidate_period']:
                pool=self.candidates(obs,now,pending);self.planned=now
                self.last_candidates=[dict(pose=c.pose,tags=sorted(c.tags),task=c.task_id,score=c.score) for c in sorted(pool,key=lambda c:-c.score)[:12]]
                best=max(pool,key=lambda c:c.score) if pool else None
                # Task ownership survives shifting frontier samples/map refresh.
                # Only holding the exact old cell allowed two tasks to pull the
                # drone back and forth without either making terminal progress.
                owned=[c for c in pool if c.task_id==self.service]
                if self.service in self.by_id:
                    job=self.by_id[self.service];potential=self.graph.potential(job['target'])
                    distance=self.graph.estimated_distance(potential,self.graph.start,obs.position,job['target'])
                    if distance<self.service_distance-d.PLANNER_PARAMETERS.progress_distance:
                        self.service_distance=distance;self.service_progress_at=now
                if owned and not (fresh or invalid or stalled) and now-self.service_since<cfg['service_hold_steps'] and now-self.service_progress_at<cfg['service_stall_steps']:
                    best=max(owned,key=lambda c:c.score)
                old=next((c for c in pool if self.selected is not None and c.cell==self.selected.cell and c.pose==self.selected.pose),None)
                if old is not None and not (fresh or invalid or stalled) and best is not None and best.score<old.score+cfg['switch_penalty'] and now-self.owner_since<d.PLANNER_PARAMETERS.search_period:best=old
                if best is not None:
                    newowner=self.selected is None or best.pose!=self.selected.pose or best.task_id!=self.selected.task_id
                    self.selected=best
                    if newowner:
                        d.motion.priority_until=0
                        if best.task_id!=self.service:
                            self.service=best.task_id;self.service_since=now
                            self.service_distance=math.inf;self.service_progress_at=now
                        d.intents.finish('cancelled',now);self.owner_since=now;self.settled=0
                        self.progress_at=now;self.progress_position=obs.position.copy()
                        if best.task_id is not None:
                            self.by_id[best.task_id]['revision']+=1
                            d.motion.priority_until=now+cfg['priority_steps']
                        self.events.append(dict(step=now,event='select',pose=best.pose,tags=sorted(best.tags),task=best.task_id,reason='target_invalidated' if invalid else 'utility'))
                    self.path=[self.graph.snapshot.world(c) for c in reconstruct_path(self.graph.search,best.cell)]
                    self.index=0
                else:self.selected=None;self.path=[]
            if self.selected is not None and self.path:
                delta=np.array(self.path[self.index:self.index+24])-obs.position
                self.index+=int(np.argmin(np.sum(delta*delta,axis=1)))
                start=self.graph.snapshot.cell(obs.position);chosen=None
                for point in self.path[self.index:self.index+int(d.PLANNER_PARAMETERS.lookahead/self.graph.snapshot.resolution)+2]:
                    if math.dist(obs.position,point)>d.PLANNER_PARAMETERS.lookahead:break
                    if line_is_clear(self.graph.safe,start,self.graph.snapshot.cell(point)):chosen=point
                if math.dist(obs.position,self.selected.pose)<=d.PLANNER_PARAMETERS.lookahead and line_is_clear(self.graph.safe,start,self.selected.cell):chosen=self.selected.pose
                if chosen is not None:
                    self.current=self.by_id.get(self.selected.task_id)
                    phase='approach' if self.current is not None else 'ordinary'
                    speed=cfg['task_speed'] if self.current is not None else d.p.cruise_speed
                    hold='task' in self.selected.tags and math.dist(obs.position,self.selected.pose)<=cfg['arrival_radius']
                    waypoint=Waypoint(tuple(obs.position) if hold else tuple(chosen),self.selected.pose,0. if hold else speed)
                    reason='shared_path'
        if waypoint is None:
            phase='recovery';self.current=None
            if now>=self.next_recovery:
                self.selected=None;self.path=[];self.next_recovery=now+cfg['recovery_cooldown']
            waypoint=self.recovery(obs,angles,sites,now)
            d.motion.priority_until=now+min(3,cfg['priority_steps'])
        if phase in ('approach','execution'):
            d.motion.p=replace(d.p,emergency_distance=cfg['task_emergency_distance'],
                emergency_hold_steps=cfg['task_emergency_hold_steps'],turn_hold_steps=cfg['task_turn_hold_steps'])
        elif phase=='recovery':
            d.motion.p=replace(d.p,emergency_distance=cfg['recovery_emergency_distance'],
                               turn_hold_steps=cfg['recovery_turn_hold_steps'])
        else:d.motion.p=d.p
        d.motion.priority_clearance=cfg['priority_clearance'] if phase!='recovery' else 20.
        if self.current is not None and math.dist(obs.position,self.current['target'])<=cfg['intent_prepare_distance']:
            own=d.intents.own
            if own is None or own[6]!=ACTIVE or math.dist(own[4],self.current['target'])>1e-6:d.intents.declare(self.current['target'],now)
        command,d.ordinary_mode=d.path_motion.command(d.motion,obs,d.grid,d.radio.positions(now),now,angles,sites,waypoint)
        if (hold or waypoint is None) and d.ordinary_mode not in ('emergency','escape','sensor_missing'):
            command=d.motion._feedback(obs,obs.heading,0.,brake=True)
            d.ordinary_mode='place_hold' if hold else 'no_safe_local_motion'
        if self.progress_position is None or math.dist(obs.position,self.progress_position)>=d.PLANNER_PARAMETERS.progress_distance:
            self.progress_position=obs.position.copy();self.progress_at=now
        self.last_route=dict(phase=phase,reason=reason,graph_revision=self.graph.revision,
            active=None if self.current is None else self.current['id'],
            waypoint=None if waypoint is None else list(waypoint.position),
            goal=None if self.selected is None else self.selected.pose,
            generated_path=self.path[self.index:self.index+80],candidates=self.last_candidates)
        self.counts[phase]+=1
        return command

    def release(self,obs,now):
        d=self.d;cfg=d.unified_parameters;job=self.current;reason='no_assigned_task';error=None
        if job is not None and job['status']=='pending' and self.selected is not None and 'task' in self.selected.tags:
            error=None if obs.position is None else math.dist(obs.position,job['target'])
            if error is None or error>cfg['release_error_limit']:reason='original_target_error'
            elif math.dist(obs.position,self.selected.pose)>cfg['arrival_radius']:reason='not_at_execution_site'
            elif obs.velocity is None or float(np.linalg.norm(obs.velocity))>cfg['arrival_max_speed']:reason='arrival_speed'
            elif not physical_release_margin(obs,d.wall_value.sites(obs,tuple(d.radio.bombs.values()))):reason='physical_margin'
            elif not d.intents.ready(now):reason='intent_window'
            else:
                self.settled+=1
                reason='release' if self.settled>=cfg['settle_steps'] else 'stable'
                if reason=='release':self.pending_job=job;job['requested']=now
        if reason not in ('stable','release'):self.settled=0
        self.last_gate=dict(step=now,reason=reason,original_error=error,accepted=reason=='release')
        return reason=='release'
