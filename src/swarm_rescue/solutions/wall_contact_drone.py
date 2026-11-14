"""Isolated simulator experiment: select measured wall surfaces, approach directly.

No planner erosion, standoff, ray padding, or Motion avoidance for these bounded
tasks. Physics still applies; contact is inferred from legal measured feedback.
The public BaselineV2 factory and its map, radio, and inventory executor stay intact.
"""
from collections import deque
import math
import numpy as np

from swarm_rescue.solutions.direct_approach_drone import DirectApproachDrone, DirectPathMotion
from swarm_rescue.solutions.components.mission_manager import NavigationTask, TERMINAL
from swarm_rescue.solutions.components.placement_intents import ACTIVE
from swarm_rescue.solutions.experiment_motion import safe_command


class ContactMotion(DirectPathMotion):
    def command(self, motion, obs, grid, peers, now, angles, sites, waypoint):
        record = self.owner.direct_record()
        if record is None:
            return super().command(motion, obs, grid, peers, now, angles, sites, waypoint)
        if obs.position is None or obs.heading is None or obs.velocity is None:
            return safe_command(np.zeros(2), 0.), 'sensor_missing'
        info = self.owner.direct_targets[record.task.key]
        if info['started'] is None:
            info.update(started=now, start_health=float(self.owner.drone_health))
        distance = math.dist(obs.position, record.task.target)
        self.owner.contact_history.append((now, obs.position.copy(), distance, float(np.linalg.norm(obs.velocity))))
        history = [s for s in self.owner.contact_history if s[0]>=now-8]
        stalled = (len(history)>=9 and now-history[0][0]>=8
                   and np.linalg.norm(obs.position-history[0][1])<2.
                   and np.mean([s[3] for s in history])<.6)
        # This is a stopping/attempt condition, never an avoidance/retreat.
        # A wall-surface goal may be physically unreachable by the centre.
        if info.get('contact_step') is None and distance<=32 and stalled:
            info.update(contact_step=now, contact_position=obs.position.copy(), contact_distance=distance)
            self.owner.direct_counts['measured_contact_stops'] += 1
            self.owner.direct_events.append(dict(step=now,event='measured_contact_stop',key=record.task.key,
                position=obs.position.copy(),distance=distance,lidar_min=float(np.nanmin(obs.lidar))))
        holding = info.get('contact_step') is not None
        delta=np.asarray(record.task.target)-obs.position
        angle=math.atan2(delta[1],delta[0])
        # Do not stop or turn away on small LiDAR distance or map obstacles.
        speed=0. if holding else min(1.8,max(.65,distance/8))
        command=motion._feedback(obs,angle,speed,brake=holding)
        motion.travel_angle=angle
        motion._navigation_task_active=True
        motion.waypoint=waypoint
        motion.positions.append((now,obs.position.copy()))
        while motion.positions and now-motion.positions[0][0]>motion.p.stuck_window:
            motion.positions.popleft()
        motion.modes['direct_approach']+=1
        self.owner.direct_counts['direct_steps']+=1
        self.owner.direct_samples.append(dict(step=now,key=record.task.key,position=obs.position.copy(),
            velocity=obs.velocity.copy(),heading=float(obs.heading),target=record.task.target,
            distance=distance,command=command.copy(),health=float(self.owner.drone_health),
            holding=holding,lidar_min=float(np.nanmin(obs.lidar))))
        return command,'direct_approach'


class WallContactDrone(DirectApproachDrone):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.path_motion=ContactMotion(self)
        self.contact_history=deque(maxlen=12)

    def _placement_task_impl(self,obs,now):
        stock=self.carried_bombs_count()
        if self.opportunity.initial_inventory is None:
            self.opportunity.initial_inventory=stock
        self.opportunity.limit=self._misc_data.max_timestep_limit
        record=self.missions.records.get(self.local_key)
        if record is not None:
            if record.status not in TERMINAL:
                # No radar-blocked, path failure, value-ratio rollback, or
                # progress cancellation. Only bounded lifetime/resource end.
                if stock<=0 or self.resource_critical or self.remaining_budget<24:
                    self._close_local(now,'contact_resource_end')
                    self.intents.finish('cancelled',now)
                else:
                    return ()
            if record.status in TERMINAL:
                info=self.direct_targets[record.task.key]
                if info.get('ended') is None:
                    info.update(ended=now,status=record.status,reason=record.reason,end_health=float(self.drone_health))
                    self.direct_events.append(dict(step=now,event='contact_end',key=record.task.key,
                        status=record.status,reason=record.reason))
                    self.local_spent+=record.active_steps
                    self.local_next=now+(24 if record.status=='succeeded' else 60)
                self.local_key=None
                self.contact_history.clear()
        self.motion.p=self.p
        if (stock<=0 or self.resource_critical or self.remaining_budget<140 or obs.position is None
                or obs.heading is None or obs.lidar is None or now<self.local_next
                or now-self.last_portfolio<24 or self.local_attempts>=6 or self.local_spent>=300):
            return ()
        self.last_portfolio=now
        events=tuple(self.radio.bombs.values())
        current=self.wall_value.final(self.grid,obs,events,now)['remaining']
        threshold,_=self.opportunity.threshold(now,stock,self.remaining_budget,self.wall_value.scale,current)
        wall=np.argwhere((self.grid.state==2)&~self.grid.nonwall.mask)
        if not len(wall):return ()
        wx=self.grid.cx[wall[:,0],wall[:,1]];wy=self.grid.cy[wall[:,0],wall[:,1]]
        candidates=[]
        used=set()
        for i in range(0,len(obs.lidar),3):
            distance=float(obs.lidar[i])
            if not math.isfinite(distance) or not 16<=distance<=112:continue
            angle=float(obs.heading+self.portfolio_angles[i])
            surface=obs.position+distance*np.array([math.cos(angle),math.sin(angle)])
            # Classify this as a wall target only with legal confirmed WALL
            # nearby. No inflated FREE test or ray clearance requirement.
            if np.min(np.hypot(wx-surface[0],wy-surface[1]))>20:continue
            target=surface+5*np.array([math.cos(angle),math.sin(angle)])
            rr=int((self.grid.height/2-target[1])//self.grid.p.resolution)
            cc=int((target[0]+self.grid.width/2)//self.grid.p.resolution)
            if not(0<=rr<self.grid.rows and 0<=cc<self.grid.cols):continue
            if self.grid.nonwall.mask[rr,cc] or self.grid.state[rr,cc]==3:continue
            if (rr,cc) in used:continue
            used.add((rr,cc))
            gain=self.wall_value.final(self.grid,obs,events,now,target)
            candidates.append(dict(target=tuple(target),surface=tuple(surface),cost=distance,
                gain=gain,utility=gain['remaining']-1.5*distance))
        self.direct_counts['surface_candidates']+=len(candidates)
        eligible=[q for q in candidates if q['gain']['remaining']>=max(threshold,0.90*self.wall_value.scale)]
        if not eligible:return ()
        best=max(eligible,key=lambda q:q['utility'])
        self.local_sequence+=1;self.local_attempts+=1
        self.local_key=f'wall-contact:{self.identifier}:{self.local_sequence}'
        self.direct_targets[self.local_key]=dict(key=self.local_key,created=now,target=best['target'],
            surface=best['surface'],predicted=best['gain'],scale=self.wall_value.scale,
            threshold=threshold,cost=best['cost'],started=None,ended=None,contact_step=None)
        self.direct_counts['offers']+=1
        self.direct_events.append(dict(step=now,event='surface_offer',**self.direct_targets[self.local_key]))
        return (NavigationTask(self.local_key,'measured-wall-contact','placement',best['target'],
            min(300.,best['gain']['remaining']/8),best['cost'],now,now+180,now+180,
            interruptible=False,radius=0.,speed_limit=1.8,min_hold=8,max_active=128,
            success_event='placement-confirmed',failure_conditions=()),)

    def _choose_bomb_site(self,obs,now):
        record=self.direct_record()
        if record is None:
            pending=self.missions.records.get(self.local_key)
            if pending is not None and pending.status not in TERMINAL:return False
            return super()._choose_bomb_site(obs,now)
        info=self.direct_targets[record.task.key]
        if info.get('contact_step') is None:
            self.direct_counts['early_release_blocked']+=1
            return False
        gain=self.wall_value.final(self.grid,obs,tuple(self.radio.bombs.values()),now)
        reason='contact_intent_wait';accepted=False
        if self.wall_value.disproved(gain) or gain['confirmed_remaining']<.5*self.wall_value.scale:
            reason='contact_gain_refuted'
            self._close_local(now,reason);self.intents.finish('cancelled',now)
        elif gain['remaining']<.45*gain['confirmed_remaining']:
            reason='contact_peer_coverage_conflict'
        else:
            own=self.intents.own
            if own is None or own[6]!=ACTIVE:
                self.intents.declare(obs.position,now)
            elif math.dist(obs.position,own[4])>32:
                self.intents.finish('cancelled',now)
            elif self.intents.ready(now,self.resource_critical):
                # Deliberately bypass heuristic min-LiDAR18 and separation36.
                # The official deployer enforces actual separation24, inventory,
                # grasper and disposal-centre constraints. Native pulse/confirm
                # bookkeeping still owns success.
                accepted=True;reason='measured_wall_contact_release'
                self.placement_trace.append(dict(step=now,event='release_request',reason=reason,
                    position=obs.position.tolist(),coverage=gain,local_key=self.local_key,
                    known_bombs=len(self.radio.bombs)))
                self.direct_events.append(dict(step=now,event='contact_request',key=self.local_key,
                    position=obs.position.copy(),gain=gain))
                self.direct_counts['arrival_requests']+=1
        self.opportunity.last.update(step=now,reason=reason,accepted=accepted,current=gain['remaining'])
        self.direct_decisions.append(dict(step=now,key=self.local_key,reason=reason,gain=gain,accepted=accepted))
        return accepted
