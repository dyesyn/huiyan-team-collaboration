"""Accepted unified executor on the legal BaselineV2 production task source.

Formal mapping missions have no public fixed endpoint. The endpoint-only value
term is disabled; no fixture geometry, future requests or evaluator is deployed.
The inherited portfolio only offers tasks; it never chooses a second movement.
"""
from collections import Counter,deque
from dataclasses import replace
import math,time
from swarm_rescue.solutions.baseline_v2 import BaselineV2Drone
from swarm_rescue.solutions.unified_profile import VALUES,MOTION_KEYS,PLANNER_KEYS,FIT_SOURCE_SIGNATURE
from swarm_rescue.solutions.components.unified_frontier import SharedMissionPolicy,PriorityMotion
from swarm_rescue.solutions.components.unified_requests import MissionInput,PublicRequest
from swarm_rescue.solutions.components.mission_manager import TERMINAL


class UnifiedFrontierDrone(BaselineV2Drone):
    PARAMETERS=replace(BaselineV2Drone.PARAMETERS,**{k:VALUES[k] for k in MOTION_KEYS})
    PLANNER_PARAMETERS=replace(BaselineV2Drone.PLANNER_PARAMETERS,**{k:VALUES[k] for k in PLANNER_KEYS},cruise_speed=VALUES['cruise_speed'])

    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.unified_parameters=dict(VALUES)
        self.motion=PriorityMotion(int(self.identifier),self._team_size,self.p)
        self.unified_inputs=MissionInput(None)
        self.unified=SharedMissionPolicy(self,self.unified_inputs)
        self.approach_motion_parameters=self.p
        self.approach_planner_parameters=self.PLANNER_PARAMETERS
        self.unified_counts=Counter();self.unified_trace=deque(maxlen=300)

    def _reconcile_requests(self,now):
        for job in self.unified.jobs:
            record=self.missions.records.get(job['id'])
            if record is not None and record.status in TERMINAL and job['status']=='pending':
                job['status']='cancelled';job['source_reason']=record.reason
                self.unified_counts['producer_'+record.status]+=1
                if self.unified.current is job:
                    self.unified.current=None;self.unified.selected=None;self.unified.path=[]
                    self.motion.priority_until=0

    def _motion_command(self,obs,now,angles,sites):
        started=time.perf_counter()
        self.remaining_budget=self._budget(now);self.portfolio_angles=angles
        self.grid.nonwall.update(obs.position,obs.heading,obs.semantic,now)
        targets=[] if obs.position is None else [obs.position]
        record=self.missions.records.get(self.local_key)
        if record is not None and record.status not in TERMINAL:targets.append(record.task.target)
        self.verification.observe(obs,angles,targets,now,self.wall_value.covered)
        self.wall_review.observe(obs,angles,now)
        if self.carried_bombs_count()>0:self.wall_value.refresh(self.grid,obs,tuple(self.radio.bombs.values()),now)
        self.resource_critical=self.drone_health<=self.CRITICAL_HEALTH
        self.radio.resource_critical=self.information.resource_critical=self.resource_critical
        self.information.account(self.radio,now,None,obs.position)
        self.information.observe(self.missions,self.radio,obs,now)
        self.team.observe(obs,self.grid,self.radio,now,angles)
        self.missions.tick(now);self._reconcile_requests(now)
        self._record_time('unified_accounting',started)
        # Exactly one movement owner. The inherited frontier/router choose methods
        # and TeamBehavior.command are intentionally not called.
        command=self.unified.command(obs,now,angles,sites)
        g=self.unified.graph
        self.planner.snapshot=g.snapshot;self.planner.walkable=g.safe
        self.planner.goal=None if self.unified.selected is None else self.unified.selected.cell
        self.planner.inventory=self.carried_bombs_count()
        started=time.perf_counter()
        for task in self._placement_task(self,obs,now) or ():
            self.offer_navigation(task)
            self.unified_inputs.deliver(PublicRequest(task.key,task.target,task.target,int(task.created),int(min(task.valid_until,task.deadline))))
            self.unified_counts['task_offered']+=1
        self.missions.tick(now);self._reconcile_requests(now)
        self._record_time('unified_task_source',started)
        if now%12==0:
            self.unified_trace.append(dict(step=now,mode=self.ordinary_mode,route=dict(self.unified.last_route),
                gate=dict(self.unified.last_gate),inventory=self.carried_bombs_count(),jobs=[dict(x) for x in self.unified.jobs]))
        return command

    def _choose_bomb_site(self,obs,now):
        # Preserve the production timing decision for an immediate current-site
        # opportunity. Inserted task releases use the fitted original-target gate.
        if any(r.identifier not in self.unified.by_id or self.unified.by_id[r.identifier]['status']=='pending'
               for r in self.unified_inputs.requests):
            return self.unified.release(obs,now)
        return super()._choose_bomb_site(obs,now)

    def _confirm_placement(self,now):
        before=self.deployment.successes
        super()._confirm_placement(now)
        if self.deployment.successes>before:self.unified.confirmed(now)

    def diagnostics(self):
        result=super().diagnostics()
        result['unified']=dict(fit_source_signature=FIT_SOURCE_SIGNATURE,parameters=dict(self.unified_parameters),
            adaptation='no fixed fixture goal; original production portfolio/deadlines, communication and submission retained',
            counts=dict(self.unified_counts),phase_steps=dict(self.unified.counts),jobs=[dict(j) for j in self.unified.jobs],
            trace=list(self.unified_trace),events=list(self.unified.events))
        return result
