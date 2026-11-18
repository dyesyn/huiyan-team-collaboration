"""Independent v5: public non-wall surfaces and bounded wall refutation over v3."""
from collections import deque
import math
import time
import numpy as np

from swarm_rescue.solutions.fused_v3_place_drone import FusedV3PlaceDrone
from swarm_rescue.solutions.components.nonwall_semantics import SemanticMapping, NavigationView
from swarm_rescue.solutions.components.local_wall_verification import LocalWallVerification
from swarm_rescue.solutions.components.fused_v5_placement import VerifiedWallValue
from swarm_rescue.solutions.components.fused_v5_navigation import SemanticCyclePlanner, SemanticTaskPlanner
from swarm_rescue.solutions.components.mission_navigation import FrontierTaskSource
from swarm_rescue.solutions.components.mission_manager import NavigationTask, TERMINAL
from swarm_rescue.solutions.components.fused_v2_navigation import forward_opportunity
from swarm_rescue.solutions.components.fused_v2_policy import physical_release_margin
from swarm_rescue.solutions.components.placement_intents import ACTIVE


class FusedV5PlaceDrone(FusedV3PlaceDrone):
    MAP_CLASS=SemanticMapping

    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.verification=LocalWallVerification(self.grid)
        self.wall_value=VerifiedWallValue(self.intents,self.verification)
        self.planner=SemanticCyclePlanner(int(self.identifier),self.wall_value,
                                        self.PLANNER_PARAMETERS,self._direction_preference)
        self.frontiers=FrontierTaskSource(self.planner)
        self.router.navigator=SemanticTaskPlanner(int(self.identifier),self.PLANNER_PARAMETERS)
        self.verification_trace=deque(maxlen=160)

    def _motion_command(self,obs,now,angles,sites):
        start=time.perf_counter()
        self.grid.nonwall.update(obs.position,obs.heading,obs.semantic,now)
        targets=[] if obs.position is None else [obs.position]
        record=self.missions.records.get(self.local_key)
        if record is not None and record.status not in TERMINAL:
            targets.append(record.task.target)
        self.verification.observe(obs,angles,targets,now,self.wall_value.covered)
        self._record_time('wall_verification',start)
        command=super()._motion_command(obs,now,angles,sites)
        if now%24==0 and self.carried_bombs_count()>0 and obs.position is not None:
            target=record.task.target if record is not None and record.status not in TERMINAL else obs.position
            gain=self.wall_value.final(self.grid,obs,tuple(self.radio.bombs.values()),now,target)
            if gain['raw_total']>0:
                self.verification_trace.append(dict(step=now,position=obs.position.tolist(),target=list(target),
                    distance=math.dist(obs.position,target),gain=gain,revision=self.verification.revision))
        return command

    def _placement_task_impl(self, obs, now):
        inventory = self.carried_bombs_count()
        if self.opportunity.initial_inventory is None:
            self.opportunity.initial_inventory = inventory
        record = self.missions.records.get(self.local_key)
        if record is not None and record.status in TERMINAL:
            if self.last_local_record != record.task.key:
                self.local_spent += record.active_steps
                self.last_local_record = record.task.key
                self.local_next = max(self.local_next,now+90)
                self.placement_trace.append(dict(step=now,event='local_terminal',key=record.task.key,
                    status=record.status,reason=record.reason,active_steps=record.active_steps))
            self.local_key = None
            self.low_value_since = None
            record = None
        current = 0. if obs.position is None else self.wall_value.value(obs.position)
        threshold,reserve = self.opportunity.threshold(now,inventory,self.remaining_budget,self.wall_value.scale,current)
        if record is not None:
            gain = self.wall_value.final(self.grid,obs,tuple(self.radio.bombs.values()),now,record.task.target)
            if self.wall_value.disproved(gain):
                self._close_local(now,'wall_evidence_refuted')
                self.intents.finish('cancelled',now)
                self.verification.counts['targets_cancelled'] += 1
                record = None
            value = self.wall_value.value(record.task.target) if record is not None else 0.
            poor = value < .5*threshold and value < .4*self.last_task_value
            self.low_value_since = (now if self.low_value_since is None else self.low_value_since) if poor else None
            if record is not None and (inventory <= 0 or reserve or self.resource_critical
                    or self.low_value_since is not None and now-self.low_value_since>=18):
                self._close_local(now,'stock_budget_or_persistent_value')
                record = None
        active = self.missions.active
        approaching = record is not None and active is record
        self.fusion_counts['close_approach_steps'] += int(approaching)
        self.motion.p = self.approach_motion_parameters if approaching else self.p
        navigator = self.router.navigator
        parameters = self.approach_planner_parameters if approaching else self.PLANNER_PARAMETERS
        if navigator.p != parameters:
            navigator.p = parameters
            navigator.snapshot = None
        if (record is not None or active is not None and active.task.kind=='handoff'
                or inventory <= 0 or reserve or self.resource_critical or obs.position is None
                or obs.lidar is None or now<self.local_next or now-self.last_local_sample<24
                or self.local_attempts>=2*max(1,self.opportunity.initial_inventory)
                or self.local_spent>=120*max(1,self.opportunity.initial_inventory)
                or self.planner.goal is None or self.planner.snapshot is None):
            return ()
        self.last_local_sample = now
        goal = self.planner.snapshot.world(self.planner.goal)
        peers = [r for r in self.radio.fresh_candidates(now) if r[2] is not None]
        best = forward_opportunity(NavigationView(self.grid),obs,self.wall_value,self.approach_planner_parameters,
                                    goal,peers,int(self.identifier))
        self.fusion_counts['local_searches'] += 1
        if (best is None or best['value'] < threshold or best['value'] < current+.16*self.wall_value.scale
                or best['value'] < 1.2*current):
            return ()
        self.local_sequence += 1
        self.local_attempts += 1
        self.local_key = f'opportunity-v2:{self.identifier}:{self.local_sequence}'
        self.last_task_value = best['value']
        self.fusion_counts['local_offers'] += 1
        self.placement_trace.append(dict(step=now,event='local_offer',key=self.local_key,current=current,**best))
        return (NavigationTask(self.local_key,'forward-opportunity','placement',best['target'],
            min(300.,best['value']/8),best['cost'],now,now+120,now+120,max_active=80,
            min_hold=8,radius=18.,speed_limit=1.8,success_event='placement-confirmed'),)

    def _choose_bomb_site(self, obs, now):
        start=time.perf_counter()
        try:
            events=tuple(self.radio.bombs.values())
            sites=self.wall_value.sites(obs,events)
            gain=self.wall_value.final(self.grid,obs,events,now)
            safe=physical_release_margin(obs,sites)
            current=gain['remaining']
            if self.wall_value.disproved(gain):
                self.intents.finish('cancelled',now)
                self.verification.counts['refuted_release_skipped']+=1
                return False
            active=self.missions.active
            nearby=current
            if (active is not None and active.task.key==self.local_key and obs.position is not None
                    and math.dist(obs.position,active.task.target)>active.task.radius):
                nearby=self.wall_value.value(active.task.target)
            remaining=self.remaining_budget
            if self.resource_critical:remaining=min(remaining,50*self.carried_bombs_count())
            # Measured 2026-11-15: passing the true budget as a separate horizon
            # (so the clamp cannot open the release window early) is a *loss* on
            # this map set -- see doc/复赛-我方改动记录.md §15.1. The early release
            # a hurt drone gets from the clamp is a release valve, not a bug.
            candidate=self.opportunity.decide(now,self.carried_bombs_count(),remaining,
                                               self.wall_value.scale,current,nearby,safe)
            own=self.intents.own
            if obs.position is not None:
                shared=gain['confirmed_remaining']-gain['remaining']
                conflict=(dict(shared=shared,gain=gain['confirmed_remaining'],peers=[r[0] for r in self.intents.blocking(now)])
                    if shared>=max(128.,.15*self.wall_value.scale) and shared>=.55*gain['confirmed_remaining'] else None)
                # Yielding is symmetric, so a crowd can deadlock: on Map06 three
                # of five drones converged on one dense pocket, each saw the other
                # two as already claiming it, and none of them ever declared a
                # single intent -- they ended the round carrying all their bombs.
                # Give the claimed area one deterministic owner instead (lowest
                # identifier), so a shared pocket is serialised, not abandoned.
                if conflict is not None and any(r[0]<self.identifier for r in self.intents.blocking(now)):
                    if own is not None and own[6]==ACTIVE:
                        self.intents.events.append(dict(step=now,event='yield',**conflict))
                        self.intents.counts['yielded']+=1
                        self.intents.finish('cancelled',now)
                        self.intent_next=now+12
                    return False
            if not candidate:
                self.intents.finish('cancelled',now)
                return False
            if now<self.intent_next:return False
            if own is None or own[6]!=ACTIVE:
                # A short velocity prediction accommodates ordinary cruising;
                # large subsequent motion cancels rather than silently moving
                # an already advertised reservation.
                position=obs.position+4*obs.velocity
                position=np.clip(position,[-self.grid.width/2+18,-self.grid.height/2+18],
                                          [self.grid.width/2-18,self.grid.height/2-18])
                self.intents.declare(position,now)
                return False
            if math.dist(obs.position,own[4])>32:
                self.intents.finish('cancelled',now)
                self.intents.counts['moved']+=1
                self.intent_next=now+2
                return False
            if not self.intents.ready(now,self.resource_critical):return False
            self.placement_trace.append(dict(event='release_request',**self.opportunity.last,
                position=list(map(float,obs.position)),known_bombs=len(self.radio.bombs),
                coverage=gain,verification_revision=self.verification.revision,semantic_revision=self.grid.nonwall.revision,local_key=self.local_key,
                intent_id=own[1],intent_created=own[2],intent_broadcasts=self.intents.broadcasts,
                resource_critical=self.resource_critical))
            return True
        finally:
            self._record_time('opportunity_timing',start)

    def diagnostics(self):
        result=super().diagnostics()
        result['fusion_v5']=dict(nonwall_counts=dict(self.grid.nonwall.counts),
            mapping_counts=dict(self.grid.semantic_counts),nonwall_events=list(self.grid.nonwall.events),
            nonwall_cells=np.argwhere(self.grid.nonwall.mask).tolist(),
            surface_points=[list(p[1]) for p in self.grid.nonwall.points.values()],
            verification_counts=dict(self.verification.counts),verification_events=list(self.verification.events),
            verification_trace=list(self.verification_trace))
        return result
