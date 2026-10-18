"""V3: short received-intent coordination and a bounded local-cycle exit.

V2 motion parameters, health settlement, absolute qualification and ordered
submission are inherited unchanged. No scoring truth enters this controller.
"""
import math
import time

import numpy as np

from swarm_rescue.solutions.fused_v2_place_drone import FusedV2PlaceDrone
from swarm_rescue.solutions.components.mission_navigation import FrontierTaskSource
from swarm_rescue.solutions.components.fused_placement import measured_bomb_sites
from swarm_rescue.solutions.components.fused_v2_policy import physical_release_margin
from swarm_rescue.solutions.components.placement_intents import IntentRadio, IntentWallValue, overlap_conflict, ACTIVE
from swarm_rescue.solutions.components.local_cycle import CycleAwarePlanner


class FusedV3PlaceDrone(FusedV2PlaceDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.radio=IntentRadio(int(self.identifier),self.grid,self.p,self.evidence,self._team_size)
        self.intents=self.radio.intents
        self.wall_value=IntentWallValue(self.intents)
        self.planner=CycleAwarePlanner(int(self.identifier),self.wall_value,
                                      self.PLANNER_PARAMETERS,self._direction_preference)
        self.frontiers=FrontierTaskSource(self.planner)
        self.pending_pulse=None
        self.intent_next=0

    def _motion_command(self, obs, now, angles, sites):
        self.intents.advance(now)
        if self.carried_bombs_count()<=0 or obs.position is None:
            self.intents.finish('cancelled',now)
        return super()._motion_command(obs,now,angles,sites)

    def _choose_bomb_site(self, obs, now):
        start=time.perf_counter()
        try:
            sites=measured_bomb_sites(obs,tuple(self.radio.bombs.values()))
            safe=physical_release_margin(obs,sites)
            current=0. if obs.position is None else self.wall_value.value(obs.position)
            active=self.missions.active
            nearby=current
            if (active is not None and active.task.key==self.local_key and obs.position is not None
                    and math.dist(obs.position,active.task.target)>active.task.radius):
                nearby=self.wall_value.value(active.task.target)
            remaining=self.remaining_budget
            if self.resource_critical:remaining=min(remaining,50*self.carried_bombs_count())
            candidate=self.opportunity.decide(now,self.carried_bombs_count(),remaining,
                                               self.wall_value.scale,current,nearby,safe)
            own=self.intents.own
            if obs.position is not None:
                conflict=overlap_conflict(self.grid,self.wall_value,obs.position,self.intents.blocking(now))
                if conflict is not None:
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
                coverage=self.wall_value.values(obs.position),local_key=self.local_key,
                intent_id=own[1],intent_created=own[2],intent_broadcasts=self.intents.broadcasts,
                resource_critical=self.resource_critical))
            return True
        finally:
            self._record_time('opportunity_timing',start)

    def _try_place_bomb(self, cmd, obs, now):
        before=self.deployment.attempts
        super()._try_place_bomb(cmd,obs,now)
        if self.deployment.attempts>before:
            self.pending_pulse=(now,self.intents.own[1])

    def _confirm_placement(self, now):
        before=self.deployment.successes
        super()._confirm_placement(now)
        pending=self.pending_pulse
        if pending is not None and now>pending[0]:
            if self.deployment.successes>before:
                number=self.deployment.initial_inventory-self.carried_bombs_count()
                self.intents.finish('confirmed',now,number)
            else:
                self.intents.finish('failed',now)
                self.intent_next=now+self.p.bomb_retry_steps
            self.pending_pulse=None

    def diagnostics(self):
        result=super().diagnostics()
        result['fusion_v3']=dict(intent_counts=dict(self.intents.counts),intent_events=list(self.intents.events),
            intent_records=list(self.intents.records.values()),cycle_events=list(self.planner.cycle_events))
        return result
