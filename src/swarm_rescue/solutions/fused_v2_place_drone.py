"""Fast v2 iteration over Fused v1; explicit opt-in, old candidates untouched."""
from dataclasses import replace
import math
import time

from swarm_rescue.simulation.utils.constants import DRONE_INITIAL_HEALTH
from swarm_rescue.solutions.fused_place_drone import FusedPlaceDrone
from swarm_rescue.solutions.mission_place_drone import MissionPlaceDrone
from swarm_rescue.solutions.components.mission_manager import NavigationTask, TERMINAL
from swarm_rescue.solutions.components.mission_navigation import FrontierTaskSource
from swarm_rescue.solutions.components.fused_placement import measured_bomb_sites
from swarm_rescue.solutions.components.fused_v2_navigation import FusedV2Planner, forward_opportunity
from swarm_rescue.solutions.components.fused_v2_policy import (
    QualifiedSubmission, ResourceRadio, ResourceInformationTasks, physical_release_margin,
)
from swarm_rescue.solutions.components.submission import SubmissionPolicy


class FusedV2PlaceDrone(FusedPlaceDrone):
    PARAMETERS = replace(FusedPlaceDrone.PARAMETERS, cruise_speed=2.8, obstacle_distance=72.,
                         emergency_distance=32., close_distance=14., turn_hold_steps=16, escape_steps=18)
    PLANNER_PARAMETERS = replace(FusedPlaceDrone.PLANNER_PARAMETERS, safety_margin=3.,
                                 search_period=480, lookahead=72., cruise_speed=2.8)
    CRITICAL_HEALTH = max(1, int(round(.30*DRONE_INITIAL_HEALTH)))

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.planner = FusedV2Planner(int(self.identifier), self.wall_value,
                                     self.PLANNER_PARAMETERS, self._direction_preference)
        self.frontiers = FrontierTaskSource(self.planner)
        self.radio = ResourceRadio(int(self.identifier),self.grid,self.p,self.evidence,self._team_size)
        self.information = ResourceInformationTasks(int(self.identifier))
        self.qualified_submission = QualifiedSubmission(int(self.identifier),self._team_size,
            self.grid.width,self.grid.height,self.p.resolution)
        self.submission_budget = None  # evaluator horizon; unset in normal use
        self.resource_critical = False
        self.low_value_since = None
        self.last_task_value = 0.
        self.approach_motion_parameters = replace(self.p, emergency_distance=24., obstacle_distance=56.,
                                                  turn_speed=1.4, escape_speed=1.)

    def _motion_command(self, obs, now, angles, sites):
        start = time.perf_counter()
        self.remaining_budget = self._budget(now)
        inventory = self.carried_bombs_count()
        if inventory > 0:
            self.wall_value.refresh(self.grid,obs,tuple(self.radio.bombs.values()),now)
        self.planner.inventory = inventory
        self.resource_critical = self.drone_health <= self.CRITICAL_HEALTH
        self.radio.resource_critical = self.information.resource_critical = self.resource_critical
        if self.resource_critical:
            self.fusion_counts['critical_steps'] += 1
            for key,record in list(self.missions.records.items()):
                if record.status not in TERMINAL and record.task.kind != 'frontier':
                    self.missions.cancel(key,now,'critical_resource_settlement')
        self._record_time('opportunity_field',start)
        # Bypass only v1's health-history gating; retain the complete Mission
        # arbitration, map exchange, frontier/BFS and safety execution chain.
        return MissionPlaceDrone._motion_command(self,obs,now,angles,sites)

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
            value = self.wall_value.value(record.task.target)
            poor = value < .5*threshold and value < .4*self.last_task_value
            self.low_value_since = (now if self.low_value_since is None else self.low_value_since) if poor else None
            if (inventory <= 0 or reserve or self.resource_critical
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
        best = forward_opportunity(self.grid,obs,self.wall_value,self.approach_planner_parameters,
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
        start = time.perf_counter()
        try:
            sites = measured_bomb_sites(obs,tuple(self.radio.bombs.values()))
            safe = physical_release_margin(obs,sites)
            current = 0. if obs.position is None else self.wall_value.value(obs.position)
            active = self.missions.active
            nearby = current
            if (active is not None and active.task.key==self.local_key and obs.position is not None
                    and math.dist(obs.position,active.task.target)>active.task.radius):
                nearby = self.wall_value.value(active.task.target)
            remaining = self.remaining_budget
            if self.resource_critical:
                remaining = min(remaining,50*self.carried_bombs_count())
            accepted = self.opportunity.decide(now,self.carried_bombs_count(),remaining,
                                               self.wall_value.scale,current,nearby,safe)
            if accepted:
                self.placement_trace.append(dict(event='release_request',**self.opportunity.last,
                    position=list(map(float,obs.position)),known_bombs=len(self.radio.bombs),
                    coverage=self.wall_value.values(obs.position),local_key=self.local_key,
                    resource_critical=self.resource_critical))
            return accepted
        finally:
            self._record_time('opportunity_timing',start)

    def _maybe_submit(self, now):
        if self.removed:
            return
        misc = self._misc_data
        reserve = max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
        hard = (misc.max_timestep_limit is not None and now>=self.p.emergency_step_fraction*misc.max_timestep_limit
                or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
        if self.submission_budget is not None:
            requested = now>=self.submission_budget
            hard = hard or requested
        else:
            reason = SubmissionPolicy.reason(self.p,now,misc.max_timestep_limit,misc.max_walltime_limit,
                self.elapsed_walltime,all(i in self.radio.zero_inventory for i in range(self._team_size)),
                self.grid.known_count,self.qualified_submission.total,self.grid.recent_gain(now),True,
                self.team.rendezvous_until)
            requested = reason is not None
        reason = self.qualified_submission.decide(now,self.grid.known_count,self.radio.fresh_candidates(now),
                                                  requested=requested,hard=hard)
        if reason is not None:
            self.end_reason = reason
            self.submit_exploration_map(self._build_submission_grid())

    def diagnostics(self):
        result = super().diagnostics()
        result['fusion_v2'] = dict(initial_health=DRONE_INITIAL_HEALTH,critical_health=self.CRITICAL_HEALTH,
            critical=self.resource_critical,known_ratio=self.grid.known_count/self.qualified_submission.total,
            minimum_ratio=self.qualified_submission.minimum_ratio,critical_prepares=self.radio.critical_prepares)
        return result
