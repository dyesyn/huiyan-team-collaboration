"""Independent exploration-led placement controller. Opt in explicitly.

Default entry, team-v2 messages, occupancy, BombDeployment and submission policy
remain intact. All per-agent decisions use measurements and received records.
"""
from collections import Counter, deque
from dataclasses import replace
import math
import time

import numpy as np

from swarm_rescue.solutions.mission_place_drone import MissionPlaceDrone
from swarm_rescue.solutions.components.mission_manager import NavigationTask, TERMINAL
from swarm_rescue.solutions.components.mission_navigation import FrontierTaskSource
from swarm_rescue.solutions.components.fused_navigation import OpportunityFrontierPlanner, nearby_opportunity
from swarm_rescue.solutions.components.fused_placement import (
    ResidualWallValue, OpportunityTiming, measured_bomb_sites, release_safe,
)


class FusedPlaceDrone(MissionPlaceDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.wall_value = ResidualWallValue()
        self.opportunity = OpportunityTiming()
        self.planner = OpportunityFrontierPlanner(int(self.identifier), self.wall_value,
            self.PLANNER_PARAMETERS, self._direction_preference)
        self.frontiers = FrontierTaskSource(self.planner)
        # Only short placement approaches use a smaller footprint margin and
        # target tolerance. Handoff routes retain the old navigator parameters.
        self.approach_planner_parameters = replace(self.PLANNER_PARAMETERS, safety_margin=0., goal_radius=8.)
        self.approach_motion_parameters = replace(self.p, emergency_distance=24., close_distance=14.,
                                                  obstacle_distance=56., turn_speed=1., escape_speed=.8)
        self.task_providers.append(self._placement_task)
        self.local_key = None
        self.local_sequence = 0
        self.local_next = 96
        self.local_attempts = 0
        self.local_spent = 0
        self.last_local_record = None
        self.last_local_sample = -10000
        self.nearby = None
        self.pending_placement_key = None
        self.last_budget_clock = None
        self.seconds_per_step = None
        self.remaining_budget = math.inf
        self.fusion_counts = Counter()
        self.placement_trace = deque(maxlen=96)
        self.health_history = deque()
        self.approach_allowed = True

    def _budget(self, now):
        misc = self._misc_data
        limit = misc.max_timestep_limit if misc else None
        deadline = max(self.p.min_exploration_steps, self.p.min_exploration_fraction*(limit or 0))
        if limit is not None:
            deadline = min(deadline, self.p.coordinated_step_fraction*limit)
        remaining = max(0., deadline-now)
        wall = float(self.elapsed_walltime)
        if self.last_budget_clock is not None:
            old_now, old_wall = self.last_budget_clock
            if now > old_now:
                rate = max(0., wall-old_wall)/(now-old_now)
                self.seconds_per_step = rate if self.seconds_per_step is None else .9*self.seconds_per_step+.1*rate
        self.last_budget_clock = (now, wall)
        if misc and misc.max_walltime_limit and self.seconds_per_step and self.seconds_per_step > 0:
            reserve = max(self.p.walltime_reserve, self.p.walltime_reserve_fraction*misc.max_walltime_limit)
            remaining = min(remaining, max(0., misc.max_walltime_limit-reserve-wall)/self.seconds_per_step)
        return remaining

    def _motion_command(self, obs, now, angles, sites):
        started = time.perf_counter()
        self.remaining_budget = self._budget(now)
        self.wall_value.refresh(self.grid, obs, tuple(self.radio.bombs.values()), now)
        self.planner.inventory = self.carried_bombs_count()
        self.health_history.append((now, float(self.drone_health)))
        while self.health_history and self.health_history[0][0] < now-60:
            self.health_history.popleft()
        recent_damage = max(h for _, h in self.health_history)-self.drone_health
        self.approach_allowed = self.drone_health >= 25 and recent_damage < 3
        self._record_time('opportunity_field', started)
        return super()._motion_command(obs, now, angles, sites)

    def _close_local(self, now, reason):
        record = self.missions.records.get(self.local_key)
        if record is not None and record.status not in TERMINAL:
            self.missions.cancel(self.local_key, now, reason)
            self.local_next = max(self.local_next, now+120)
            self.fusion_counts['cancel_'+reason] += 1

    def _placement_task(self, drone, obs, now):
        started = time.perf_counter()
        try:
            return self._placement_task_impl(obs, now)
        finally:
            self._record_time('opportunity_local', started)

    def _placement_task_impl(self, obs, now):
        inventory = self.carried_bombs_count()
        if self.opportunity.initial_inventory is None:
            self.opportunity.initial_inventory = inventory
        record = self.missions.records.get(self.local_key)
        if record is not None and record.status in TERMINAL:
            if self.last_local_record != record.task.key:
                self.local_spent += record.active_steps
                self.last_local_record = record.task.key
                self.local_next = max(self.local_next, now+120)
            self.local_key = None
            record = None
        current = 0. if obs.position is None else self.wall_value.value(obs.position)
        threshold, reserve = self.opportunity.threshold(now, inventory, self.remaining_budget,
                                                        self.wall_value.scale, current)
        if record is not None:
            value = self.wall_value.value(record.task.target)
            if (inventory <= 0 or reserve or not self.approach_allowed
                    or value < .7*threshold):
                self._close_local(now, 'stock_budget_health_or_value')
                record = None
        # Switch motion margins only for a currently executing local approach.
        active = self.missions.active
        approaching = (record is not None and active is record and self.approach_allowed)
        self.fusion_counts['close_approach_steps'] += int(approaching)
        self.motion.p = self.approach_motion_parameters if approaching else self.p
        navigator = self.router.navigator
        requested_parameters = self.approach_planner_parameters if approaching else self.PLANNER_PARAMETERS
        if navigator.p != requested_parameters:
            navigator.p = requested_parameters
            navigator.snapshot = None
        if record is not None or (active is not None and active.task.kind == 'handoff'):
            return ()
        if (inventory <= 0 or reserve or not self.approach_allowed or obs.position is None
                or obs.lidar is None or now < self.local_next or now-self.last_local_sample < 24
                or self.local_attempts >= 2*max(1, self.opportunity.initial_inventory)
                or self.local_spent >= 120*max(1, self.opportunity.initial_inventory)):
            return ()
        self.last_local_sample = now
        peers = [r for r in self.radio.fresh_candidates(now) if r[2] is not None]
        best = nearby_opportunity(self.grid, obs, self.wall_value, self.approach_planner_parameters,
                                   peers, int(self.identifier))
        self.nearby = best
        self.fusion_counts['local_searches'] += 1
        if (best is None or best['value'] < threshold or best['value'] < current+.2*self.wall_value.scale
                or best['value'] < 1.25*current or best['cost'] < 16):
            return ()
        self.local_sequence += 1
        self.local_attempts += 1
        self.local_key = f'opportunity:{self.identifier}:{self.local_sequence}'
        self.fusion_counts['local_offers'] += 1
        self.placement_trace.append(dict(step=now, event='local_offer', key=self.local_key,
                                         current=current, **best))
        # Deadline includes waiting behind an existing mission. Arrival waits
        # for inventory confirmation, never reports success by itself.
        return (NavigationTask(self.local_key, 'opportunity-placement', 'placement', best['target'],
                 benefit=min(300., best['value']/8), cost=best['cost'], created=now,
                 valid_until=now+120, deadline=now+120, max_active=96, min_hold=12,
                 radius=14., speed_limit=1.2, success_event='placement-confirmed'),)

    def _choose_bomb_site(self, obs, now):
        started = time.perf_counter()
        try:
            sites = measured_bomb_sites(obs, tuple(self.radio.bombs.values()))
            safe = release_safe(obs, sites, self.drone_health)
            current = 0. if obs.position is None else self.wall_value.value(obs.position)
            active = self.missions.active
            nearby = current
            if (active is not None and active.task.key == self.local_key
                    and obs.position is not None and math.dist(obs.position, active.task.target) > active.task.radius):
                nearby = self.wall_value.value(active.task.target)
            accepted = self.opportunity.decide(now, self.carried_bombs_count(), self.remaining_budget,
                                               self.wall_value.scale, current, nearby, safe)
            if accepted:
                self.placement_trace.append(dict(event='release_request', **self.opportunity.last,
                    position=list(map(float, obs.position)), known_bombs=len(self.radio.bombs),
                    coverage=self.wall_value.values(obs.position), local_key=self.local_key))
            return accepted
        finally:
            self._record_time('opportunity_timing', started)

    def _try_place_bomb(self, cmd, obs, now):
        before = self.deployment.attempts
        super()._try_place_bomb(cmd, obs, now)
        if self.deployment.attempts > before:
            active = self.missions.active
            self.pending_placement_key = (active.task.key if active is not None
                                          and active.task.key == self.local_key else None)

    def _confirm_placement(self, now):
        before = self.deployment.successes
        super()._confirm_placement(now)
        if self.deployment.successes > before:
            self.opportunity.last_drop = now
            self.fusion_counts['confirmed'] += self.deployment.successes-before
            if self.pending_placement_key is not None:
                self.navigation_event(self.pending_placement_key, 'placement-confirmed')
            self.placement_trace.append(dict(step=now, event='inventory_confirmed',
                inventory=self.carried_bombs_count(), key=self.pending_placement_key))
            self.pending_placement_key = None
            self._close_local(now, 'opportunity_consumed')

    def diagnostics(self):
        result = super().diagnostics()
        result['fusion'] = dict(counts=dict(self.fusion_counts), timing_counts=dict(self.opportunity.counts),
            decision=self.opportunity.last, local_spent=self.local_spent, trace=list(self.placement_trace),
            rankings=list(self.planner.rank_trace), field_counts=dict(self.wall_value.counts),
            known_bomb_identities=[list(k) for k in sorted(self.radio.bombs)])
        return result
