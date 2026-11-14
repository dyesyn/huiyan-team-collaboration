"""Eligible release-centre placement and completion-consistent exploration.

Only measured wall returns, held facts and actual received reports are used.
The station veto, source clocks, original map, pulse confirmation and hard
deadline remain authoritative. Invalid sites are not historical opportunities.
"""
from collections import Counter, deque
import math
import numpy as np
from swarm_rescue.solutions.station_scheduled_drone import StationScheduledDrone
from swarm_rescue.solutions.components.task_consistency import (
    ConsistentBoundaryPlanner, SpatialProgressExecutor, EligibleOpportunityTiming,
)
from swarm_rescue.solutions.components.mission_manager import NavigationTask, TERMINAL


def release_geometry(position, surface):
    """A contact motion endpoint and its expected centre, independent of grid class."""
    delta = np.asarray(surface, float) - position
    direction = delta / max(1.e-9, float(np.linalg.norm(delta)))
    # Contact execution brakes 16px before its endpoint. Thus surface-2
    # corresponds to a centre 18px before the measured wall surface.
    return np.asarray(surface) - 2. * direction, np.asarray(surface) - 18. * direction


class TaskConsistentDrone(StationScheduledDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.boundary = ConsistentBoundaryPlanner(int(self.identifier))
        self.swarm_planner = self.boundary
        self.motion = SpatialProgressExecutor(int(self.identifier), self._team_size, self.p)
        self.consistency_counts = Counter()
        self.consistency_events = deque(maxlen=512)
        self.rejected_sites = []
        self.placement_obs = None
        self.finish_wait_since = None
        self.wall_value.final = self._eligible_gain
        self.opportunity = EligibleOpportunityTiming(
            self._site_allowed, lambda: None if self.placement_obs is None else self.placement_obs.position,
            lambda: tuple(sorted(self.radio.bombs)), self._history_value)

    def _site_allowed(self, point, now):
        if point is None or np.shape(point) != (2,) or not np.isfinite(point).all():return False
        if self.station_gate.forbidden(point):return False
        if any(math.dist(point, e[3]) < 36. for e in self.radio.bombs.values()):return False
        if any(math.dist(point, r[4]) < 36. for r in self.intents.blocking(now)):return False
        return not any(now < until and math.dist(point, site) < self.grid.p.resolution
                       for site, until in self.rejected_sites)

    def _history_value(self, point, now):
        if self.placement_obs is None:return 0.
        return self._station_raw_value(self.grid, self.placement_obs,
            tuple(self.radio.bombs.values()), now, point)['remaining']

    def _eligible_gain(self, grid, obs, events, now, position=None):
        point = obs.position if position is None else position
        if not self._site_allowed(point, now):
            self.consistency_counts['ineligible_value_queries'] += 1
            # Compatibility value for inherited release guards. Availability
            # is checked before ranking/history; this zero is never sampled.
            return dict(raw_total=0., total=0., confirmed_remaining=0., remaining=0.,
                        discounted=0., refuted=0., site_forbidden=True)
        return self._station_raw_value(grid, obs, events, now, point)

    def _cancel_contact(self, record, now, reason):
        info = self.direct_targets[record.task.key]
        point = info['release_center']
        intent = self.intents.own
        had_intent = intent is not None and intent[6] == 'active'
        self._close_local(now, reason)
        self.intents.finish('cancelled', now)
        self.rejected_sites.append((tuple(point), now + 60))
        self.consistency_counts[reason] += 1
        self.consistency_events.append(dict(step=now, event=reason, key=record.task.key,
            release_center=list(point), had_active_intent=had_intent))

    def _placement_task_impl(self, obs, now):
        self.placement_obs = obs
        stock = self.carried_bombs_count()
        if self.opportunity.initial_inventory is None:self.opportunity.initial_inventory = stock
        self.opportunity.limit = self._misc_data.max_timestep_limit
        self.rejected_sites = [(p, end) for p, end in self.rejected_sites if now < end]
        record = self.missions.records.get(self.local_key)
        if record is not None:
            info = self.direct_targets[record.task.key]
            if record.status not in TERMINAL:
                point = obs.position if info.get('contact_step') is not None else info['release_center']
                if not self._site_allowed(point, now):
                    self._cancel_contact(record, now, 'release_site_invalidated')
                elif stock <= 0 or self.resource_critical or self.remaining_budget < 24:
                    self._cancel_contact(record, now, 'contact_resource_end')
                elif info.get('contact_step') is None and record.active_steps >= 128:
                    self._cancel_contact(record, now, 'contact_travel_timeout')
                elif info.get('contact_step') is not None and now - info['contact_step'] >= 32:
                    self._cancel_contact(record, now, 'contact_settle_timeout')
                else:return ()
            if record.status in TERMINAL:
                if info.get('ended') is None:
                    info.update(ended=now, status=record.status, reason=record.reason,
                                end_health=float(self.drone_health))
                    self.local_spent += record.active_steps
                    self.direct_events.append(dict(step=now, event='contact_end', key=record.task.key,
                        status=record.status, reason=record.reason, active_steps=record.active_steps))
                # Actual effort stays in diagnostics. A newly illegal site
                # does not exhaust all later legal opportunities for the flight.
                cooldown = 12 if record.reason == 'release_site_invalidated' else (
                    24 if record.status == 'succeeded' else 60)
                self.local_next = now + cooldown
                self.local_key = None
                self.contact_history.clear()
        if (stock <= 0 or self.resource_critical or self.remaining_budget < 140
                or obs.position is None or obs.heading is None or obs.lidar is None
                or now < self.local_next or now - self.last_portfolio < 24):return ()
        self.last_portfolio = now
        events = tuple(self.radio.bombs.values())
        walls = np.argwhere(self.grid.state == 2)
        if not len(walls):return ()
        wx, wy = self.grid.cx[walls[:, 0], walls[:, 1]], self.grid.cy[walls[:, 0], walls[:, 1]]
        pool = [];seen = set()
        for i in range(0, len(obs.lidar), 3):
            distance = float(obs.lidar[i])
            if not math.isfinite(distance) or not 24 <= distance < self.p.lidar_range - self.p.no_hit_margin:continue
            angle = obs.heading + self.portfolio_angles[i]
            surface = obs.position + distance * np.array([math.cos(angle), math.sin(angle)])
            if np.min(np.hypot(wx - surface[0], wy - surface[1])) > 20:continue
            target, center = release_geometry(obs.position, surface)
            rr, cc, valid = self.grid.indices(*center)
            if not bool(valid):continue
            cell = int(rr), int(cc)
            if cell in seen or self.grid.nonwall.mask[cell]:continue
            if not self._site_allowed(center, now):
                self.consistency_counts['candidate_site_rejected_before_ranking'] += 1
                continue
            seen.add(cell)
            cost = float(np.linalg.norm(target - obs.position))
            pool.append(dict(target=target, release_center=center, surface=surface, cost=cost,
                             estimate=self.wall_value.value(center) - 1.5 * cost))
        # Forbidden sites cannot occupy the shortlist or inflate its threshold.
        ranked = sorted(pool, key=lambda q: -q['estimate'])[:12]
        for item in ranked:
            item['gain'] = self.wall_value.final(self.grid, obs, events, now, item['release_center'])
            item['utility'] = item['gain']['remaining'] - 1.5 * item['cost']
        self.consistency_counts['eligible_candidate_queries'] += len(ranked)
        if not ranked:return ()
        quality = max(ranked, key=lambda q: q['gain']['remaining'])
        self.opportunity.site = quality['release_center']
        try:
            threshold, _ = self.opportunity.threshold(now, stock, self.remaining_budget,
                self.wall_value.scale, quality['gain']['remaining'])
        finally:self.opportunity.site = None
        eligible = [q for q in ranked if q['gain']['remaining'] >= max(threshold, .90 * self.wall_value.scale)]
        self.consistency_events.append(dict(step=now, event='eligible_search', stock=stock,
            candidates=len(pool), evaluated=len(ranked), threshold=threshold,
            best_eligible_gain=quality['gain']['remaining'], lifetime_attempts=self.local_attempts,
            effort_spent=self.local_spent))
        if not eligible:return ()
        best = max(eligible, key=lambda q: q['utility'])
        self.local_sequence += 1
        self.local_attempts += 1
        self.local_key = f'legal-wall-contact:{self.identifier}:{self.local_sequence}'
        self.direct_targets[self.local_key] = dict(key=self.local_key, created=now,
            target=tuple(best['target']), surface=tuple(best['surface']),
            release_center=tuple(best['release_center']), predicted=best['gain'],
            scale=self.wall_value.scale, threshold=threshold, cost=best['cost'],
            started=None, ended=None, contact_step=None)
        self.direct_counts['offers'] += 1
        self.direct_events.append(dict(step=now, event='surface_offer', **self.direct_targets[self.local_key]))
        return (NavigationTask(self.local_key, 'eligible-wall-contact', 'placement', best['target'],
            min(300., best['gain']['remaining'] / 8), best['cost'], now, now + 212, now + 212,
            interruptible=False, radius=0., speed_limit=1.8, min_hold=8, max_active=160,
            success_event='placement-confirmed', failure_conditions=()),)

    def _boundary_inputs(self, obs, now, angles):
        result = super()._boundary_inputs(obs, now, angles)
        if not self.boundary.certificate.get('complete', False):self.finish_wait_since = None
        return result

    def _submit_boundary(self, now, reason):
        if 'hard deadline' not in reason:
            busy = [i for i, r in self.swarm.fresh(now).items()
                    if i != int(self.identifier) and r['kind'] == 'placement' and r['inventory'] > 0]
            if busy:
                if self.finish_wait_since is None:self.finish_wait_since = now
                if now - self.finish_wait_since < 160:
                    self.consistency_counts['bounded_received_placement_wait'] += 1
                    return
        return super()._submit_boundary(now, reason)

    def diagnostics(self):
        result = super().diagnostics()
        result['version'] = 'station-task-consistency-v1'
        result['task_consistency'] = dict(counts=dict(self.consistency_counts),
            events=list(self.consistency_events), opportunity_counts=dict(self.opportunity.counts),
            legal_history=list(self.opportunity.site_history), attempts=self.local_attempts,
            effort_spent=self.local_spent, remaining_task_time_bounded=True)
        return result
