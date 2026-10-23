"""Opt-in local experiment: execute selected near-wall placement targets directly.

The stable public factory is unchanged. This intentionally bypasses Motion's
avoid/emergency/escape and team corrections only for a bounded placement task.
All inputs remain local legal measurements and native received map/bomb data.
"""
from collections import Counter, deque
from dataclasses import replace
import copy
import math
import numpy as np

from swarm_rescue.solutions.baseline_v2 import BaselineV2Drone
from swarm_rescue.solutions.components.mission_manager import TERMINAL
from swarm_rescue.solutions.components.path_navigation import PathMotionAdapter
from swarm_rescue.solutions.components.mission_navigation import MissionTeamBehavior
from swarm_rescue.solutions.experiment_motion import safe_command


class DirectPathMotion(PathMotionAdapter):
    def __init__(self, owner):
        self.owner = owner

    def command(self, motion, obs, grid, peers, now, angles, sites, waypoint):
        record = self.owner.direct_record()
        if record is None:
            return super().command(motion, obs, grid, peers, now, angles, sites, waypoint)
        # A missing state is not an obstacle-avoidance heuristic.
        if obs.position is None or obs.heading is None or obs.velocity is None:
            return safe_command(np.zeros(2), 0.), 'sensor_missing'
        target = record.task.target
        delta = np.asarray(target)-obs.position
        distance = float(np.linalg.norm(delta))
        angle = math.atan2(delta[1], delta[0])
        shadow = None
        if now % 6 == 0:
            # Passive counterfactual on a copy: no extra sensor reads or
            # changes to actual Motion state from the veto being measured.
            probe = copy.deepcopy(motion)
            native, native_mode = super().command(probe, obs, grid, peers, now,
                                                   angles, sites, waypoint)
            shadow = dict(command=native, mode=native_mode)
            self.owner.direct_counts['shadow_'+native_mode] += 1
        holding = distance <= record.task.radius
        speed = 0. if holding else min(record.task.speed_limit, max(.3, distance/8.))
        command = motion._feedback(obs, angle, speed, brake=holding)
        motion.waypoint = waypoint
        motion._navigation_task_active = True
        motion.travel_angle = angle
        motion.positions.append((now, obs.position.copy()))
        while motion.positions and now-motion.positions[0][0] > motion.p.stuck_window:
            motion.positions.popleft()
        motion.modes['direct_approach'] += 1
        self.owner.direct_counts['direct_steps'] += 1
        info = self.owner.direct_targets[record.task.key]
        if info['started'] is None:
            info.update(started=now, start_health=float(self.owner.drone_health))
            self.owner.direct_events.append(dict(step=now, event='direct_start', key=record.task.key))
        self.owner.direct_samples.append(dict(step=now, key=record.task.key,
            position=obs.position.copy(), velocity=obs.velocity.copy(), heading=float(obs.heading),
            target=target, distance=distance, command=command.copy(), shadow=shadow,
            health=float(self.owner.drone_health), holding=holding,
            waypoint=None if waypoint is None else waypoint.position,
            lidar_min=None if obs.lidar is None else float(np.nanmin(obs.lidar))))
        return command, 'direct_approach'


class DirectTeamBehavior(MissionTeamBehavior):
    def __init__(self, owner):
        super().__init__(int(owner.identifier), owner.p)
        self.owner = owner

    def command(self, obs, grid, radio, motion, now, angles, sites, ordinary, mode):
        if self.owner.direct_record() is not None and mode == 'direct_approach':
            self.maintain_transfer(radio, motion, now)
            self.mode = 'direct_approach'
            return ordinary
        return super().command(obs, grid, radio, motion, now, angles, sites, ordinary, mode)


class DirectApproachDrone(BaselineV2Drone):
    """Same candidate producer; only execution of selected high-value tasks changes."""
    DIRECT_CLEARANCE = 48.  # observed WALL distance, not evaluator geometry
    DIRECT_RADIUS = 6.

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.direct_counts = Counter()
        self.direct_targets = {}
        self.direct_events = deque(maxlen=256)
        self.direct_samples = deque(maxlen=2048)
        self.direct_decisions = deque(maxlen=2048)
        self.path_motion = DirectPathMotion(self)
        self.team = DirectTeamBehavior(self)

    def direct_record(self):
        record = self.missions.active
        if (record is not None and record.task.key in self.direct_targets
                and record.task.key == self.local_key and record.status not in TERMINAL):
            return record
        return None

    def _placement_task_impl(self, obs, now):
        record = self.missions.records.get(self.local_key)
        if record is not None and record.task.key in self.direct_targets:
            info = self.direct_targets[record.task.key]
            if record.status not in TERMINAL:
                gain = self.wall_value.final(self.grid, obs, tuple(self.radio.bombs.values()), now,
                                             record.task.target)
                # Keep the original threshold history; do not invent a new
                # release threshold or count speculative walls as value.
                current = self.wall_value.final(self.grid, obs, tuple(self.radio.bombs.values()), now)['remaining']
                self.opportunity.threshold(now, self.carried_bombs_count(), self.remaining_budget,
                                           self.wall_value.scale, current)
                if (self.carried_bombs_count() <= 0 or self.resource_critical
                        or gain['confirmed_remaining'] <= 64 or self.wall_value.disproved(gain)):
                    self._close_local(now, 'direct_resource_or_refuted_wall')
                    self.intents.finish('cancelled', now)
                else:
                    # No radar-blocked / 36-step-no-progress / .55-threshold
                    # retreat. Original 96-active/120-deadline budgets remain.
                    approaching = self.missions.active is record
                    self.motion.p = self.approach_motion_parameters if approaching else self.p
                    return ()
            if record.status in TERMINAL and info.get('ended') is None:
                info.update(ended=now, status=record.status, reason=record.reason,
                            end_health=float(self.drone_health))
                self.direct_events.append(dict(step=now, event='direct_end', key=record.task.key,
                                                status=record.status, reason=record.reason))
        tasks = super()._placement_task_impl(obs, now)
        result = []
        for task in tasks:
            gain = self.wall_value.final(self.grid, obs, tuple(self.radio.bombs.values()), now, task.target)
            wall = np.argwhere(self.grid.state == 2)
            clearance = (math.inf if not len(wall) else float(np.min(np.hypot(
                self.grid.cx[wall[:, 0], wall[:, 1]]-task.target[0],
                self.grid.cy[wall[:, 0], wall[:, 1]]-task.target[1]))))
            if gain['remaining'] >= 1.1*self.wall_value.scale and clearance <= self.DIRECT_CLEARANCE:
                task = replace(task, source='direct-high-value', interruptible=False,
                               radius=self.DIRECT_RADIUS, failure_conditions=())
                self.direct_targets[task.key] = dict(key=task.key, created=now, target=task.target,
                    predicted=gain, scale=self.wall_value.scale, observed_clearance=clearance,
                    started=None, ended=None, deadline=task.deadline, active_budget=task.max_active)
                self.direct_counts['offers'] += 1
                self.direct_events.append(dict(step=now, event='direct_offer', **self.direct_targets[task.key]))
            result.append(task)
        return tuple(result)

    def _choose_bomb_site(self, obs, now):
        record = self.direct_record()
        if record is not None and (obs.position is None
                or math.dist(obs.position, record.task.target) > record.task.radius):
            self.direct_counts['early_release_blocked'] += 1
            return False
        accepted = super()._choose_bomb_site(obs, now)
        if record is not None:
            self.direct_counts['arrival_release_checks'] += 1
            self.direct_decisions.append(dict(step=now, key=record.task.key,
                distance=math.dist(obs.position, record.task.target),
                decision=dict(self.opportunity.last), accepted=bool(accepted),
                intent=self.intents.own))
            if accepted:
                self.direct_counts['arrival_requests'] += 1
                self.direct_events.append(dict(step=now, event='direct_request', key=record.task.key,
                    position=obs.position.copy(), distance=math.dist(obs.position, record.task.target)))
        return accepted

    def diagnostics(self):
        result = super().diagnostics()
        result['direct_approach'] = dict(counts=dict(self.direct_counts), targets=list(self.direct_targets.values()),
                                          events=list(self.direct_events))
        return result
