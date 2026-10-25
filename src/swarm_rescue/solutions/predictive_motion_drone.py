"""Opt-in motion replacement around a supplied, unchanged stable drone class.

Use with_predictive_motion(BaselineV3Drone). The default factory is untouched.
All F1, map, planner, task producer, team, radio, bomb and S1 methods stay inherited.
"""
import math
import time
import numpy as np

from swarm_rescue.solutions.components.path_navigation import WaypointMotion
from swarm_rescue.solutions.components.shooting_control import LocalField, ShootingController
from swarm_rescue.solutions.experiment_motion import safe_command


class PredictiveMotion(WaypointMotion):
    def __init__(self, old, owner):
        super().__init__(old.identifier, old.team_size, old.p)
        self.owner = owner
        self.controller = ShootingController()
        self.context = None
        self.feedback_calls = 0
        self.bind_timings = []

    def bind(self, obs, grid, now, angles, sites, waypoint):
        started = time.perf_counter()
        f = getattr(grid, 'pose_filter', None)
        valid = (f is not None and f.x is not None and f.last_step == now
                 and np.isfinite(f.x[:5]).all() and obs.position is not None
                 and obs.heading is not None and obs.lidar is not None)
        self.context = None
        if not valid:
            return
        x = f.x[:5].copy()  # current causal forward estimate, never latest/smooth
        ranges = self._navigation_lidar(obs, angles, sites)
        if ranges is None or not np.isfinite(ranges).any():
            return
        record = self.owner.missions.active
        task = None if record is None else record.task
        contact = self.owner.direct_record() is not None
        planner = self.owner.planner if task is None or task.kind == 'frontier' else self.owner.router.navigator
        field = LocalField(x, grid, ranges, angles, self.controller.p,
                           getattr(self.owner.wall_review, 'mask', None))
        remaining = None
        if not contact and waypoint is not None and len(planner.world_path):
            full = planner.world_path[max(0, planner.index-1):]
            route = full[:18].copy()
            from swarm_rescue.solutions.components.shooting_control import project_route
            if len(route) >= 2:
                arc, dev, _ = project_route(x[None, :2], route)
                remaining = float(np.linalg.norm(np.diff(full, axis=0), axis=1).sum()-arc[0]+dev[0])
        elif waypoint is not None:
            route = np.vstack((x[:2], waypoint.position))
        else:
            route = None
        self.context = dict(state=x, field=field, now=now, task=task, contact=contact,
                            route=route, waypoint=waypoint, remaining=remaining)
        self.feedback_calls = 0
        self.bind_timings.append(time.perf_counter()-started)

    def _feedback(self, obs, angle, speed, brake=False):
        q = self.context
        if q is None:
            self.modes['sensor_missing'] += 1
            return safe_command(np.zeros(2), 0.)
        x = q['state']
        task = q['task']
        if q['contact']:
            route = np.vstack((x[:2], task.target))
        elif q['route'] is not None and len(q['route']) >= 2:
            route = q['route']
        else:
            route = np.vstack((x[:2], x[:2]+48*np.array([math.cos(angle), math.sin(angle)])))
        if brake:
            route = np.vstack((x[:2], x[:2]+1e-4*np.array([math.cos(angle), math.sin(angle)])))
        key = 'local-heading' if task is None else task.key
        result = self.controller.choose(x, route, 0. if brake else max(0., speed), q['field'], q['now'], key,
            holding=brake or speed == 0., contact=q['contact'], remaining=q['remaining'],
            record=self.feedback_calls == 0,
            preferred_heading=angle if self.feedback_calls > 0 or q['contact'] else None)
        self.feedback_calls += 1
        return result

    def command(self, obs, grid, teammates, now, angles, bomb_positions=()):
        q = self.context
        if q is None:
            self.modes['sensor_missing'] += 1
            return safe_command(np.zeros(2), 0.)
        if self.waypoint is None:
            # Preserve the existing reactive request when the upstream planner
            # has supplied no route. Its force/turn request still goes to MPC.
            return super().command(obs, grid, teammates, now, angles, bomb_positions)
        delta = np.asarray(self.waypoint.position)-q['state'][:2]
        self.travel_angle = math.atan2(delta[1], delta[0])
        command = self._feedback(obs, self.travel_angle, self.waypoint.speed,
                                 brake=self.waypoint.speed == 0.)
        recovery = self.controller.last.get('recovery', False)
        mode = 'escape' if recovery else 'cruise'
        self.modes[mode] += 1
        self.guided_steps += 1
        self.last_navigation = self.controller.last.copy()
        return command


class PredictivePathAdapter:
    def __init__(self, owner, original):
        self.owner, self.original = owner, original

    def command(self, motion, obs, grid, peers, now, angles, sites, waypoint):
        motion.bind(obs, grid, now, angles, sites, waypoint)
        # ContactMotion still owns measured contact stopping and bookkeeping.
        # Its _feedback call is the only part replaced during a contact task.
        command, mode = self.original.command(motion, obs, grid, peers, now, angles, sites, waypoint)
        q = motion.context
        if (q is not None and motion.controller.failure and not q['contact']
                and q['task'] is not None and q['task'].kind != 'placement'):
            task = q['task']
            planner = self.owner.planner if task.kind == 'frontier' else self.owner.router.navigator
            planner._clear('controller_no_progress', now, failed=True)
            self.owner.missions.finish(task.key, now, 'failed', 'controller_no_progress')
            motion.controller.events.append(dict(step=now, event='navigation_failed', key=task.key))
            motion.controller.counts['navigation_failures'] += 1
            motion.controller.failure = False
        return command, mode


def with_predictive_motion(base, enabled=True):
    if not enabled:
        return base

    class PredictiveDrone(base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.motion = PredictiveMotion(self.motion, self)
            self.path_motion = PredictivePathAdapter(self, self.path_motion)

    PredictiveDrone.__name__ = 'Predictive'+base.__name__
    return PredictiveDrone
