"""Opt-in motion replacement around a supplied, unchanged stable drone class.

Use with_predictive_motion_v2(BaselineV3Drone). The default factory is untouched.
All F1, map, planner, task producer, team, radio, bomb and S1 methods stay inherited.
"""
import math
import time
import numpy as np

from swarm_rescue.solutions.components.path_navigation import WaypointMotion
from swarm_rescue.solutions.components.shooting_control_v2 import LocalField, ShootingController
from swarm_rescue.solutions.experiment_motion import safe_command


class PredictiveMotionV2(WaypointMotion):
    def __init__(self, old, owner):
        super().__init__(old.identifier, old.team_size, old.p)
        self.owner = owner
        self.controller = ShootingController()
        self.context = None
        self.feedback_calls = 0
        self.bind_timings = []
        self.blocked_since = None
        self.blocked_key = None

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
            from swarm_rescue.solutions.components.shooting_control_v2 import project_route
            if len(route) >= 2:
                arc, dev, _ = project_route(x[None, :2], route)
                remaining = float(np.linalg.norm(np.diff(full, axis=0), axis=1).sum()-arc[0]+dev[0])
        elif waypoint is not None:
            route = np.vstack((x[:2], waypoint.position))
        else:
            route = None
        self.context = dict(state=x, field=field, now=now, task=task, contact=contact,
                            route=route, waypoint=waypoint, remaining=remaining,
                            intentional_hold=bool(waypoint is not None and waypoint.speed == 0.))
        blocked=bool(not contact and task is not None and waypoint is not None and waypoint.speed>0
                     and field.blocked(x[:2],waypoint.position,x[4]))
        if task is None or task.key!=self.blocked_key:
            self.blocked_since=None;self.blocked_key=None if task is None else task.key
        if blocked:
            if self.blocked_since is None:self.blocked_since=now
        else:self.blocked_since=None
        self.context['live_route_blocked']=blocked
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
            # The target denotes a wall surface, not a reachable body centre.
            # Brake at live measured contact so the original ContactMotion can
            # satisfy its unchanged 8-step stop/32px predicate and settle.
            if q['field'].contact_ready(x,task.target):
                brake=True;speed=0.
                self.controller.counts['contact_execution_brake_steps']+=1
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
            preferred_heading=angle if self.feedback_calls > 0 or q['contact'] else None,
            health=float(self.owner.drone_health))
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


class PredictivePathAdapterV2:
    def __init__(self, owner, original):
        self.owner, self.original = owner, original

    def command(self, motion, obs, grid, peers, now, angles, sites, waypoint):
        motion.bind(obs, grid, now, angles, sites, waypoint)
        # ContactMotion still owns measured contact stopping and bookkeeping.
        # Its _feedback call is the only part replaced during a contact task.
        command, mode = self.original.command(motion, obs, grid, peers, now, angles, sites, waypoint)
        q = motion.context
        live_blocked=bool(q is not None and motion.blocked_since is not None
                          and now-motion.blocked_since>=6
                          and motion.controller.last.get('predicted_advance',0.)<4.)
        if (q is not None and (motion.controller.failure or live_blocked) and not q['contact']
                and q['task'] is not None and q['task'].kind != 'placement'):
            task = q['task']
            planner = self.owner.planner if task.kind == 'frontier' else self.owner.router.navigator
            reason='controller_live_path_blocked' if live_blocked else motion.controller.failure_reason
            planner._clear(reason, now, failed=True)
            self.owner.missions.finish(task.key, now, 'failed', reason)
            motion.controller.events.append(dict(step=now, event='navigation_failed', key=task.key,reason=reason))
            motion.controller.counts['navigation_failures'] += 1
            motion.controller.failure = False
            command=motion._feedback(obs,motion.travel_angle or q['state'][4],0.,brake=True)
            mode='escape'  # preserve the original team safety arbitration
        return command, mode


def with_predictive_motion_v2(base, enabled=True):
    if not enabled:
        return base

    class PredictiveDrone(base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.motion = PredictiveMotionV2(self.motion, self)
            self.path_motion = PredictivePathAdapterV2(self, self.path_motion)

    PredictiveDrone.__name__ = 'PredictiveV2'+base.__name__
    return PredictiveDrone
