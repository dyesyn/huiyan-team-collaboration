"""Small, causal shooting controller; no simulator or strategic planner access.

Free flight uses the existing F1 recurrence. Contacts use a dissipative circle
projection against a private local distance field, NOT a prediction of Pymunk's
polygon impulses or rebound. A new filtered state replaces this model each step.
"""
from collections import Counter, deque
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

from swarm_rescue.solutions.components.command_pose import CommandDynamics as Dynamics


@dataclass(frozen=True)
class ShootingParameters:
    horizon: int = 10
    block: int = 5
    radius: float = 15.
    field_resolution: float = 4.
    field_half_width: float = 128.
    stall_window: int = 18
    recovery_steps: int = 12
    failure_steps: int = 54


def free_step(states, actions):
    """Vectorized CommandDynamics.predict, with the same integration order."""
    x = np.asarray(states, float).copy()
    u = np.clip(np.asarray(actions, float), -1., 1.)
    force = u[:, :2] / np.maximum(1., np.linalg.norm(u[:, :2], axis=1))[:, None]
    c, s = np.cos(x[:, 4]), np.sin(x[:, 4])
    world = np.column_stack((c*force[:, 0]-s*force[:, 1],
                             s*force[:, 0]+c*force[:, 1]))
    x[:, :2] += Dynamics.A*x[:, 2:4] + Dynamics.B*world
    x[:, 2:4] = Dynamics.D*x[:, 2:4] + Dynamics.C*world
    x[:, 4] += Dynamics.TURN*u[:, 2]
    return x


class LocalField:
    """Private 4px navigation raster from confirmed cells and live range hits."""
    def __init__(self, state, grid, ranges, angles, p, waived=None):
        self.res = p.field_resolution
        self.origin = state[:2] - p.field_half_width
        n = int(2*p.field_half_width/self.res)+1
        axis = np.arange(n)*self.res
        xx, yy = np.meshgrid(self.origin[0]+axis, self.origin[1]+axis)
        rr = np.floor((grid.height/2-yy)/grid.p.resolution).astype(int)
        cc = np.floor((xx+grid.width/2)/grid.p.resolution).astype(int)
        valid = (rr >= 0) & (rr < grid.rows) & (cc >= 0) & (cc < grid.cols)
        occ = ~valid
        r, c = rr[valid], cc[valid]
        solid = (grid.state[r, c] == 2) | (grid.state[r, c] == 3)
        if waived is not None:
            solid &= ~((grid.state[r, c] == 2) & waived[r, c])
        occ[valid] = solid
        hit = np.isfinite(ranges) & (ranges >= 0.) & (ranges < grid.p.lidar_range-1.)
        directions = angles[hit] + state[4]
        ends = state[:2] + ranges[hit, None]*np.column_stack((np.cos(directions), np.sin(directions)))
        cells = np.rint((ends-self.origin)/self.res).astype(int)
        good = (cells >= 0).all(axis=1) & (cells < n).all(axis=1)
        cells = cells[good]
        occ[cells[:, 1], cells[:, 0]] = True
        # EDT reports centre-to-centre distance. Half a raster cell accounts
        # for raster extent without changing the real map or planning margin.
        pixels = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5)
        self.distance = np.minimum(pixels, n).astype(float)*self.res-self.res/2
        self.gy, self.gx = np.gradient(self.distance, self.res)
        norm = np.maximum(1e-6, np.hypot(self.gx, self.gy))
        self.gx /= norm
        self.gy /= norm
        self.n = n

    def sample(self, positions):
        uv = np.clip((positions-self.origin)/self.res, 0., self.n-1.001)
        c, r = uv[:, 0].astype(int), uv[:, 1].astype(int)
        fx, fy = uv[:, 0]-c, uv[:, 1]-r
        def interp(a):
            return ((1-fx)*(1-fy)*a[r, c]+fx*(1-fy)*a[r, c+1]
                    +(1-fx)*fy*a[r+1, c]+fx*fy*a[r+1, c+1])
        normal = np.column_stack((self.gx[r, c], self.gy[r, c]))
        return interp(self.distance), normal


def project_route(points, route):
    """Local arc length, lateral distance and forward tangent of a fixed path."""
    a, v = route[:-1], np.diff(route, axis=0)
    length = np.linalg.norm(v, axis=1)
    t = np.clip(np.sum((points[:, None, :]-a)*v, axis=2)
                / np.maximum(1e-8, length**2), 0., 1.)
    delta = points[:, None, :]-(a+t[..., None]*v)
    d2 = np.sum(delta**2, axis=2)
    chosen = np.argmin(d2, axis=1)
    rows = np.arange(len(points))
    arc = np.r_[0., np.cumsum(length)]
    return (arc[chosen]+t[rows, chosen]*length[chosen],
            np.sqrt(d2[rows, chosen]), v[chosen]/np.maximum(1e-8, length[chosen, None]))


class ShootingController:
    def __init__(self, parameters=ShootingParameters()):
        self.p = parameters
        self.counts = Counter()
        self.history = deque(maxlen=80)
        self.events = []
        self.samples = []
        self.key = None
        self.recovery_until = self.taboo_until = 0
        self.stalled_since = None
        self.failed_force = np.zeros(2)
        self.last_force = np.zeros(2)
        self.last = {}
        self.failure = False
        self.timings = []

    def sequences(self, state, direction, speed):
        """36 open-loop sequences: world thrusts, body thrust/turn and braking."""
        H, B = self.p.horizon, self.p.block
        rotations = (-1., 0., 1.)
        desired_heading = math.atan2(direction[1], direction[0])
        heading_error = (desired_heading-state[4]+math.pi) % (2*math.pi)-math.pi
        turn = float(np.clip(heading_error/Dynamics.TURN/max(1, H), -1., 1.))
        brake = -state[2:4]/max(1., float(np.linalg.norm(state[2:4])))
        steady = direction*min(1., speed*(1-Dynamics.D)/Dynamics.C)
        specs = []
        for offset in (0., math.pi/4, -math.pi/4, math.pi/2, -math.pi/2,
                       math.pi, 3*math.pi/4, -3*math.pi/4):
            c, s = math.cos(offset), math.sin(offset)
            force = np.array([c*direction[0]-s*direction[1], s*direction[0]+c*direction[1]])
            specs.extend([(force, steady, turn), (force, np.zeros(2), 0.)])
        for force in (direction, .5*direction, brake, np.zeros(2)):
            for rotation in rotations:
                specs.append((force, brake if np.dot(force, direction) > .4 else steady, rotation))
        # Explicit body-forward and body-reverse while turning. These curves
        # differ from world-fixed lateral thrust even for the same turn input.
        for thrust in (1., -1.):
            for rotation in rotations:
                specs.append((None, thrust, rotation))
        specs.extend([(steady, steady, turn), (brake, np.zeros(2), turn)])
        seq = np.zeros((len(specs), H, 3))
        for k, (first, second, rotation) in enumerate(specs):
            seq[k, :, 2] = rotation
            if first is None:
                seq[k, :, 0] = second
                continue
            headings = state[4]+Dynamics.TURN*rotation*np.arange(H)
            world = np.repeat(np.asarray(first)[None, :], H, axis=0)
            world[B:] = second
            c, s = np.cos(headings), np.sin(headings)
            seq[k, :, 0] = c*world[:, 0]+s*world[:, 1]
            seq[k, :, 1] = -s*world[:, 0]+c*world[:, 1]
        return np.clip(seq, -1., 1.)

    def choose(self, state, route, speed, field, now, key, *, holding=False,
               contact=False, remaining=None, record=True, preferred_heading=None):
        started = time.perf_counter()
        state = np.asarray(state, float)[:5].copy()
        route = np.asarray(route, float)
        route = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-5]]
        if len(route) < 2:
            route = np.vstack((state[:2], state[:2]+[1e-4, 0.]))
        initial_arc, initial_dev, tangent = project_route(state[None, :2], route)
        direction = tangent[0]
        if preferred_heading is not None:
            direction = np.array([math.cos(preferred_heading), math.sin(preferred_heading)])
        if key != self.key:
            self.key = key
            self.history.clear()
            self.stalled_since = None
            self.recovery_until = self.taboo_until = 0
            self.failure = False
        distance, _ = field.sample(state[None, :2])
        if record:
            metric = float(remaining) if remaining is not None else float(np.linalg.norm(route[-1]-state[:2]))
            self.history.append((now, metric, state[:2].copy()))
            old = [s for s in self.history if now-s[0] >= self.p.stall_window]
            stalled = bool(old and metric > 18. and old[-1][1]-metric < 2.
                           and np.linalg.norm(state[:2]-old[-1][2]) < 6. and not holding and not contact)
            if stalled:
                self.counts['no_progress_steps'] += 1
                if distance[0] < self.p.radius+8:
                    self.counts['contact_no_progress_steps'] += 1
                if self.stalled_since is None:
                    self.stalled_since = now
                if now >= self.recovery_until:
                    self.failed_force = self.last_force.copy()
                    self.recovery_until = now+self.p.recovery_steps
                    self.taboo_until = now+2*self.p.recovery_steps
                    self.counts['recoveries'] += 1
                    self.events.append(dict(step=now, event='recovery', key=key,
                        position=state[:2].tolist(), failed_force=self.failed_force.tolist()))
                self.failure = now-self.stalled_since >= self.p.failure_steps
            else:
                if self.stalled_since is not None:
                    self.events.append(dict(step=now, event='progress_resumed', key=key,
                        stalled_since=self.stalled_since, position=state[:2].tolist()))
                self.stalled_since = None
        recovering = now < self.recovery_until and not contact and not holding
        seq = self.sequences(state, direction, speed)
        x = np.repeat(state[None, :], len(seq), axis=0)
        scores = np.zeros(len(seq))
        contacts = np.zeros(len(seq), int)
        pressure = np.zeros(len(seq))
        trajectory = []
        # A surface-contact placement is a distinct upstream target: its centre
        # can be unreachable. Contact stopping remains owned by ContactMotion.
        for h in range(self.p.horizon):
            old_pos = x[:, :2].copy()
            old_heading = x[:, 4].copy()
            x = free_step(x, seq[:, h])
            dist, normal = field.sample(x[:, :2])
            touch = dist < self.p.radius
            c, s = np.cos(old_heading), np.sin(old_heading)
            world_force = np.column_stack((c*seq[:, h, 0]-s*seq[:, h, 1],
                                            s*seq[:, h, 0]+c*seq[:, h, 1]))
            inward_force = np.maximum(0., -np.sum(world_force*normal, axis=1))
            pressure += touch*inward_force
            contacts += touch
            # Dissipative projection is deliberately pessimistic about bounce.
            # Do not project an initially penetrating noisy pose across a wall.
            penetration = np.clip(self.p.radius-dist, 0., 4.)
            x[:, :2] += touch[:, None]*normal*penetration[:, None]
            inward_v = np.minimum(0., np.sum(x[:, 2:4]*normal, axis=1))
            x[:, 2:4] -= touch[:, None]*inward_v[:, None]*normal
            x[:, 2:4] *= np.where(touch, .85, 1.)[:, None]
            trajectory.append(x.copy())
            speed_now = np.linalg.norm(x[:, 2:4], axis=1)
            overspeed = np.maximum(0., speed_now-speed)
            scores -= .8*overspeed**2
            scores -= (.08 if contact else .18)*touch
            # A single useful scrape has little cost. Sustained inward thrust
            # without displacement has growing cost, unlike a fixed crash veto.
            moved = np.linalg.norm(x[:, :2]-old_pos, axis=1)
            scores -= (0.05 if contact else 1.4)*touch*inward_force*np.maximum(0., 1.-moved)
            if recovering:
                scores += .1*np.minimum(dist, self.p.radius+16.)
            if now < self.taboo_until and not contact:
                similarity = np.sum(world_force*self.failed_force, axis=1)
                scores -= 1.5*touch*np.maximum(0., similarity-.2)
            if holding:
                scores -= .4*np.sum((x[:, :2]-route[-1])**2, axis=1)+2.*speed_now**2
        trajectory = np.stack(trajectory)
        all_arc, all_dev, _ = project_route(trajectory[:, :, :2].reshape(-1, 2), route)
        all_arc, all_dev = all_arc.reshape(self.p.horizon, -1), all_dev.reshape(self.p.horizon, -1)
        scores += np.sum(.15*(all_arc-initial_arc[0])-(.012 if recovering else .035)*all_dev**2, axis=0)
        arc, dev, tangent_h = project_route(x[:, :2], route)
        scores += 2.*(arc-initial_arc[0])
        scores += .4*np.sum(x[:, 2:4]*tangent_h, axis=1)
        scores -= .35*np.linalg.norm(x[:, :2]-route[-1], axis=1)
        heading_error = (np.arctan2(tangent_h[:, 1], tangent_h[:, 0])-x[:, 4]+math.pi)%(2*math.pi)-math.pi
        scores -= .18*heading_error**2
        # Discourage turn reversals without preventing urgent predicted braking.
        if self.last and 'command' in self.last:
            scores -= .12*(seq[:, 0, 2]-self.last['command'][2])**2
        best = int(np.argmax(scores))
        action = seq[best, 0].copy()
        c, s = math.cos(state[4]), math.sin(state[4])
        self.last_force = np.array([c*action[0]-s*action[1], s*action[0]+c*action[1]])
        self.last = dict(step=int(now), key=key, position=state[:2].tolist(), velocity=state[2:4].tolist(),
            heading=float(state[4]), remaining=remaining, command=action.tolist(),
            predicted_advance=float(arc[best]-initial_arc[0]), predicted_contacts=int(contacts[best]),
            inward_pressure=float(pressure[best]), clearance=float(distance[0]),
            recovery=bool(recovering), holding=bool(holding), contact=bool(contact),
            navigation_failure=bool(self.failure), candidate_count=len(seq))
        elapsed = time.perf_counter()-started
        self.timings.append(elapsed)
        self.counts['selections'] += 1
        if record:
            self.samples.append(self.last.copy())
        return dict(forward=float(action[0]), lateral=float(action[1]), rotation=float(action[2]),
                    grasper=0, place_bomb=0)
