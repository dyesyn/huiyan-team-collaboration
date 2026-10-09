"""Measurement-only test controllers. Baseline modules remain unchanged."""
import math
import time
from dataclasses import replace
import numpy as np

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.solutions.experiment_parameters import DEFAULTS
from swarm_rescue.solutions.experiment_mapping import ExplorationMap, wrap
from swarm_rescue.solutions.experiment_motion import Motion, read_measurements, safe_command
from swarm_rescue.solutions.experiment_radio import Radio
from swarm_rescue.solutions.slice_validation.protocol import EncounterRadio
from swarm_rescue.solutions.slice_validation.memory import VisitMemory


class SliceDrone(DroneAbstract):
    def __init__(self, identifier=None, misc_data=None, settings=None, **kwargs):
        super().__init__(identifier=identifier, misc_data=misc_data, **kwargs)
        self.settings = dict(settings or {})
        self.grid = ExplorationMap(self.size_area, DEFAULTS)
        self.own_grid = ExplorationMap(self.size_area, DEFAULTS)
        self.every_step_grid = ExplorationMap(self.size_area, DEFAULTS)
        self.motion = Motion(int(identifier), misc_data.number_drones, DEFAULTS)
        self.radio = (EncounterRadio(int(identifier), self.grid, DEFAULTS)
                      if self.settings.get('protocol') == 'encounter'
                      else Radio(int(identifier), self.grid, DEFAULTS))
        self.aux = {}
        self.outgoing = ('slice-idle', int(identifier))
        self.batch = None
        self.history = []
        self.sensor_history = []
        self.last_contact_position = None
        self.last_contact = -1000
        self.urge_active = False
        self.urge_episodes = 0
        self.coop_steps = 0
        self.elapsed_control = 0.
        self.calls = 0
        self.delivered_at = None
        self.cooldown_until = 0
        self.raw_under_280_hits = 0
        self.visit_memory = VisitMemory() if self.settings.get('part') == 'memory' else None
        self.memory_samples = []
        self.route_origin = None
        self.route_index = 0
        self.route_laps = 0

    def define_message_for_all(self):
        if isinstance(self.radio, EncounterRadio):
            return self.radio.message()
        result = self.outgoing
        self.outgoing = ('slice-idle', int(self.identifier))
        return result

    def _receive(self, now):
        messages = self.communicator.received_messages
        if isinstance(self.radio, EncounterRadio):
            self.radio.receive(messages, now)
            states = self.radio.fresh_states(now)
        else:
            unwrapped = []
            for sender, message in messages:
                if isinstance(message, tuple) and len(message) == 3 and message[0] == 'slice-native':
                    state, payload = message[1:]
                    if state[0] != self.identifier and 0 <= now - state[1] <= 60:
                        self.aux[state[0]] = state
                    unwrapped.append((sender, payload))
            self.radio.receive(unwrapped, now)
            states = [s for s in self.aux.values() if now - s[1] <= 60]
        if states:
            freshest = max(states, key=lambda s: s[1])
            if freshest[2] is not None:
                # This is a historical measured encounter location, not a
                # claim that an out-of-date teammate is still there.
                self.last_contact_position = np.asarray(freshest[2], float)
                self.last_contact = freshest[1]
        return states

    def _send(self, obs, now):
        pos = None if obs.position is None else tuple(map(float, obs.position))
        vel = None if obs.velocity is None else tuple(map(float, obs.velocity))
        if isinstance(self.radio, EncounterRadio):
            self.radio.prepare(now, pos, vel)
        else:
            self.radio.prepare(now, obs.position, 0)
            payload = self.radio.message()
            if payload[0] == 'experiment-v1':
                self.outgoing = ('slice-native', (int(self.identifier), now, pos, vel), payload)

    def _velocity_command(self, obs, velocity, rotation=None):
        if obs.heading is None or obs.velocity is None:
            return safe_command(np.zeros(2), 0.)
        velocity = np.asarray(velocity, float)
        force = .65 * (velocity - obs.velocity) + velocity / 12.
        c, s = math.cos(obs.heading), math.sin(obs.heading)
        local = np.array([c * force[0] + s * force[1], -s * force[0] + c * force[1]])
        angle = math.atan2(velocity[1], velocity[0]) if np.linalg.norm(velocity) > .2 else obs.heading
        spin = 1.4 * wrap(angle - obs.heading) if rotation is None else rotation
        return safe_command(local, spin)

    def _cooperate(self, obs, states, baseline):
        # Apply only during common-direction, clear-space cruise. Existing
        # emergency/escape/ordinary obstacle responses keep their priority.
        if not states or self.last_mode != 'cruise':
            return baseline
        trend = np.array([math.cos(self.motion.travel_angle), math.sin(self.motion.travel_angle)])
        compatible = []
        spread = np.zeros(2)
        for _, _, pos, vel in states:
            if pos is None or vel is None:
                continue
            peer_velocity = np.asarray(vel)
            if np.linalg.norm(peer_velocity) < .6 or np.dot(peer_velocity, trend) / np.linalg.norm(peer_velocity) < .5:
                continue
            delta = obs.position - np.asarray(pos)
            distance = float(np.linalg.norm(delta))
            if distance <= 230:
                compatible.append(peer_velocity)
                if distance < 180:
                    spread += .9 * (1 - distance / 180) * delta / max(1., distance)
        if not compatible:
            return baseline
        target = DEFAULTS.cruise_speed * trend
        target += .25 * (np.mean(compatible, axis=0) - target) + spread
        target *= min(1., DEFAULTS.cruise_speed / max(.01, np.linalg.norm(target)))
        direction = math.atan2(target[1], target[0])
        ranges = self.motion._navigation_lidar(obs, self.lidar_rays_angles())
        clearance = self.motion.clearance(ranges, self.lidar_rays_angles(), wrap(direction - obs.heading))
        if clearance is None or clearance < DEFAULTS.obstacle_distance:
            return baseline
        self.coop_steps += 1
        return self._velocity_command(obs, target)

    def _urge(self, obs, states, now, baseline):
        if self.identifier != 0 or not isinstance(self.radio, EncounterRadio):
            return baseline
        if self.batch in self.radio.acked_at and self.delivered_at is None:
            self.delivered_at = self.radio.acked_at[self.batch]
            self.urge_active = False
            self.cooldown_until = now + 60
            self.motion.travel_angle = math.pi
        if self.last_mode in ('emergency', 'escape', 'missing', 'sensor_missing'):
            return baseline
        policy = self.settings['arm']
        pending = self.batch is not None and self.batch not in self.radio.acked_at
        trigger = (now - self.last_contact >= 100) if policy == 'timer' else (pending and self.radio.outstanding_age(now) >= 100)
        if policy == 'none':
            return baseline
        if trigger and now >= self.cooldown_until and self.last_contact_position is not None and not self.urge_active:
            self.urge_active = True
            self.urge_episodes += 1
        if not self.urge_active or self.last_contact_position is None:
            return baseline
        if policy == 'timer' and now - self.last_contact < 5:
            self.urge_active = False
            self.cooldown_until = now + 60
            self.motion.travel_angle = math.pi
            return baseline
        delta = self.last_contact_position - obs.position
        distance = float(np.linalg.norm(delta))
        if distance < 20:
            velocity = np.zeros(2)
        else:
            velocity = min(2., distance / 30.) * delta / distance
        if states and pending:
            velocity *= .25  # Stay in contact long enough to finish transfer.
        heading = math.atan2(velocity[1], velocity[0]) if np.linalg.norm(velocity) > .1 else obs.heading
        clear = self.motion.clearance(obs.lidar, self.lidar_rays_angles(), wrap(heading - obs.heading))
        if clear is None or clear < DEFAULTS.emergency_distance:
            return baseline
        return self._velocity_command(obs, velocity)

    def control(self):
        start = time.perf_counter()
        self.calls += 1
        now = int(self.elapsed_timestep)
        if self.removed:
            return safe_command(np.zeros(2), 0.)
        obs = read_measurements(self)
        states = self._receive(now)
        part, arm = self.settings['part'], self.settings['arm']
        map_allowed = part != 'communication' or now <= 60
        if now >= 20 and map_allowed:
            args = (obs.position, obs.heading, obs.lidar, self.lidar_rays_angles(), obs.semantic, now, int(self.identifier))
            if now % DEFAULTS.mapping_period == 0:
                self.grid.observe(*args)
                self.own_grid.observe(*args)
            if part == 'rotation':
                self.every_step_grid.observe(*args)
        if part in ('communication', 'urge') and now == 60 and self.identifier == 0 and isinstance(self.radio, EncounterRadio):
            self.batch = self.radio.originate(now)
        if obs.position is None or obs.heading is None or obs.velocity is None or obs.lidar is None:
            command = self._velocity_command(obs, np.zeros(2), 0.)
            self.last_mode = 'missing'
        elif part == 'rotation':
            if arm == 'translation':
                command = self._velocity_command(obs, (0., 1.2 if (now // 40) % 2 == 0 else -1.2), rotation=0.)
            else:
                rotation = 0. if arm == 'fixed' else .08 if arm == 'spin' else .08 * (1 if (now // 25) % 2 == 0 else -1)
                # Zero linear thrust isolates ray rotation from translation.
                command = safe_command(np.zeros(2), rotation)
            self.last_mode = arm
        elif part == 'communication':
            command = safe_command(np.zeros(2), 0.)
            if self.settings.get('scene') in ('contact', 'recontact') and self.identifier == 0:
                approaching = 60 <= now < 140 or (self.settings['scene'] == 'recontact' and 260 <= now < 390)
                target = np.array([-90., 0.]) if approaching else np.array([-400., 0.])
                delta = target - obs.position
                command = self._velocity_command(obs, delta / max(1., np.linalg.norm(delta)) * min(2.5, np.linalg.norm(delta) / 20.))
            self.last_mode = 'hold'
        elif part == 'memory':
            if self.route_origin is None:
                self.route_origin = obs.position.copy()
            if self.settings['scene'] == 'straight':
                velocity = np.array([2., 0.])
            else:
                offsets = ((220., 0.), (220., 160.), (0., 160.), (0., 0.))
                target = self.route_origin + np.asarray(offsets[self.route_index % 4])
                delta = target - obs.position
                if np.linalg.norm(delta) < 15:
                    self.route_index += 1
                    self.route_laps = self.route_index // 4
                    target = self.route_origin + np.asarray(offsets[self.route_index % 4])
                    delta = target - obs.position
                velocity = delta / max(1., np.linalg.norm(delta)) * min(2., np.linalg.norm(delta) / 10.)
            command = self._velocity_command(obs, velocity)
            self.last_mode = 'scripted-memory-probe'
            if now >= 20 and now % 6 == 0:
                revisit = self.visit_memory.update(now, obs.position)
                row, col, valid = self.grid.indices(obs.position[0], obs.position[1])
                known = bool(valid and self.grid.state[row, col] != 0)
                self.memory_samples.append(dict(step=now, revisit=revisit, naive_known=known, laps=self.route_laps))
        elif part == 'urge' and self.identifier == 1:
            command = safe_command(np.zeros(2), 0.)
            self.last_mode = 'hold'
        else:
            if self.motion.travel_angle is None and (arm in ('aligned', 'cooperative') or part == 'urge'):
                self.motion.travel_angle = 0. if part != 'urge' else math.pi
            previous = self.motion.modes.copy()
            command = self.motion.command(obs, self.grid, [s[2] for s in states if s[2] is not None], now, self.lidar_rays_angles())
            self.last_mode = next((key for key in self.motion.modes if self.motion.modes[key] > previous[key]), 'unknown')
            if part == 'cooperation' and arm == 'cooperative':
                command = self._cooperate(obs, states, command)
            if part == 'urge':
                command = self._urge(obs, states, now, command)
        if now >= 60 or part in ('cooperation', 'urge'):
            self._send(obs, now)
        if now % 10 == 0:
            self.history.append(dict(step=now, position=None if obs.position is None else obs.position.tolist(),
                                     heading=obs.heading, known=self.own_grid.known_count, mode=self.last_mode,
                                     urge=self.urge_active, age=self.radio.outstanding_age(now) if isinstance(self.radio, EncounterRadio) else None))
        if part == 'rotation' and now >= 20 and now % 3 == 0 and obs.position is not None:
            d = obs.lidar
            valid = np.isfinite(d) & (d > 0) & (d < 292.)
            self.raw_under_280_hits += int(np.count_nonzero(valid & (d < 280.)))
            angles = self.lidar_rays_angles()[valid] + obs.heading
            hits = obs.position + np.column_stack((np.cos(angles), np.sin(angles))) * d[valid, None]
            self.sensor_history.extend(hits.tolist())
        self.elapsed_control += time.perf_counter() - start
        return command


class FastNativeDrone(SliceDrone):
    """Same baseline map polling, with the burst protocol's 2-step interval."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.radio = Radio(int(self.identifier), self.grid,
                           replace(DEFAULTS, message_period=2, message_min_period=2))
