"""Experiment v1: measured cruise, reactive exploration, encounter map sharing.

Research hooks: _update_mapping / _build_submission_grid (mapping),
Motion.choose_direction (direction evaluation), _choose_bomb_site (placement).
Original controller is preserved in results_swarm_rescue/experiment_v1/.
"""
from collections import defaultdict
import math
import time
import numpy as np
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.solutions.experiment_parameters import DEFAULTS
from swarm_rescue.solutions.experiment_mapping import ExplorationMap
from swarm_rescue.solutions.experiment_motion import Motion, read_measurements, safe_command
from swarm_rescue.solutions.components.localization import PoseEstimator
from swarm_rescue.solutions.experiment_radio import Radio
from swarm_rescue.solutions.scale import scaled, sensor_reach
from swarm_rescue.simulation.utils import constants

class MyPlaceDrone(DroneAbstract):
    PARAMETERS = DEFAULTS
    MAP_CLASS = ExplorationMap

    def __init__(self, identifier=None, misc_data=None, display_lidar_graph=False, **kwargs):
        super().__init__(identifier=identifier, misc_data=misc_data, display_lidar_graph=display_lidar_graph, **kwargs)
        self.p = self._scaled_parameters()
        self.grid = self.MAP_CLASS(self.size_area, self.p) if self.size_area else None
        self.radio = Radio(int(self.identifier), self.grid, self.p) if self.grid else None
        team_size = misc_data.number_drones if misc_data and misc_data.number_drones else 1
        self.motion = Motion(int(self.identifier), team_size, self.p)
        self.pose = PoseEstimator(self.p)
        self._team_size = team_size
        self._initial_inventory = None
        self._inventory = None
        self._attempt = None
        self._last_attempt = -10000
        self._prev_place_cmd = 0
        self._candidate = int(self.identifier)
        self._candidate_since = 0
        self._last_candidate_check = -10000
        self.end_reason = None
        self.bomb_attempts = 0
        self.bomb_successes = 0
        self._timing = defaultdict(float)
        self._timing_max = defaultdict(float)
        self._calls = 0
        self._history = []
        self._reported_removed = False

    def _scaled_parameters(self):
        """Distance constants optionally expressed as a fraction of sensor reach.

        Off by default: turning it on changes every clearance at once, so it is
        a hypothesis for a paired run rather than a silent improvement. See
        ``solutions/scale.py``.
        """
        if not getattr(self.PARAMETERS, 'scale_to_sensor', False):
            return self.PARAMETERS
        fallback = constants.MAX_RANGE_LIDAR_SENSOR if constants else 230.0
        return scaled(self.PARAMETERS, sensor_reach(self.lidar(), fallback),
                      getattr(self.PARAMETERS, 'scale_exponent', 1.0))

    def define_message_for_all(self):
        return self.radio.message() if self.radio else ('experiment-idle', int(self.identifier))

    def _record_time(self, name, start):
        elapsed = time.perf_counter() - start
        self._timing[name] += elapsed
        self._timing_max[name] = max(self._timing_max[name], elapsed)

    def control(self):
        start = time.perf_counter()
        self._calls += 1
        now = int(self.elapsed_timestep)
        if self.removed or self.grid is None:
            if self.radio and (not self._reported_removed):
                self.radio.prepare(now, None, self.carried_bombs_count(), active=False, force=True)
                self._reported_removed = True
            self._record_time('control', start)
            return safe_command(np.zeros(2), 0.0)
        mark = time.perf_counter()
        obs = read_measurements(self, self.pose)
        self._confirm_placement(now)
        self._record_time('measure', mark)
        mark = time.perf_counter()
        self.radio.receive(self.communicator.received_messages, now)
        self._record_time('receive', mark)
        mark = time.perf_counter()
        if now % self.p.mapping_period == 0:
            self._update_mapping(obs, now)
        self._record_time('mapping', mark)
        mark = time.perf_counter()
        cmd = self.motion.command(
            obs, self.grid, self.radio.positions(now), now,
            self.lidar_rays_angles(),
            tuple(event[3] for event in self.radio.bombs.values()),
        )
        self._record_time('motion', mark)
        mark = time.perf_counter()
        self._try_place_bomb(cmd, obs, now)
        self._record_time('bomb', mark)
        mark = time.perf_counter()
        self.radio.prepare(now, obs.position, self.carried_bombs_count())
        self._record_time('send', mark)
        mark = time.perf_counter()
        self._maybe_submit(now)
        self._record_time('submission', mark)
        if now % 100 == 0 or self.end_reason:
            self._history.append(dict(
                step=now, known=self.grid.known_count,
                local_new=self.grid.local_new, remote_new=self.grid.remote_new,
                recent_gain=self.grid.recent_gain(now), candidate=self._candidate,
                inventory=self.carried_bombs_count(),
                position=None if obs.position is None else obs.position.tolist(),
                mode=dict(self.motion.modes), navigation=self.motion.last_navigation,
                command=cmd.copy(),
            ))
        self._record_time('control', start)
        return cmd

    def _update_mapping(self, obs, now):
        self.grid.observe(
            obs.position, obs.heading, obs.lidar, self.lidar_rays_angles(),
            obs.semantic, now, int(self.identifier),
            tuple(event[3] for event in self.radio.bombs.values()),
        )

    def _confirm_placement(self, now):
        inventory = self.carried_bombs_count()
        if self._initial_inventory is None:
            self._initial_inventory = inventory
        if self._inventory is not None and inventory < self._inventory:
            self.bomb_successes += self._inventory - inventory
            if self._attempt is not None:
                stamp, position = self._attempt
                number = self._initial_inventory - inventory
                event = (int(self.identifier), number, stamp, position)
                self.radio.bombs[int(self.identifier), number] = event
            self._attempt = None
        self._inventory = inventory
        if inventory == 0:
            self.radio.zero_inventory.add(int(self.identifier))

    def _choose_bomb_site(self, obs, now):
        """Replace this along-route acceptance hook for placement research."""
        if now < self.p.bomb_start_step or obs.position is None or obs.heading is None or (obs.velocity is None) or (obs.lidar is None):
            return False
        valid = np.isfinite(obs.lidar) & (obs.lidar > 0)
        if np.count_nonzero(valid) < 0.8 * len(obs.lidar):
            return False
        if np.min(obs.lidar[valid]) < self.p.bomb_wall_clearance:
            return False
        if np.linalg.norm(obs.velocity) > self.p.cruise_speed + 1.0:
            return False
        known = [event[3] for event in self.radio.bombs.values()]
        for obj in obs.semantic or ():
            if obj.entity_type.name == 'BOMB' and math.isfinite(obj.distance) and math.isfinite(obj.angle):
                a = obs.heading + obj.angle
                known.append((obs.position[0] + obj.distance * math.cos(a), obs.position[1] + obj.distance * math.sin(a)))
        return all((math.hypot(obs.position[0] - x, obs.position[1] - y) >= self.p.bomb_separation for x, y in known))

    def _try_place_bomb(self, cmd, obs, now):
        # Always lower the edge after an attempt, successful or otherwise.
        if self._prev_place_cmd:
            self._prev_place_cmd = 0
            return
        if self.carried_bombs_count() <= 0 or self.grasped_bombs() or now - self._last_attempt < self.p.bomb_retry_steps:
            return
        if not self._choose_bomb_site(obs, now):
            return
        cmd['place_bomb'] = 1
        self._prev_place_cmd = 1
        self._last_attempt = now
        self._attempt = (now, tuple(map(float, obs.position)))
        self.bomb_attempts += 1

    def _update_candidate(self, now):
        if now - self._last_candidate_check < self.p.candidate_period:
            return
        self._last_candidate_check = now
        candidates = {int(self.identifier): self.grid.known_count}
        candidates.update({r[0]: r[4] for r in self.radio.fresh_candidates(now)})
        best = min(candidates, key=lambda sid: (-candidates[sid], sid))
        margin = self.p.candidate_advantage_fraction * self.grid.cell_count
        if self._candidate not in candidates or best == self._candidate:
            selected = best
        elif candidates[best] > candidates[self._candidate] + margin or (candidates[best] == candidates[self._candidate] and best < self._candidate):
            selected = best
        else:
            selected = self._candidate
        if selected != self._candidate:
            self._candidate = selected
            self._candidate_since = now

    def _maybe_submit(self, now):
        if self.removed:
            return
        self._update_candidate(now)
        misc = self._misc_data
        step_limit = misc.max_timestep_limit if misc else None
        wall_limit = misc.max_walltime_limit if misc else None
        reserve = max(self.p.walltime_reserve, self.p.walltime_reserve_fraction * (wall_limit or 0))
        wall_hard = wall_limit is not None and self.elapsed_walltime >= wall_limit - reserve
        step_hard = step_limit is not None and now >= self.p.emergency_step_fraction * step_limit
        coordinated = step_limit is not None and now >= self.p.coordinated_step_fraction * step_limit
        all_bombs = all((sid in self.radio.zero_inventory for sid in range(self._team_size)))
        minimum = max(self.p.min_exploration_steps, self.p.min_exploration_fraction * (step_limit or 0))
        enough = self.grid.known_count >= self.p.known_finish_fraction * self.grid.cell_count
        stagnant = self.grid.recent_gain(now) < self.p.low_gain_fraction * self.grid.cell_count
        normal = now >= minimum and all_bombs and (enough or stagnant)
        elected = self._candidate == int(self.identifier) and now - self._candidate_since >= 2 * self.p.candidate_period
        reason = None
        if wall_hard:
            reason = 'walltime emergency reserve'
        elif step_hard:
            reason = 'timestep emergency fallback'
        elif elected and coordinated:
            reason = 'coordinated timestep fallback'
        elif elected and normal:
            reason = 'coverage threshold' if enough else 'low recent exploration gain'
        if reason:
            self.end_reason = reason
            self.submit_exploration_map(self._build_submission_grid())

    def _build_submission_grid(self):
        return self.grid.submission()

    def diagnostics(self):
        """Read by the separate test harness; never reads simulation truth."""
        n = max(1, self._calls)
        return dict(
            identifier=int(self.identifier), removed_during_run=self._reported_removed,
            control_calls=self._calls,
            known=self.grid.known_count if self.grid else 0,
            known_fraction=self.grid.known_count / self.grid.cell_count if self.grid else 0,
            local_new=self.grid.local_new if self.grid else 0,
            remote_new=self.grid.remote_new if self.grid else 0,
            inventory=self.carried_bombs_count(), bomb_attempts=self.bomb_attempts,
            bomb_successes=self.bomb_successes, end_reason=self.end_reason,
            candidate=self._candidate,
            timing_mean_ms={k: v / n * 1000 for k, v in self._timing.items()},
            timing_max_ms={k: v * 1000 for k, v in self._timing_max.items()},
            messages_sent=self.radio.sent_packets if self.radio else 0,
            messages_received=self.radio.received_packets if self.radio else 0,
            tiles_received=self.radio.received_tiles if self.radio else 0,
            turn_choices=self.motion.turn_choices, escapes=self.motion.escapes,
            motion_modes=dict(self.motion.modes), localization=self.pose.summary(),
            history=self._history,
        )
