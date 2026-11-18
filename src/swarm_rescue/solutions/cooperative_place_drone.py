"""Production team exploration built on the preserved v1 placement controller."""
import time
import numpy as np
from swarm_rescue.solutions.my_place_drone import MyPlaceDrone
from swarm_rescue.solutions.experiment_motion import read_measurements, safe_command
from swarm_rescue.solutions.team_parameters import DEFAULTS
from swarm_rescue.solutions.team_evidence import WallEvidence
from swarm_rescue.solutions.team_radio import TeamRadio
from swarm_rescue.solutions.team_behavior import TeamBehavior
from swarm_rescue.solutions.components.mapping import RadarMapping
from swarm_rescue.solutions.components.scan_matching import ScanMatcher
from swarm_rescue.solutions.components.placement import AlongRoutePlacement, BombDeployment
from swarm_rescue.solutions.components.submission import SubmissionPolicy


class CooperativePlaceDrone(MyPlaceDrone):
    PARAMETERS = DEFAULTS
    MAP_CLASS = RadarMapping
    PLACEMENT_CLASS = AlongRoutePlacement

    def __init__(self, identifier=None, misc_data=None, display_lidar_graph=False, **kwargs):
        super().__init__(identifier=identifier, misc_data=misc_data, display_lidar_graph=display_lidar_graph, **kwargs)
        self.evidence = WallEvidence(int(self.identifier), self.grid, self.p, self._team_size) if self.grid else None
        self.radio = TeamRadio(int(self.identifier), self.grid, self.p, self.evidence, self._team_size) if self.grid else None
        self.team = TeamBehavior(int(self.identifier), self.p)
        self.placement = self.PLACEMENT_CLASS()
        self.deployment = BombDeployment(int(self.identifier), self.p)
        self.matcher = ScanMatcher(self.p)
        self.ordinary_mode = 'sensor_missing'

    def control(self):
        start = time.perf_counter()
        self._calls += 1
        now = int(self.elapsed_timestep)
        if self.removed or self.grid is None:
            if self.radio and not self._reported_removed:
                self.radio.prepare(now, None, self.carried_bombs_count(), active=False, force=True)
                self._reported_removed = True
            self._record_time('control', start)
            return safe_command(np.zeros(2), 0.)
        mark = time.perf_counter()
        obs = read_measurements(self, self.pose)
        self._localize(obs, now)
        self._confirm_placement(now)
        self._record_time('measure', mark)
        mark = time.perf_counter()
        self.radio.receive(self.communicator.received_messages, now)
        self._record_time('receive', mark)
        mark = time.perf_counter()
        if now % self.p.mapping_period == 0:
            self._update_mapping(obs, now)
            self.evidence.record(now)
        self._record_time('mapping', mark)
        mark = time.perf_counter()
        angles = self.lidar_rays_angles()
        sites = tuple(event[3] for event in self.radio.bombs.values())
        cmd = self._motion_command(obs, now, angles, sites)
        self._record_time('motion', mark)
        mark = time.perf_counter()
        self._try_place_bomb(cmd, obs, now)
        self._record_time('bomb', mark)
        mark = time.perf_counter()
        self.radio.prepare(now, obs.position, self.carried_bombs_count(), velocity=obs.velocity,
                           wall=self.team.wall, mode=self.team.mode, comm_ok=self._comm_ok())
        self._record_time('send', mark)
        mark = time.perf_counter()
        self._maybe_submit(now)
        self._record_time('submission', mark)
        if now % 50 == 0 or self.end_reason:
            self._history.append(dict(step=now, known=self.grid.known_count, local_new=self.grid.local_new,
                                      remote_new=self.grid.remote_new, recent_gain=self.grid.recent_gain(now),
                                      candidate=self._candidate, inventory=self.carried_bombs_count(),
                                      position=None if obs.position is None else obs.position.tolist(),
                                      mode=dict(self.motion.modes), team_mode=self.team.mode,
                                      information_age=self.radio.outstanding_age(now), acknowledgements=self.radio.acknowledgements,
                                      navigation=self.motion.last_navigation, command=cmd.copy()))
        self._record_time('control', start)
        return cmd

    def _motion_command(self, obs, now, angles, sites):
        """Protected navigation seam; default reactive behavior is unchanged."""
        self.team.observe(obs, self.grid, self.radio, now, angles)
        before = self.motion.modes.copy()
        ordinary = self.motion.command(obs, self.grid, self.radio.positions(now), now, angles, sites)
        self.ordinary_mode = next((mode for mode, count in self.motion.modes.items() if count > before[mode]), 'sensor_missing')
        return self.team.command(obs, self.grid, self.radio, self.motion, now, angles, sites, ordinary, self.ordinary_mode)

    def _localize(self, obs, now):
        """Refine a dead-reckoned pose against the map; no-op while a fix exists.

        The engine disables GPS *and* compass inside a NO_GPS_ZONE. The pose
        estimator integrates the odometer from the last fix; this matcher keeps
        the integration from compounding by aligning the current scan with the
        wall cells already mapped. Runs before mapping so the corrected pose is
        the one written into the grid.
        """
        if not self.pose.coasting or obs.position is None or obs.lidar is None:
            return
        period = max(1, int(self.p.match_period))
        if now % period:
            return
        refined = self.matcher.correct(self.grid, obs.position, obs.heading,
                                       obs.lidar, self.lidar_rays_angles())
        if refined is None:
            return
        obs.position = refined[0]
        obs.heading = refined[1]
        self.pose.position = refined[0].copy()
        self.pose.heading = refined[1]

    def _comm_ok(self):
        """False inside a no-communication zone (or while the link is down)."""
        probe = getattr(self, 'communicator_is_disabled', None)
        try:
            return not bool(probe()) if callable(probe) else True
        except Exception:
            return True

    def _update_mapping(self, obs, now):
        # The engine owns the sensor span; the map must measure against the
        # same number or no-hit rays are promoted to walls.
        sensor = self.lidar() if hasattr(self, 'lidar') else None
        if sensor is not None:
            self.grid.sync_sensor_range(getattr(sensor, 'max_range', None))
        self.grid.update(obs, self.lidar_rays_angles(), now, int(self.identifier),
                         tuple(event[3] for event in self.radio.bombs.values()))

    def _choose_bomb_site(self, obs, now):
        return self.placement.choose_site(obs, now, self.p,
                                          tuple(event[3] for event in self.radio.bombs.values()))

    def _confirm_placement(self, now):
        inventory = self.carried_bombs_count()
        event = self.deployment.confirm(inventory)
        if event is not None:
            self.radio.bombs[event[0], event[1]] = event
        if inventory == 0:
            self.radio.zero_inventory.add(int(self.identifier))
        self.bomb_successes = self.deployment.successes

    def _try_place_bomb(self, cmd, obs, now):
        self.deployment.apply(cmd, obs, now, self.carried_bombs_count(),
                              self.grasped_bombs(), self._choose_bomb_site)
        self.bomb_attempts = self.deployment.attempts

    def _maybe_submit(self, now):
        if self.removed:
            return
        self._update_candidate(now)
        misc = self._misc_data
        step_limit = misc.max_timestep_limit if misc else None
        wall_limit = misc.max_walltime_limit if misc else None
        all_bombs = all(sid in self.radio.zero_inventory for sid in range(self._team_size))
        elected = self._candidate == int(self.identifier) and now - self._candidate_since >= 2 * self.p.candidate_period
        reason = SubmissionPolicy.reason(
            self.p, now, step_limit, wall_limit, self.elapsed_walltime,
            all_bombs, self.grid.known_count, self.grid.cell_count,
            self.grid.recent_gain(now), elected, self.team.rendezvous_until)
        if reason:
            self.end_reason = reason
            self.submit_exploration_map(self._build_submission_grid())

    def _build_submission_grid(self):
        return self.grid.build_submission(int(self.elapsed_timestep), self.evidence)

    def diagnostics(self):
        data = super().diagnostics()
        if self.evidence is None:
            return data
        self.evidence.confirmed_mask(int(self.elapsed_timestep))
        data.update(team_modes=dict(self.team.counts), revisit_turns=self.team.revisit_turns,
                    rendezvous_started=self.team.rendezvous_started,
                    rendezvous_completed=self.team.rendezvous_completed,
                    rendezvous_timed_out=self.team.rendezvous_timed_out,
                    acknowledgements=self.radio.acknowledgements,
                    information_age=self.radio.outstanding_age(int(self.elapsed_timestep)),
                    event_cache_sources=len(self.radio.events), pending_tiles=len(self.radio.pending),
                    witness_blocks=len(self.evidence.blocks), confirmed_wall_cells=self.evidence.confirmed,
                    filtered_wall_cells=self.evidence.filtered_cells)
        return data
