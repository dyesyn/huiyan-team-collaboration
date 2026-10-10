import math
import time
import numpy as np
from swarm_rescue.solutions.my_place_drone import MyPlaceDrone
from swarm_rescue.solutions.experiment_motion import read_measurements, safe_command
from swarm_rescue.solutions.team_parameters import DEFAULTS
from swarm_rescue.solutions.team_evidence import WallEvidence
from swarm_rescue.solutions.team_radio import TeamRadio
from swarm_rescue.solutions.team_behavior import TeamBehavior
from swarm_rescue.solutions.components.mapping import RadarMapping
from swarm_rescue.solutions.components.placement import (
    PlacementStrategy,
    AlongRoutePlacement,
    DensityValuePlacement,
    HeterogeneousRolePlacement,
    ClusterAssignmentPlacement,
    BombDeployment,
)
from swarm_rescue.solutions.components.exploration import (
    ExplorationStrategy,
    ReactiveExploration,
    FrontierExploration,
    NextBestViewExploration,
    HierarchicalExploration,
)
from swarm_rescue.solutions.components.submission import SubmissionPolicy


class CooperativePlaceDrone(MyPlaceDrone):
    PARAMETERS = DEFAULTS
    MAP_CLASS = RadarMapping
    PLACEMENT_CLASS = AlongRoutePlacement
    EXPLORATION_CLASS = None

    def __init__(self, identifier=None, misc_data=None, display_lidar_graph=False, **kwargs):
        super().__init__(identifier=identifier, misc_data=misc_data, display_lidar_graph=display_lidar_graph, **kwargs)
        self.evidence = WallEvidence(int(self.identifier), self.grid, self.p, self._team_size) if self.grid else None
        self.radio = TeamRadio(int(self.identifier), self.grid, self.p, self.evidence, self._team_size) if self.grid else None
        self.team = TeamBehavior(int(self.identifier), self.p)
        self.placement = self.PLACEMENT_CLASS()
        self.deployment = BombDeployment(int(self.identifier), self.p)
        self.exploration = self.EXPLORATION_CLASS() if self.EXPLORATION_CLASS else None
        self.exploration_target = None
        self.last_target_plan = -1000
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
        obs = read_measurements(self)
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
        if self.exploration and obs.position is not None:
            reached = (self.exploration_target is not None and
                       np.linalg.norm(np.asarray(self.exploration_target) - obs.position) < 24.0)
            if now - self.last_target_plan >= 32 or (reached and now - self.last_target_plan >= 8):
                peers = self.radio.positions(now) if self.radio else {}
                self.exploration_target = self.exploration.select_target(
                    int(self.identifier), obs, self.grid, peers, now
                )
                self.last_target_plan = now
            if self.exploration_target is not None and now >= self.motion.escape_until and now >= self.motion.turn_until:
                vector = np.asarray(self.exploration_target) - obs.position
                self.motion.travel_angle = math.atan2(vector[1], vector[0])
        self.team.observe(obs, self.grid, self.radio, now, angles)
        before = self.motion.modes.copy()
        ordinary = self.motion.command(obs, self.grid, self.radio.positions(now), now, angles, sites)
        self.ordinary_mode = next((mode for mode, count in self.motion.modes.items() if count > before[mode]), 'sensor_missing')
        cmd = self.team.command(obs, self.grid, self.radio, self.motion, now, angles, sites, ordinary, self.ordinary_mode)
        self._record_time('motion', mark)
        mark = time.perf_counter()
        self._try_place_bomb(cmd, obs, now)
        self._record_time('bomb', mark)
        mark = time.perf_counter()
        self.radio.prepare(now, obs.position, self.carried_bombs_count(), velocity=obs.velocity,
                           wall=self.team.wall, mode=self.team.mode)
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

    def _update_mapping(self, obs, now):
        self.grid.update(obs, self.lidar_rays_angles(), now, int(self.identifier),
                         tuple(event[3] for event in self.radio.bombs.values()))

    def _choose_bomb_site(self, obs, now):
        peers = self.radio.positions(now) if self.radio else {}
        return self.placement.choose_site(
            obs, now, self.p,
            tuple(event[3] for event in self.radio.bombs.values()),
            grid=self.grid,
            identifier=int(self.identifier),
            peers=peers,
        )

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
