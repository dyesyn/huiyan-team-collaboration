"""Sandbox boundary-reactive migration; independent opt-in evaluation entry.

Host F1/four-state mapping, source-preserving bounded native gossip, wall-value
producer, intent ledger, physical pulse confirmation and A output are reused.
Central/all-member motion planning and trajectory-hole stopping do not run.
"""
from collections import Counter
from dataclasses import replace
import math
import time

import numpy as np

from swarm_rescue.solutions.swarm_trajectory_drone import SwarmTrajectoryDrone
from swarm_rescue.solutions.components.boundary_reactive import (
    BoundaryPlanner, BoundaryProtocol, BoundaryWire, observed_boundary,
)
from swarm_rescue.solutions.components.continuous_tracking import ContinuousExecutor
from swarm_rescue.solutions.components.mission_manager import TERMINAL
from swarm_rescue.solutions.experiment_motion import read_measurements, safe_command


class BoundaryReactiveDrone(SwarmTrajectoryDrone):
    # Current public sensor specification, local to this strategy. Shared
    # defaults/legacy baseline and the four-state resolution remain untouched.
    PARAMETERS = replace(SwarmTrajectoryDrone.PARAMETERS, lidar_range=230.)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.boundary = BoundaryPlanner(int(self.identifier))
        self.swarm = BoundaryProtocol(self)
        self.radio = BoundaryWire(self.radio.base, self.swarm)
        self.swarm_planner = self.boundary
        self.motion = ContinuousExecutor(int(self.identifier), self._team_size, self.p)
        self.boundary_counts = Counter()

    def _boundary_inputs(self, obs, now, angles):
        """Advance F1 once; navigation/placement use the same causal estimate."""
        self.grid.pose_filter.velocity_measurement = obs.velocity
        self.grid.advance_command_pose(now, obs.position, obs.heading,
                                       self._pose_previous_command, obs.lidar)
        f = self.grid.pose_filter
        valid = (f.x is not None and np.isfinite(f.x[:5]).all() and obs.lidar is not None
                 and np.isfinite(obs.lidar).any())
        state = f.x[:5].copy() if valid else np.zeros(5)
        if not valid: return state, obs, False
        movement = replace(obs, position=state[:2].copy(), velocity=state[2:4].copy(),
                           heading=float(state[4]))
        if now % self.p.mapping_period == 0:
            # CommandObservationInput stores the raw scan and later projects
            # it with the smoothed pose. A lawful filter estimate also keeps
            # that buffer alive inside GPS/compass denial zones.
            self._update_mapping(movement, now)
            self.evidence.record(now)
        self.grid.nonwall.update(movement.position, movement.heading, movement.semantic, now)
        self.wall_review.observe(movement, angles, now)
        self.portfolio_angles = angles
        self.intents.advance(now)
        self.remaining_budget = self._budget(now)
        self.resource_critical = self.drone_health <= self.CRITICAL_HEALTH
        record = self.missions.records.get(self.local_key)
        targets = [movement.position]
        if record is not None and record.status not in TERMINAL: targets.append(record.task.target)
        self.verification.observe(movement, angles, targets, now, self.wall_value.covered)
        self.wall_value.refresh(self.grid, movement, tuple(self.radio.bombs.values()), now)
        for task in self._placement_task(self, movement, now): self.missions.offer(task, now)
        self.missions.tick(now)
        self._contact_observe(movement, now)
        return state, movement, True

    def _live_hits(self, obs, angles):
        # The legacy executor assumes 300px. Exclude current no-hit returns
        # before calling its semantic/bomb masking logic on a scan copy.
        values = np.asarray(obs.lidar, float).copy()
        values[values >= self.p.lidar_range - self.p.no_hit_margin] = np.nan
        scan = replace(obs, lidar=values)
        return self.motion.live_hits(scan, angles, tuple(e[3] for e in self.radio.bombs.values()))

    def _delivery_destination(self, state, now):
        # Preserve the host's dynamic local candidate rule. 0 is the tie-break
        # when equal maps meet, rather than a required live global position.
        candidate = self.swarm.submitter(now)
        row = self.swarm.nodes.get(candidate)
        if candidate != int(self.identifier) and row is not None:
            self.boundary.delivery_pose_stamp = row['stamp']
            # A historical pose has a bounded chase interval, then home.
            if now - row['stamp'] <= 300 and math.dist(state[:2], row['position']) > 48:
                return row['position']
        return self.boundary.home

    def _submit_boundary(self, now, reason):
        if self._exploration_map_submission is not None: return
        self.grid.flush_command_pose(now)
        self.map_snapshot = self._build_submission_grid().copy()
        self.end_reason = reason
        self.cutoff_events.append(dict(step=now, event='submit', reason=reason,
            certificate=self._completion_certificate(), all_sources_acknowledged=False))
        self.submit_exploration_map(self.map_snapshot)

    def _completion_certificate(self):
        """Override only completion representation; fact mapping stays shared."""
        return observed_boundary(self.grid.state)

    def control(self):
        started = time.perf_counter()
        now = int(self.elapsed_timestep)
        self._calls += 1
        if self.removed or self.grid is None:
            return safe_command(np.zeros(2), 0.)
        self._confirm_placement(now)
        self.radio.receive(self.communicator.received_messages, now)
        obs = read_measurements(self)
        self.last_measurements = obs
        angles = self.lidar_rays_angles()
        state, movement, valid = self._boundary_inputs(obs, now, angles)
        self.last_state = state.copy()
        expansion_stop, hard = self._deadline(now)
        contact = False
        hold = not valid
        path = []
        key = 'boundary-sensor-wait'
        selected_kind = 'hold'
        if valid:
            if self.boundary.home is None: self.boundary.home = state[:2].tolist()
            # Keep the placement owner active across exploration refreshes.
            record = self.direct_record()
            self.swarm.own(state, now)
            delivery = expansion_stop or self.boundary.certificate.get('complete', False)
            destination = self._delivery_destination(state, now) if delivery else None
            if record is not None:
                path = [state[:2].tolist(), list(record.task.target)]
                key = record.task.key
                selected_kind = 'placement'
                contact = True
                hold = self.direct_targets[record.task.key].get('contact_step') is not None
                self.boundary_counts['placement_steps'] += 1
                self.boundary.path = []
            else:
                if self.boundary.needs_plan(self.grid, state, now):
                    self.boundary.plan(self.grid, state, movement, angles, now, self.wall_review,
                        claims=self.swarm.claims(now), delivery=delivery, destination=destination)
                path = self.boundary.path
                key = self.boundary.key
                selected_kind = self.boundary.kind
                hold = not path or math.dist(state[:2], path[-1]) < 18.
            hits = self._live_hits(movement, angles)
            # Only very recent received positions can constrain collision risk.
            peers = [r['position'] for i,r in self.swarm.fresh(now, ttl=8).items()
                     if i != int(self.identifier)]
            cmd = self.motion.command(state, path, now, key, speed=1.8 if contact else 2.5,
                hold=hold, contact=contact, hits=hits, peers=peers)
            if self.motion.failure and not hold and not contact:
                self.boundary.invalidate(now, self.motion.failure_reason)
            before = [cmd[k] for k in ('forward', 'lateral', 'rotation')]
            self._try_place_bomb(cmd, movement, now)
            assert before == [cmd[k] for k in ('forward', 'lateral', 'rotation')]
            self.swarm.own(state, now)
        else:
            cmd = safe_command(np.zeros(2), 0.)
        self._pose_previous_command = cmd.copy()
        self.ordinary_mode = self.motion.last.get('mode', 'sensor_wait')
        if valid and (now % 4 == 0 or now < 4):
            self.radio.prepare(now, movement.position, self.carried_bombs_count(),
                               velocity=movement.velocity, wall=None, mode='boundary-reactive', force=True)
        # Check every fact boundary, even when no route can reach it. Flush
        # pending local scans and recheck before any normal early submission.
        candidate = self.swarm.submitter(now)
        if (valid and int(self.identifier) == candidate and now > 120
                and self.boundary.closed_since is not None
                and now - self.boundary.closed_since >= 30 and self.direct_record() is None
                and now - self.deployment.last_attempt >= self.p.bomb_retry_steps):
            self.grid.flush_command_pose(now)
            cert = self._completion_certificate()
            self.boundary.certificate = cert
            if cert['complete']:
                self._submit_boundary(now, 'observed boundary closure (noise-conditional, not global ACK)')
            else:
                self.boundary.closed_since = None
                self.boundary.invalidate(now, 'closure_revoked_after_flush')
        if hard:
            if self.hard_since is None: self.hard_since = now
            if (int(self.identifier) == candidate or (now - self.hard_since >= 2*self._team_size
                    and (now // 2) % self._team_size == int(self.identifier))):
                self._submit_boundary(now, 'boundary hard deadline fallback')
        self.control_trace.append(dict(step=now, position=state[:2].tolist(), velocity=state[2:4].tolist(),
            heading=float(state[4]), mode=self.ordinary_mode, target=self.boundary.target, key=key,
            command=cmd.copy(), health=float(self.drone_health), reference_kind=selected_kind,
            open_edges=self.boundary.certificate.get('open_edges'),
            known=int(self.grid.known_count), inventory=int(self.carried_bombs_count()),
            contact=contact, candidate=candidate))
        self.illegal += int(any(not math.isfinite(float(v)) or abs(float(v)) > 1.000001 for v in cmd.values())
                            or cmd['grasper'] != 0)
        self.control_times.append(time.perf_counter() - started)
        self._record_time('control', started)
        return cmd

    def diagnostics(self):
        times = np.asarray(self.boundary.times)
        return dict(version='boundary-reactive-v1', planner=dict(self.boundary.counts),
            planning_ms=dict(samples=len(times), mean=float(times.mean()*1000) if len(times) else None,
                             p95=float(np.percentile(times,95)*1000) if len(times) else None,
                             max=float(times.max()*1000) if len(times) else None),
            certificate=observed_boundary(self.grid.state), protocol=dict(self.swarm.counts),
            radio=dict(self.radio.counts), pending_tiles=len(self.radio.pending),
            executor=dict(self.motion.counts), placement=dict(self.boundary_counts),
            bombs_confirmed=self.bomb_successes, cutoff=self.cutoff_events,
            boundary_events=list(self.boundary.events),
            placement_events=list(self.direct_events),
            budget_adaptation=dict(self.budget_adaptation_counts),
            known=self.grid.known_count, control_samples=len(self.control_trace))
