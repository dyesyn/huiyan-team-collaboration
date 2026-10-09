"""Noisy physics probes for same-side review and opposite-side wall advance."""
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import random
import time


def run(output, trials, matched_speed=False):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/swarm_team_matplotlib')
    import numpy as np
    from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground
    from swarm_rescue.simulation.elements.normal_wall import NormalWall
    from swarm_rescue.simulation.utils.misc_data import MiscData
    from swarm_rescue.simulation.reporting.team_mode import TeamMode
    from swarm_rescue.simulation.reporting.place_score_manager import walls_and_boundary_grid
    from swarm_rescue.tools.map_exploration_scoring import MapExplorationScorer
    from swarm_rescue.solutions.cooperative_place_drone import CooperativePlaceDrone
    from swarm_rescue.solutions.team_parameters import DEFAULTS
    output = Path(output) / ('wall_slices_matched' if matched_speed else 'wall_slices')
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for trial in range(trials):
        for scene in ('same_side', 'two_sides'):
            for enabled in (False, True):
                gc.collect()
                random.seed(2026100800 + trial)
                np.random.seed(2026100800 + trial)

                class Probe(CooperativePlaceDrone):
                    PARAMETERS = dataclasses.replace(DEFAULTS, cooperation_enabled=enabled,
                                                     wall_cooperation_enabled=True,
                                                     cruise_speed=2. if matched_speed else DEFAULTS.cruise_speed,
                                                     rendezvous_enabled=False, memory_enabled=False)

                    def __init__(self, **kwargs):
                        super().__init__(**kwargs)
                        # Scripted initial intent is a test stimulus, not truth.
                        self.motion.travel_angle = 0.
                        self.probe_hits = []

                    def _update_mapping(self, obs, now):
                        super()._update_mapping(obs, now)
                        if obs.position is None or obs.heading is None or obs.lidar is None:
                            return
                        angles = self.lidar_rays_angles()
                        valid = np.isfinite(obs.lidar) & (obs.lidar > 0) & (obs.lidar < 280.)
                        for obj in obs.semantic or ():
                            if obj.entity_type.name in ('DRONE', 'BOMB', 'DISPOSAL_CENTER', 'OTHER') and math.isfinite(obj.angle) and math.isfinite(obj.distance):
                                gap = np.abs((angles - obj.angle + math.pi) % (2 * math.pi) - math.pi)
                                valid &= ~((gap <= self.p.semantic_angle_margin) & (np.abs(obs.lidar - obj.distance) <= self.p.semantic_distance_margin + .15 * obj.distance))
                        a = angles[valid] + obs.heading
                        self.probe_hits.extend((obs.position + np.column_stack((np.cos(a), np.sin(a))) * obs.lidar[valid, None]).tolist())

                world = ClosedPlayground(size=(1800, 1000))
                wall = NormalWall(pos_start=(-820., 0.), pos_end=(820., 0.))
                world.add(wall, wall.wall_coordinates)
                misc = MiscData(size_area=(1800, 1000), number_drones=2,
                                max_timestep_limit=2000, max_walltime_limit=10000, team_mode=TeamMode.PLACE)
                positions = [(-620., 105.), (-750., 105.)] if scene == 'same_side' else [(-620., 105.), (-620., -105.)]
                drones = []
                for sid, position in enumerate(positions):
                    drone = Probe(identifier=sid, misc_data=misc)
                    drone.set_competition_mode(True)
                    world.add(drone, (position, 0.))
                    drones.append(drone)
                start = time.perf_counter()
                illegal = 0
                for step in range(500):
                    for drone in drones:
                        drone.elapsed_timestep = step
                        drone.elapsed_walltime = time.perf_counter() - start
                    messages = {d: {d.communicator: (None, d.define_message_for_all())} for d in drones}
                    commands = {d: d.control() for d in drones}
                    for cmd in commands.values():
                        illegal += int(any(not math.isfinite(float(v)) or abs(v) > 1 for v in cmd.values()) or cmd['grasper'] != 0)
                        if cmd.pop('place_bomb') != 0:
                            raise AssertionError('Wall probes have no placement inventory')
                    if any(d.end_reason for d in drones):
                        raise AssertionError('Wall probe must finish its scripted horizon')
                    world.step(commands, messages)
                walls, boundary = walls_and_boundary_grid(world)
                truth = walls & (1 - boundary)
                candidate = max(drones, key=lambda d: (d.grid.known_count, -d.identifier))
                submitted = candidate._build_submission_grid()
                scorer = MapExplorationScorer()
                score = scorer.score(truth, submitted, 0.)
                # Independent witnesses are diagnostics, not truth in control.
                diagnostics = [d.diagnostics() for d in drones]
                record = dict(scene=scene, cooperation=enabled, trial=trial, steps=500,
                              score=float(score.score), wall_hit_rate=float(score.wall.rate), penalty=float(score.penalty),
                              health=[int(d.drone_health) for d in drones], illegal_commands=illegal,
                              diagnostics=diagnostics)
                hits = np.asarray([point for d in drones for point in d.probe_hits])
                if len(hits):
                    # Offline selection of the long horizontal test wall,
                    # excluding its ends and the distant boundary frame.
                    hits = hits[(np.abs(hits[:, 0]) < 780) & (np.abs(hits[:, 1]) < 150)]
                    record['raw_error_median'] = float(np.median(np.abs(hits[:, 1])))
                    record['raw_error_p95'] = float(np.percentile(np.abs(hits[:, 1]), 95))
                record['matched_speed'] = matched_speed
                stem = f'{scene}_{"team" if enabled else "core"}_r{trial}'
                (output / f'{stem}.json').write_text(json.dumps(record, indent=2))
                np.savez_compressed(output / f'{stem}_maps.npz', truth=truth, predicted=submitted)
                records.append(record)
                (output / 'summary.json').write_text(json.dumps(records, indent=2))
                world.cleanup()
                world.close_window()
                print(json.dumps(dict(scene=scene, cooperation=enabled, trial=trial, score=score.score,
                                      modes=[d['team_modes'] for d in diagnostics]), ensure_ascii=False), flush=True)
