"""Run noisy physics/communication slices without touching the official entry.

Example: .venv/bin/python -B -m swarm_rescue.solutions.slice_validation.run
    --part rotation --trials 8 --output results_swarm_rescue/slice_validation_20261008

Geometry truth is read only by this offline evaluator, never by controllers.
"""
import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault('MPLCONFIGDIR', '/tmp/swarm_slice_matplotlib')
import numpy as np
import cv2
from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground
from swarm_rescue.simulation.elements.normal_wall import NormalWall
from swarm_rescue.simulation.utils.misc_data import MiscData
from swarm_rescue.simulation.reporting.team_mode import TeamMode
from swarm_rescue.simulation.reporting.place_score_manager import walls_and_boundary_grid
from swarm_rescue.tools.map_exploration_scoring import MapExplorationScorer
from swarm_rescue.solutions.slice_validation.controller import SliceDrone, FastNativeDrone
from swarm_rescue.solutions.slice_validation.protocol import EncounterRadio


def definition(part, scene, count):
    if part == 'rotation':
        if scene == 'tiny':
            return (1200, 900), [(0., 0.)], [((260., 2.), (260., 8.)), ((-260., 2.), (-260., 8.))], 270
        walls = ([((110., -140.), (110., 140.)), ((-200., 100.), (20., 240.)), ((-190., -50.), (-190., -30.))]
                 if scene == 'near' else
                 [((270., -90.), (270., 90.)), ((-250., -140.), (-60., -240.)), ((-270., 40.), (-270., 56.))])
        return (1200, 900), [(0., 0.)], walls, 270
    if part == 'communication':
        if scene == 'line':
            positions = [(-360., 0.), (-120., 0.), (120., 0.), (360., 0.)]
        elif scene == 'cycle':
            positions = [(-95., -95.), (95., -95.), (95., 95.), (-95., 95.)]
        else:
            positions = [(-400., 0.), (0., 0.)]
        return (1800, 1000), positions, [], 500 if scene == 'recontact' else 260
    if part == 'urge':
        return (1800, 1000), [(-120., 0.), (0., 0.)], [], 720
    if part == 'memory':
        return (1900, 1400), [(-750., -100.)], [], 720
    size = (1800, 1000)
    positions = [(-650., (i - (count - 1) / 2) * 75.) for i in range(count)]
    walls = [] if scene == 'open' else [((-100., -500.), (-100., -150.)), ((-100., 150.), (-100., 500.)),
                                      ((250., -100.), (250., 160.))]
    return size, positions, walls, 500


def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def run_one(part, scene_name, arm, count, trial, out):
    gc.collect()
    seed = 2026100800 + trial
    random.seed(seed)
    np.random.seed(seed)
    size, spawns, walls, steps = definition(part, scene_name, count)
    count = len(spawns)
    world = ClosedPlayground(size=size)
    for start, end in walls:
        wall = NormalWall(pos_start=start, pos_end=end)
        world.add(wall, wall.wall_coordinates)
    misc = MiscData(size_area=size, number_drones=count, max_timestep_limit=steps + 100,
                    max_walltime_limit=10000, team_mode=TeamMode.PLACE)
    drones = []
    for sid, spawn in enumerate(spawns):
        settings = dict(part=part, scene=scene_name, arm=arm,
                        protocol=arm if part == 'communication' else 'encounter' if part == 'urge' else 'native')
        drone_type = FastNativeDrone if arm == 'native_fast' else SliceDrone
        drone = drone_type(identifier=sid, misc_data=misc, settings=settings)
        drone.set_competition_mode(True)
        world.add(drone, (spawn, 0.))
        drones.append(drone)
    start_time = time.perf_counter()
    target = None
    initial_unknown = None
    trace = []
    illegal = 0
    first_delivery = [None] * count
    tail_start_tiles = 0
    for step in range(steps):
        for drone in drones:
            drone.elapsed_timestep = step
            drone.elapsed_walltime = time.perf_counter() - start_time
        messages = {drone: {drone.communicator: (None, drone.define_message_for_all())} for drone in drones}
        commands = {drone: drone.control() for drone in drones}
        for command in commands.values():
            if any(not math.isfinite(float(v)) or abs(float(v)) > 1 for v in command.values()) or command['grasper'] != 0 or command['place_bomb'] != 0:
                illegal += 1
            # Motor-only slice scenes do not install the placement device.
            # Validate the red-team zero command before omitting that key.
            command.pop('place_bomb')
        if step == 60 and part == 'communication':
            target = drones[0].grid.state != 0
            initial_unknown = [target & (drone.grid.state == 0) for drone in drones]
        if target is not None and step >= 60:
            fractions = []
            for sid, drone in enumerate(drones):
                needed = initial_unknown[sid]
                fraction = float(np.count_nonzero(needed & (drone.grid.state != 0)) / max(1, np.count_nonzero(needed))) if sid else 1.
                fractions.append(fraction)
                if fraction >= .99 and first_delivery[sid] is None:
                    first_delivery[sid] = step
            if step % 10 == 0:
                trace.append(dict(step=step, delivered=fractions))
        if step == steps - 60:
            tail_start_tiles = sum(d.radio.tile_sent if isinstance(d.radio, EncounterRadio) else d.radio.sent_tiles for d in drones)
        world.step(commands, messages)
    wall_grid, boundary = walls_and_boundary_grid(world)
    truth = wall_grid & (1 - boundary) if part == 'rotation' else wall_grid
    scorer = MapExplorationScorer()
    union_observed = np.logical_or.reduce([d.own_grid.state != 0 for d in drones])
    individual_total = sum(np.count_nonzero(d.own_grid.state) for d in drones)
    union_walls = np.logical_or.reduce([d.own_grid.submission() > 0 for d in drones]).astype(np.uint8)
    score = scorer.score(truth, union_walls, time.perf_counter() - start_time)
    candidate = min(drones, key=lambda d: (-d.grid.known_count, d.identifier))
    candidate_score = scorer.score(truth, candidate.grid.submission(), 0.)
    record = dict(part=part, scene=scene_name, arm=arm, drones=count, trial=trial, seed=seed, steps=steps,
                  walltime=time.perf_counter() - start_time, illegal_commands=illegal,
                  health=[int(d.drone_health) for d in drones],
                  union_known=int(union_observed.sum()), individual_known_total=int(individual_total),
                  duplicate_observation_fraction=float(1 - union_observed.sum() / max(1, individual_total)),
                  known_per_drone_step=float(union_observed.sum() / (count * steps)),
                  map_score=float(score.score), wall_hit_rate=float(score.wall.rate), penalty=float(score.penalty),
                  candidate_map_score=float(candidate_score.score), candidate_known=int(candidate.grid.known_count),
                  candidate_identifier=int(candidate.identifier),
                  controller_mean_ms=[1000 * d.elapsed_control / max(1, d.calls) for d in drones],
                  coop_steps=sum(d.coop_steps for d in drones), escapes=sum(d.motion.escapes for d in drones))
    record['motion_modes'] = [dict(d.motion.modes) for d in drones]
    if part == 'rotation':
        drone = drones[0]
        full = drone.every_step_grid.submission()
        dense_score = scorer.score(truth, full, 0.)
        hits = np.asarray(drone.sensor_history)
        distances = scorer.distance_field(truth)
        if len(hits):
            col = np.clip(np.rint(hits[:, 0] + size[0] / 2).astype(int), 0, size[0] - 1)
            row = np.clip(np.rint(size[1] / 2 - hits[:, 1]).astype(int), 0, size[1] - 1)
            errors = distances[row, col]
            record.update(raw_hit_count=len(hits), raw_error_median=float(np.median(errors)), raw_error_p95=float(np.percentile(errors, 95)))
        record.update(every_step_map_score=float(dense_score.score), every_step_wall_hit_rate=float(dense_score.wall.rate),
                      every_step_penalty=float(dense_score.penalty), raw_under_280_hits=drone.raw_under_280_hits)
        headings = [r['heading'] for r in drone.history if r['heading'] is not None]
        positions = np.array([r['position'] for r in drone.history if r['position'] is not None])
        record.update(measured_heading_span=float(np.ptp(np.unwrap(headings))),
                      measured_position_span=float(np.max(np.linalg.norm(positions - positions[0], axis=1))))
    if part == 'communication':
        record.update(first_delivery_steps=first_delivery,
                      final_delivered_fraction=fractions,
                      needed_cells=[int(mask.sum()) for mask in initial_unknown], delivery_trace=trace,
                      packets=sum(d.radio.sent if isinstance(d.radio, EncounterRadio) else d.radio.sent_packets for d in drones),
                      map_tiles_sent=sum(d.radio.tile_sent if isinstance(d.radio, EncounterRadio) else d.radio.sent_tiles for d in drones),
                      final_60_steps_tiles=sum(d.radio.tile_sent if isinstance(d.radio, EncounterRadio) else d.radio.sent_tiles for d in drones) - tail_start_tiles,
                      own_event_ack=drones[0].radio.acked_at.get(drones[0].batch) if isinstance(drones[0].radio, EncounterRadio) else None)
    if part == 'urge':
        source = drones[0]
        record.update(delivered_at=source.delivered_at, urge_episodes=source.urge_episodes,
                      source_event_remaining=source.radio.outstanding_age(steps),
                      packets=sum(d.radio.sent for d in drones), map_tiles_sent=sum(d.radio.tile_sent for d in drones))
        if source.delivered_at is not None:
            pairs = []
            history_b = {r['step']: r for r in drones[1].history}
            for row in source.history:
                if source.delivered_at + 20 <= row['step'] <= source.delivered_at + 100 and row['position'] is not None:
                    peer = history_b[row['step']]['position']
                    if peer is not None:
                        pairs.append(np.linalg.norm(np.asarray(row['position']) - peer))
            record['post_delivery_separation_mean'] = mean_or_none(pairs)
    if part == 'memory':
        samples = drones[0].memory_samples
        hits = [r['step'] for r in samples if r['revisit']]
        record.update(first_revisit=hits[0] if hits else None, route_laps=drones[0].route_laps,
                      naive_known_fraction=float(np.mean([r['naive_known'] for r in samples])),
                      revisit_fraction=float(np.mean([r['revisit'] for r in samples])), memory_trace=samples)
    name = f'{part}_{scene_name}_{arm}_n{count}_r{trial}'
    (out / 'raw' / f'{name}.json').write_text(json.dumps(record, indent=2))
    if trial == 0:
        histories = [d.history for d in drones]
        (out / 'raw' / f'{name}_tracks.json').write_text(json.dumps(histories))
        arrays = dict(truth=truth, union_walls=union_walls, observed=union_observed)
        if part == 'rotation':
            arrays['every_step_walls'] = drones[0].every_step_grid.submission()
        np.savez_compressed(out / 'raw' / f'{name}_maps.npz', **arrays)
    world.cleanup()
    world.close_window()
    line = json.dumps({k: record.get(k) for k in ('part', 'scene', 'arm', 'drones', 'trial', 'map_score', 'union_known', 'coop_steps', 'first_delivery_steps', 'delivered_at', 'urge_episodes')})
    print(line, flush=True)
    with (out / f'{part}_evaluation.log').open('a') as log:
        log.write(line + '\n')
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', choices=['rotation', 'communication', 'cooperation', 'urge', 'all', 'rate', 'tiny', 'memory', 'extras'], required=True)
    parser.add_argument('--trials', type=int, default=6)
    parser.add_argument('--output', type=Path, default=Path('results_swarm_rescue/slice_validation_20261008'))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / 'raw').mkdir(exist_ok=True)
    parts = (['rotation', 'communication', 'cooperation', 'urge'] if args.part == 'all' else
             ['rate', 'tiny', 'memory'] if args.part == 'extras' else [args.part])
    for part in parts:
        if part == 'rotation':
            specs = [(scene, arm, 1) for scene in ('near', 'far') for arm in ('fixed', 'spin', 'dither', 'translation')]
        elif part == 'communication':
            specs = [(scene, arm, 4 if scene in ('line', 'cycle') else 2) for scene in ('line', 'cycle', 'contact', 'recontact') for arm in ('native', 'encounter')]
        elif part == 'cooperation':
            specs = [(scene, arm, n) for scene in ('open', 'bottleneck') for n in (2, 3, 5) for arm in ('fan', 'aligned', 'cooperative')]
        elif part == 'rate':
            specs = [(scene, 'native_fast', 4 if scene in ('line', 'cycle') else 2) for scene in ('line', 'cycle', 'contact', 'recontact')]
        elif part == 'tiny':
            specs = [('tiny', arm, 1) for arm in ('fixed', 'spin', 'dither', 'translation')]
        elif part == 'memory':
            specs = [(scene, 'visit', 1) for scene in ('straight', 'loop')]
        else:
            specs = [('return', arm, 2) for arm in ('none', 'timer', 'age')]
        records = []
        for trial in range(args.trials):
            for scene, arm, count in specs:
                actual_part = 'communication' if part == 'rate' else 'rotation' if part == 'tiny' else part
                records.append(run_one(actual_part, scene, arm, count, trial, args.output))
                (args.output / f'{part}_summary.json').write_text(json.dumps(records, indent=2))
    paths = sorted(Path(__file__).parent.glob('*.py'))
    (args.output / 'experimental_source_sha256.json').write_text(json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2))


if __name__ == '__main__':
    main()
