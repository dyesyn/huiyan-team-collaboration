"""One official round using the currently delivered public default factory.

Run in a fresh process per seed. Instrumentation is evaluator-owned and does
not expose truth to the controller. Raw round products stay in local artifacts.
"""
import argparse
from collections import defaultdict
import contextlib
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import yaml


def statistics(values):
    values = np.asarray(values, float)*1000
    return dict(count=len(values), mean_ms=float(values.mean()) if len(values) else 0.,
                p95_ms=float(np.percentile(values, 95)) if len(values) else 0.,
                max_ms=float(values.max()) if len(values) else 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', choices=tuple(f'Map{i:02}' for i in (1,2,3,4,5,7)), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, help='Optional frozen complete solution package')
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if not (root/'config/competition_place_eval_plan.yml').is_file():
        root = Path(__file__).resolve().parents[3]
    out = args.output.resolve()
    if out.is_relative_to(root/'swarm-eod-main') or not any(
            out.is_relative_to((root/name).resolve()) for name in ('local_artifacts', 'results_swarm_rescue')):
        parser.error('Use local_artifacts or results_swarm_rescue outside the official archive')
    episode = out/f'{args.map}_s{args.seed}'
    episode.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/swarm_baseline_matplotlib')
    import swarm_rescue.solutions as package
    if args.source:
        package.__path__ = [str(args.source.resolve())]
    from swarm_rescue.solutions import my_drone_eval as entry
    default_class = entry.drone_class_for_mode('place')
    source = args.source.resolve() if args.source else Path(entry.__file__).parent
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in source.rglob('*.py')}

    class Instrumented(default_class):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.samples = defaultdict(list)
            self.illegal = 0
            self.trajectory = []

        def _record_time(self, name, start):
            elapsed = time.perf_counter()-start
            self._timing[name] += elapsed
            self._timing_max[name] = max(self._timing_max[name], elapsed)
            self.samples[name].append(elapsed)

        def control(self):
            algorithm_started=time.perf_counter()
            command = super().control()
            self.samples['control_inclusive'].append(time.perf_counter()-algorithm_started)
            self.illegal += int(any(not math.isfinite(float(v)) or abs(float(v)) > 1
                                   for v in command.values()) or command['grasper'] != 0)
            if self.elapsed_timestep % 12 == 0 and not self.removed:
                position = self.measured_gps_position()
                if position is not None and np.isfinite(position).all():
                    self.trajectory.append((int(self.elapsed_timestep), tuple(map(float, position))))
            return command

    entry.PLACE_DRONE_CLASS = Instrumented
    from swarm_rescue.launcher import Launcher

    class DiagnosticLauncher(Launcher):
        def _configure_map_for_team(self, the_map, config, mode):
            super()._configure_map_for_team(the_map, config, mode)
            self.test_drones = list(the_map.drones)

        def one_round(self, config, number, *positional, **keywords):
            result = super().one_round(config, number, *positional, **keywords)
            drones = self.test_drones
            diagnostics = [d.diagnostics() for d in drones]
            submitted = [d for d in drones if d._exploration_map_submission is not None]
            selected = submitted[0] if submitted else None
            misc = drones[0]._misc_data
            record = dict(version=default_class.__name__, map=args.map, seed=args.seed,
                competition_mode=True, drones=len(drones), bombs_per_drone=2,
                step_limit=misc.max_timestep_limit, walltime_limit=misc.max_walltime_limit,
                steps=result[2], walltime=result[7], walltime_limit_reached=result[8],
                crashed=result[9], placed=result[11], remaining_inventory=result[13],
                phase1=dataclasses.asdict(result[14]), diagnostics=diagnostics,
                selected_submitter=None if selected is None else int(selected.identifier),
                submission_count=len(submitted), confirmed=sum(d['bomb_successes'] for d in diagnostics),
                illegal_commands=sum(d.illegal for d in drones), source_hashes=hashes,
                end_reasons=[d.end_reason for d in drones if d.end_reason],
                map_count_consistent=all(d.grid.known_count == np.count_nonzero(d.grid.state) for d in drones),
                timing={key:statistics([v for d in drones for v in d.samples[key]])
                        for key in ('control', 'control_inclusive', 'mapping', 'motion', 'planning', 'send', 'receive')},
                difficulty='pending')
            record['submission_valid'] = bool(selected is not None
                and selected._exploration_map_submission.shape == (selected.grid.height, selected.grid.width)
                and set(np.unique(selected._exploration_map_submission)).issubset({0, 1}))
            record['four_state_valid'] = all(set(np.unique(d.grid.state)).issubset({0,1,2,3}) for d in drones)
            for d in drones:
                np.testing.assert_array_equal(d.grid.submission(), np.repeat(np.repeat(
                    (d.grid.state == 2).astype(np.uint8), d.p.resolution, 0), d.p.resolution, 1)
                    [:d.grid.height, :d.grid.width])
            np.savez_compressed(episode/'final_maps.npz', **{
                f'drone_{d.identifier}_{name}':getattr(d.grid,name) for d in drones
                for name in ('state','stamp','source','semantic_stamp','log_odds')})
            (episode/'traces.json').write_text(json.dumps([
                dict(id=int(d.identifier), trajectory=d.trajectory) for d in drones]))
            (episode/'diagnostics.json').write_text(json.dumps(record, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            self.record = record
            return result

    random.seed(args.seed)
    np.random.seed(args.seed)
    config = yaml.safe_load((root/'config/competition_place_eval_plan.yml').read_text())
    config.update(stat_saving_enabled=False, state_recording_enabled=False, video_capture_enabled=False)
    config['evaluation_plan'] = [dict(map_name=args.map, team_mode='place', nb_rounds=1,
        config_weight=1, number_drones=5, initial_bombs_per_drone=2, zones_config=[])]
    config_path = episode/'config.yml'
    config_path.write_text(yaml.safe_dump(config))
    os.environ['SWARM_RESCUE_RESULT_PATH'] = str(episode)
    with (episode/'evaluation.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        launcher = DiagnosticLauncher(config_path=str(config_path))
        okay = launcher.go(stop_at_first_crash=True, headless=True, competition_mode=True)
    r = launcher.record
    valid = bool(okay and not r['crashed'] and not r['illegal_commands']
        and r['submission_valid'] and r['map_count_consistent'] and r['four_state_valid']
        and not r['walltime_limit_reached'] and r['placed'] == r['confirmed'])
    (episode/'validation.json').write_text(json.dumps(dict(passed=valid,
        all_ten_confirmed=r['confirmed']==10, single_submitter=r['submission_count']==1)))
    print(json.dumps(dict(map=args.map,seed=args.seed,steps=r['steps'],placed=r['placed'],
        confirmed=r['confirmed'],remaining=r['remaining_inventory'],
        map_score=r['phase1']['score_map'],wall20=.2*r['phase1']['score_wall'],
        time100=r['phase1']['score_time'],subtotal80=r['phase1']['round_score'],
        control_ms=r['timing']['control']['mean_ms'],valid=valid)),flush=True)
    if not valid:
        raise RuntimeError(f'Baseline round failed: {episode}')


if __name__ == '__main__':
    main()
