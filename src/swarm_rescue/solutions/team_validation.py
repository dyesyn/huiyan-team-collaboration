"""Official competition rounds with solution-only variant selection and diagnostics."""
import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=('baseline', 'budget', 'core', 'team', 'no_urge', 'no_filter', 'pre_refactor'), default='team')
    parser.add_argument('--maps', nargs='+', default=['Map01'])
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--drones', type=int, default=5)
    parser.add_argument('--wall-slices', action='store_true')
    parser.add_argument('--island-filter', action='store_true')
    parser.add_argument('--wall-cooperation', action='store_true')
    parser.add_argument('--matched-wall-speed', action='store_true')
    parser.add_argument('--suite', choices=('production', 'ablation', 'single'))
    parser.add_argument('--output', type=Path, default=Path('results_swarm_rescue/team_exploration_20261008'))
    args = parser.parse_args()
    if args.suite:
        import subprocess
        import sys
        all_maps = ['Map01', 'Map02', 'Map03', 'Map04', 'Map05']
        if args.suite == 'production':
            specs = [('no_filter', all_maps, 3, 5)]
        elif args.suite == 'ablation':
            specs = [(variant, ['Map01'], 3, 5) for variant in ('budget', 'core')]
            specs += [(variant, all_maps[1:], 1, 5) for variant in ('budget', 'core')]
        else:
            specs = [('baseline', ['Map01'], 1, 1), ('team', ['Map01'], 3, 1)]
        for variant, maps, trials, count in specs:
            command = [sys.executable, '-B', '-m', 'swarm_rescue.solutions.team_validation',
                       '--variant', variant, '--maps', *maps, '--trials', str(trials),
                       '--drones', str(count), '--output', str(args.output)]
            subprocess.run(command, check=True)
        return
    if args.wall_slices:
        from swarm_rescue.solutions.team_wall_validation import run
        run(args.output, args.trials, matched_speed=args.matched_wall_speed)
        return
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/swarm_team_matplotlib')
    import numpy as np
    import yaml
    from swarm_rescue.solutions import my_drone_eval as entry
    if args.variant == 'pre_refactor':
        import importlib.util
        snapshot = Path(__file__).resolve().parents[3] / 'local_artifacts/pre_refactor/solutions/cooperative_place_drone.py'
        if not snapshot.is_file():
            raise RuntimeError('pre_refactor is local-only; its archived source is not uploaded to GitHub')
        spec = importlib.util.spec_from_file_location('swarm_pre_refactor', snapshot)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        selected = module.CooperativePlaceDrone
    elif args.variant == 'baseline':
        from swarm_rescue.solutions.my_place_drone import MyPlaceDrone
        selected = MyPlaceDrone
    elif args.variant == 'budget':
        from types import SimpleNamespace
        from swarm_rescue.solutions.my_place_drone import MyPlaceDrone
        from swarm_rescue.solutions.cooperative_place_drone import CooperativePlaceDrone
        from swarm_rescue.solutions.team_parameters import DEFAULTS

        class Budget(MyPlaceDrone):
            PARAMETERS = DEFAULTS

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.team = SimpleNamespace(rendezvous_until=0)

            def _maybe_submit(self, now):
                CooperativePlaceDrone._maybe_submit(self, now)

        selected = Budget
    else:
        from swarm_rescue.solutions.cooperative_place_drone import CooperativePlaceDrone
        from swarm_rescue.solutions.team_parameters import DEFAULTS
        changes = {}
        if args.island_filter:
            changes['island_filter_enabled'] = True
        if args.wall_cooperation:
            changes['wall_cooperation_enabled'] = True
        if args.variant in ('core', 'no_urge'):
            changes.update(cooperation_enabled=False, island_filter_enabled=False)
        if args.variant == 'no_urge':
            changes['rendezvous_enabled'] = False
        if args.variant == 'no_filter':
            changes['island_filter_enabled'] = False

        class Selected(CooperativePlaceDrone):
            PARAMETERS = dataclasses.replace(DEFAULTS, **changes)
        selected = Selected
    # Configure the solution factory, not framework globals or runtime physics.
    entry.PLACE_DRONE_CLASS = selected
    from swarm_rescue.launcher import Launcher

    class DiagnosticLauncher(Launcher):
        def _configure_map_for_team(self, the_map, config, mode):
            super()._configure_map_for_team(the_map, config, mode)
            self.test_drones = list(the_map.drones)
            from swarm_rescue.simulation.reporting.place_score_manager import walls_and_boundary_grid
            self.test_truth, _ = walls_and_boundary_grid(the_map.playground)

        def one_round(self, config, number, *round_args, **round_kwargs):
            result = super().one_round(config, number, *round_args, **round_kwargs)
            record = dict(map=config.map_name, variant=args.variant, trial=trial, seed=seed,
                          drones=args.drones, steps=result[2], walltime=result[7],
                          walltime_limit_reached=result[8], crashed=result[9], placed=result[11],
                          remaining_inventory=result[13], phase1=dataclasses.asdict(result[14]),
                          health=[int(d.drone_health) for d in self.test_drones],
                          parameters=dataclasses.asdict(selected.PARAMETERS),
                          diagnostics=[d.diagnostics() for d in self.test_drones])
            submitter = next((d for d in self.test_drones if d.end_reason), None)
            if submitter is not None:
                from swarm_rescue.tools.map_exploration_scoring import scorer_for_walltime
                unfiltered = submitter.grid.submission()
                prediction = submitter._exploration_map_submission
                score = scorer_for_walltime(self.max_walltime_limit).score(self.test_truth, unfiltered, result[7])
                record['unfiltered_map_score'] = float(score.score)
                record['filter_map_delta'] = record['phase1']['score_map'] - float(score.score)
                np.savez_compressed(episode / 'maps.npz', truth=self.test_truth, submitted=prediction, unfiltered=unfiltered)
            (episode / 'diagnostics.json').write_text(json.dumps(record, indent=2))
            records[:] = [r for r in records if (r['map'], r['trial'], r['drones']) != (record['map'], trial, args.drones)]
            records.append(record)
            return result

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = out / f'{args.variant}_n{args.drones}_summary.json'
    records = json.loads(summary.read_text()) if summary.exists() else []
    for trial in range(args.trials):
        for map_name in args.maps:
            seed = 2026100800 + trial
            random.seed(seed)
            np.random.seed(seed)
            episode = out / args.variant / f'{map_name}_n{args.drones}_r{trial}'
            episode.mkdir(parents=True, exist_ok=True)
            config = dict(stat_saving_enabled=False, state_recording_enabled=True,
                          video_capture_enabled=False, evaluation_plan=[dict(
                              map_name=map_name, team_mode='place', nb_rounds=1, config_weight=1,
                              number_drones=args.drones, initial_bombs_per_drone=2, zones_config=[])])
            config_path = episode / 'debug_config.yml'
            config_path.write_text(yaml.safe_dump(config, allow_unicode=True))
            os.environ['SWARM_RESCUE_RESULT_PATH'] = str(episode)
            with (episode / 'evaluation.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                launcher = DiagnosticLauncher(config_path=str(config_path))
                ok = launcher.go(stop_at_first_crash=True, headless=True, competition_mode=True)
            summary.write_text(json.dumps(records, indent=2))
            last = records[-1]
            line = {k: last[k] for k in ('variant', 'map', 'trial', 'steps', 'walltime', 'placed', 'crashed')}
            line.update(map_score=last['phase1']['score_map'], wall_score=last['phase1']['score_wall'],
                        time_score=last['phase1']['score_time'], score=last['phase1']['round_score'])
            print(json.dumps(line, ensure_ascii=False), flush=True)
            if not ok:
                raise RuntimeError(f'Competition evaluation failed: {episode}')
    source = Path(__file__).parent
    (out / f'{args.variant}_source_sha256.json').write_text(json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                                                   for p in source.glob('*.py')}, indent=2))


if __name__ == '__main__':
    main()
