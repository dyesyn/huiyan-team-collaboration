"""Sequential official place-mode evaluations, one fresh process per map.

Example: .venv/bin/python -B -m swarm_rescue.solutions.batch_validation \
    --solution my_drone_eval.py --maps all --seed 2026111201
The parent, --list and --dry-run need no display; rounds use xvfb-run by default.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[3]
SOLUTIONS = ROOT / 'src/swarm_rescue/solutions'
FIELDS = ('map', 'seed', 'status', 'map50', 'wall20', 'time10', 'subtotal80',
          'placed', 'confirmed', 'remaining', 'steps', 'walltime', 'end_reasons',
          'min_health', 'illegal_commands', 'control_mean_ms', 'walltime_limit_reached',
          'crashed', 'difficulty', 'error')


def discover_maps():
    """Use exactly the map classes imported by the official launcher."""
    tree = ast.parse((ROOT / 'src/swarm_rescue/launcher.py').read_text())
    return sorted({alias.name for node in tree.body if isinstance(node, ast.ImportFrom)
                   and (node.module or '').startswith('swarm_rescue.maps.map_')
                   for alias in node.names})


def select_maps(values):
    available = discover_maps()
    if values == ['all']:
        return available
    aliases = {name.lower(): name for name in available}
    aliases.update({'map_' + name[3:].lower(): name for name in available})
    chosen = []
    for value in values:
        key = Path(value).stem.lower()
        name = aliases.get(key)
        if name is None:
            raise ValueError(f'Unknown map {value!r}; available: {", ".join(available)}')
        if name in chosen:
            raise ValueError(f'Duplicate map: {name}')
        chosen.append(name)
    return chosen


def solution_spec(value):
    """Accept a solutions module, filename, or repo path, optionally :Class."""
    name, sep, class_name = value.partition(':')
    if sep and not class_name.isidentifier():
        raise ValueError('Use --solution module_or_file:ClassName')
    if '/' in name or name.endswith('.py'):
        path = Path(name)
        if not path.is_absolute():
            path = (ROOT / path) if (ROOT / path).is_file() else SOLUTIONS / path
        path = path.resolve()
        if not path.is_relative_to(SOLUTIONS) or path.suffix != '.py':
            raise ValueError('Solution files must be Python modules inside solutions/')
        module = 'swarm_rescue.solutions.' + '.'.join(path.relative_to(SOLUTIONS).with_suffix('').parts)
    else:
        module = name if name.startswith('swarm_rescue.solutions.') else 'swarm_rescue.solutions.' + name
        path = ROOT / 'src' / (module.replace('.', '/') + '.py')
    if not path.is_file():
        raise ValueError(f'Solution file does not exist: {path}')
    return module, class_name or None


def output_path(value):
    out = Path(value).resolve()
    archive = ROOT / 'swarm-eod-main'
    if out.is_relative_to(archive) or not any(
        out.is_relative_to((ROOT / name).resolve()) and out != (ROOT / name).resolve()
        for name in ('local_artifacts', 'results_swarm_rescue')
    ):
        raise ValueError('Output must be a new subdirectory of local_artifacts/ or results_swarm_rescue/, outside the archive')
    return out


def source_hashes():
    paths = list(SOLUTIONS.rglob('*.py'))
    paths += list(SOLUTIONS.rglob('*.yml'))
    paths += [ROOT / 'config/competition_place_eval_plan.yml', ROOT / 'req.txt']
    paths += list((ROOT / 'src/swarm_rescue').rglob('*.py'))
    paths += list((ROOT / 'map_data').glob('*'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths)) if p.is_file()}


def environment_metadata():
    return dict(executable=sys.executable, python=sys.version,
                python_binary_sha256=hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
                packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()})


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def summarize(record, map_name, seed, error=''):
    row = dict.fromkeys(FIELDS)
    row.update(map=map_name, seed=seed, status='failed', difficulty='pending', error=error)
    if record:
        row.update({key: record.get(key) for key in FIELDS if key in record})
        row['end_reasons'] = '; '.join(record.get('end_reasons', []))
        row['status'] = 'ok' if record.get('valid') and not error else 'failed'
        row['error'] = error or '; '.join(record.get('validation_errors', []))
    return row


def write_summary(out, rows):
    write_json(out / 'summary.json', rows)
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# 批量地图测试', '',
             'competition；分数列为加权建图/50、炸墙/20、时间/10及80分小计。布局难度20分pending，不能视为完整100分总分。', '',
             '| 地图 | 状态 | 建图/50 | 炸墙/20 | 时间/10 | 小计/80 | 放弹/确认 | 剩余 | 步数 | 墙钟秒 | 最低健康 | 结束原因 |',
             '|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|']
    def fmt(value):
        return '—' if value is None else f'{value:.3f}' if isinstance(value, float) else str(value)
    for row in rows:
        values = [row[k] for k in ('map', 'status', 'map50', 'wall20', 'time10', 'subtotal80')]
        values += [f'{fmt(row["placed"])}/{fmt(row["confirmed"])}']
        values += [row[k] for k in ('remaining', 'steps', 'walltime', 'min_health', 'end_reasons')]
        lines.append('| ' + ' | '.join(fmt(v).replace('|', '/') for v in values) + ' |')
    for row in rows:
        if row['error']:
            lines += ['', f'- {row["map"]}: {row["error"]}']
    (out / 'SCORES.md').write_text('\n'.join(lines) + '\n')


def load_drone(spec):
    module_name, class_name = solution_spec(spec)
    module = importlib.import_module(module_name)
    if class_name:
        cls = getattr(module, class_name)
    elif hasattr(module, 'drone_class_for_mode'):
        cls = module.drone_class_for_mode('place')
    elif hasattr(module, 'MyDroneEval'):
        cls = module.MyDroneEval
    else:
        from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
        classes = [value for value in vars(module).values() if inspect.isclass(value)
                   and value.__module__ == module_name and issubclass(value, DroneAbstract)]
        if len(classes) != 1:
            raise ValueError('Specify :ClassName when a file has no factory and not exactly one local drone class')
        cls = classes[0]
    from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
    if not inspect.isclass(cls) or not issubclass(cls, DroneAbstract):
        raise ValueError('Selected entry must be a DroneAbstract subclass')
    return cls


def run_one(args):
    """Evaluator-only observation; never feeds data to a policy."""
    import dataclasses
    import numpy as np
    import yaml

    episode = args.output / f'{args._run_one}_s{args.seed}'
    manifest = json.loads((args.output / 'manifest.json').read_text())
    if source_hashes() != manifest['source_hashes']:
        raise RuntimeError('Source/config changed since batch started; use a new output directory')
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ['SWARM_RESCUE_RESULT_PATH'] = str(episode)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/swarm_batch_matplotlib')
    cls = load_drone(args.solution)
    from swarm_rescue.solutions import my_drone_eval
    original_factory = my_drone_eval.drone_class_for_mode
    my_drone_eval.drone_class_for_mode = lambda mode: cls if mode == 'place' else original_factory(mode)
    from swarm_rescue.launcher import Launcher

    class BatchLauncher(Launcher):
        def _configure_map_for_team(self, the_map, config, mode):
            super()._configure_map_for_team(the_map, config, mode)
            self.batch_drones = list(the_map.drones)
            self.batch_samples = {id(d): [] for d in self.batch_drones}
            self.batch_illegal = {id(d): 0 for d in self.batch_drones}
            for drone in self.batch_drones:
                control = drone.control
                def observed(_drone=drone, _control=control):
                    start = time.perf_counter()
                    command = _control()
                    self.batch_samples[id(_drone)].append(time.perf_counter() - start)
                    self.batch_illegal[id(_drone)] += int(any(
                        not math.isfinite(float(v)) or abs(float(v)) > 1.000001
                        for v in command.values()) or command.get('grasper') != 0)
                    return command
                drone.control = observed

        def one_round(self, *positional, **keywords):
            result = super().one_round(*positional, **keywords)
            if result is None or result[14] is None:
                raise RuntimeError('Official launcher returned no place score')
            phase1 = dataclasses.asdict(result[14])
            cfg = self.place_score_manager.config
            agents = []
            submitted = []
            for d in self.batch_drones:
                grid = getattr(d, '_exploration_map_submission', None)
                if grid is not None:
                    submitted.append(grid)
                samples = np.asarray(self.batch_samples[id(d)], dtype=float) * 1000
                agents.append(dict(id=int(d.identifier), health=float(d.drone_health),
                    confirmed=getattr(d, 'bomb_successes', None),
                    end_reason=getattr(d, 'end_reason', ''), illegal=self.batch_illegal[id(d)],
                    control_ms=dict(count=len(samples), mean=float(samples.mean()) if len(samples) else None,
                        p95=float(np.percentile(samples, 95)) if len(samples) else None,
                        max=float(samples.max()) if len(samples) else None)))
            known_confirmations = all(a['confirmed'] is not None for a in agents)
            confirmations = sum(a['confirmed'] for a in agents) if known_confirmations else None
            expected_shape = (int(self.size_area[1]), int(self.size_area[0]))
            submission_valid = bool(submitted) and all(
                g.shape == expected_shape and np.isin(g, [0, 1]).all() for g in submitted)
            reasons = list(dict.fromkeys(a['end_reason'] for a in agents if a['end_reason']))
            if not reasons:
                reasons = ['official walltime limit' if result[8] else
                           'simulation crashed' if result[9] else 'official termination (no policy reason)']
            illegal = sum(a['illegal'] for a in agents)
            errors = []
            if result[9]: errors.append('simulation crashed')
            if illegal: errors.append('illegal commands')
            if not submission_valid: errors.append('missing or invalid binary submission')
            if known_confirmations and confirmations != result[11]: errors.append('placement confirmation mismatch')
            all_samples = [v * 1000 for samples in self.batch_samples.values() for v in samples]
            self.batch_record = dict(map=args._run_one, seed=args.seed,
                solution=args.solution, drone_class=f'{cls.__module__}:{cls.__name__}',
                competition_mode=True, zones_config=manifest['zones_config'],
                drones=len(agents), bombs_per_drone=args.bombs,
                steps=result[2], walltime=result[7], walltime_limit_reached=bool(result[8]),
                crashed=bool(result[9]), placed=result[11], confirmed=confirmations,
                remaining=result[13], phase1=phase1, map50=cfg.w_exploration * phase1['score_map'],
                wall20=cfg.w_wall * phase1['score_wall'], time10=cfg.w_time * phase1['score_time'],
                subtotal80=phase1['round_score'], difficulty='pending', agents=agents,
                end_reasons=reasons, min_health=min(a['health'] for a in agents),
                illegal_commands=illegal, submission_count=len(submitted), submission_valid=submission_valid,
                control_mean_ms=float(np.mean(all_samples)) if all_samples else None,
                valid=not errors, validation_errors=errors)
            write_json(episode / 'scores.json', self.batch_record)
            return result

    launcher = BatchLauncher(config_path=str(episode / 'config.yml'))
    okay = launcher.go(stop_at_first_crash=True, headless=True, competition_mode=True)
    record = launcher.batch_record
    if not okay or not record['valid']:
        raise RuntimeError(f'Round validation failed: {record["validation_errors"]}')
    if source_hashes() != manifest['source_hashes']:
        raise RuntimeError('Source/config changed during round')


def parser_for_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solution', default='my_drone_eval.py', help='solutions file or module, optionally :ClassName')
    parser.add_argument('--maps', nargs='+', default=['all'], help='all, or Map01 Map04 Map07t4 ...')
    parser.add_argument('--seed', type=int, default=2026111201, help='same seed reset for every map (default: 2026111201)')
    parser.add_argument('--drones', type=int, default=5)
    parser.add_argument('--bombs', type=int, default=2, help='initial bombs per drone')
    parser.add_argument('--output', type=Path, help='new local result directory; default: timestamped local_artifacts/batch_validation/')
    parser.add_argument('--display', choices=['xvfb', 'current'], default='xvfb', help='virtual display by default, or existing DISPLAY')
    parser.add_argument('--timeout', type=float, default=900, help='process timeout per map in seconds, including scoring (default: 900)')
    parser.add_argument('--list', action='store_true', help='list maps and solution files, without importing the engine')
    parser.add_argument('--dry-run', action='store_true', help='print plan without creating outputs or running rounds')
    parser.add_argument('--_run-one', help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    parser = parser_for_cli()
    args = parser.parse_args(argv)
    if args.list:
        print('Maps: ' + ' '.join(discover_maps()))
        print('Solutions (use :ClassName to resolve ambiguity):')
        print('\n'.join(str(p.relative_to(SOLUTIONS)) for p in sorted(SOLUTIONS.glob('*.py'))
                        if p.name.endswith('_drone.py') or p.name == 'my_drone_eval.py'))
        return 0
    try:
        maps = select_maps(args.maps)
        solution_spec(args.solution)
        if args.drones < 1 or args.bombs < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError('drones >= 1, bombs >= 0 and a finite timeout > 0 are required')
        args.output = output_path(args.output or ROOT / 'local_artifacts/batch_validation' /
                                  datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    except ValueError as exc:
        parser.error(str(exc))
    if args._run_one:
        try:
            run_one(args)
            return 0
        except Exception as exc:
            write_json(args.output / f'{args._run_one}_s{args.seed}' / 'error.json',
                       dict(error=str(exc), traceback=traceback.format_exc()))
            traceback.print_exc()
            return 1
    plan = dict(solution=args.solution, maps=maps, seed=args.seed, drones=args.drones,
                bombs_per_drone=args.bombs, competition_mode=True, output=str(args.output),
                display=args.display, timeout=args.timeout)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    import yaml
    config = yaml.safe_load((ROOT / 'config/competition_place_eval_plan.yml').read_text())
    template = dict(config['evaluation_plan'][0])
    zones = template.get('zones_config', [])
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f'Output already exists; choose a new directory: {args.output}')
    manifest = dict(plan, zones_config=zones, source_hashes=source_hashes(),
                    created_at=datetime.now().astimezone().isoformat(), python=sys.version,
                    environment=environment_metadata(),
                    command=sys.argv, state_recording_enabled=False, video_capture_enabled=False)
    write_json(args.output / 'manifest.json', manifest)
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONHASHSEED=str(args.seed % (2**32)))
    rows = []
    print(f'Output: {args.output}', flush=True)
    for name in maps:
        episode = args.output / f'{name}_s{args.seed}'
        episode.mkdir()
        item = dict(template, map_name=name, team_mode='place', nb_rounds=1,
                    number_drones=args.drones, initial_bombs_per_drone=args.bombs)
        config.update(stat_saving_enabled=False, state_recording_enabled=False, video_capture_enabled=False,
                      evaluation_plan=[item])
        (episode / 'config.yml').write_text(yaml.safe_dump(config))
        cmd = [sys.executable, '-B', '-m', 'swarm_rescue.solutions.batch_validation',
               '--_run-one', name, '--seed', str(args.seed), '--solution', args.solution,
               '--drones', str(args.drones), '--bombs', str(args.bombs), '--output', str(args.output)]
        if args.display == 'xvfb':
            cmd = ['xvfb-run', '-a', *cmd]
        error = ''
        print(f'START {name} seed={args.seed}', flush=True)
        try:
            with (episode / 'evaluation.log').open('w') as log:
                child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = child.wait(timeout=args.timeout)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                    raise
            if code:
                error = f'process exit {code}; see {episode.name}/evaluation.log'
        except KeyboardInterrupt:
            rows.append(summarize(None, name, args.seed, 'interrupted by user'))
            write_summary(args.output, rows)
            return 130
        except (OSError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
        record_path = episode / 'scores.json'
        record = json.loads(record_path.read_text()) if record_path.exists() else None
        if (episode / 'error.json').exists():
            error = json.loads((episode / 'error.json').read_text())['error']
        row = summarize(record, name, args.seed, error or ('' if record else 'No scores produced; see evaluation.log'))
        rows.append(row)
        write_summary(args.output, rows)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f'Finished {len(rows)} maps; scores: {args.output / "SCORES.md"}', flush=True)
    return 0 if all(r['status'] == 'ok' for r in rows) else 1


def cli(argv=None):
    # Treat external termination like Ctrl-C so the waiting parent reaps its
    # independent child process group and writes the interrupted summary row.
    def terminate(_signum, _frame):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        return main(argv)
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    raise SystemExit(cli())
