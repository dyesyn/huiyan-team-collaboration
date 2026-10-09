"""Offline statistics and images for the formal team exploration comparison."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/swarm_team_matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def stats(values):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), min=float(values.min()), max=float(values.max()),
                std=float(values.std(ddof=1)) if len(values) > 1 else 0., count=len(values))


def metric(record, name):
    if name == 'credit':
        return record['phase1']['map_breakdown']['credit'] * 100
    if name == 'penalty':
        return record['phase1']['map_breakdown']['penalty'] * 100
    if name == 'control_ms':
        return np.mean([d['timing_mean_ms']['control'] for d in record['diagnostics']])
    if name in ('steps', 'walltime'):
        return record[name]
    return record['phase1'][name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('results_swarm_rescue/team_exploration_20261008'))
    args = parser.parse_args()
    root = args.output
    final = root / 'final'
    paths = {'baseline': root / 'baseline_n5_summary.json', 'filtered_wall_modes': final / 'team_n5_summary.json',
             'production': final / 'no_filter_n5_summary.json', 'budget': final / 'budget_n5_summary.json',
             'core': final / 'core_n5_summary.json'}
    data = {key: json.loads(path.read_text()) for key, path in paths.items() if path.exists()}
    rows = []
    for variant, records in data.items():
        for name in sorted({r['map'] for r in records}):
            group = [r for r in records if r['map'] == name]
            row = dict(variant=variant, map=name, count=len(group))
            for field in ('score_map', 'score_wall', 'score_time', 'round_score', 'credit', 'penalty', 'steps', 'walltime', 'control_ms'):
                row[field] = stats([metric(r, field) for r in group])
            row['placed'] = [r['placed'] for r in group]
            row['end_reasons'] = [next((d['end_reason'] for d in r['diagnostics'] if d['end_reason']), None) for r in group]
            rows.append(row)
    comparisons = []
    for reference in ('baseline', 'budget', 'core'):
        if 'production' not in data or reference not in data:
            continue
        ref = {(r['map'], r['trial']): r for r in data[reference]}
        for name in sorted({r['map'] for r in data['production']}):
            group = [r for r in data['production'] if r['map'] == name and (name, r['trial']) in ref]
            if not group:
                continue
            row = dict(reference=reference, map=name, count=len(group))
            for field in ('score_map', 'score_wall', 'score_time', 'round_score', 'credit', 'penalty', 'steps'):
                values = [metric(r, field) - metric(ref[name, r['trial']], field) for r in group]
                row[field] = dict(**stats(values), positive=sum(v > 0 for v in values), samples=values)
            comparisons.append(row)
    filtered = data.get('filtered_wall_modes', [])
    analysis = dict(grouped=rows, comparisons=comparisons,
                    filter_ablation=dict(delta=stats([r['filter_map_delta'] for r in filtered]),
                                         positive=sum(r['filter_map_delta'] > 0 for r in filtered)))
    wall_stats = []
    for probe in ('wall_slices', 'wall_slices_matched'):
        path = final / probe / 'summary.json'
        if not path.exists():
            continue
        records = json.loads(path.read_text())
        for scene in ('same_side', 'two_sides'):
            control = {r['trial']: r for r in records if r['scene'] == scene and not r['cooperation']}
            treated = [r for r in records if r['scene'] == scene and r['cooperation']]
            delta = [r['score'] - control[r['trial']]['score'] for r in treated]
            entry = dict(probe=probe, scene=scene, delta=dict(**stats(delta), positive=sum(v > 0 for v in delta), samples=delta),
                         control_score=stats([r['score'] for r in control.values()]),
                         cooperation_score=stats([r['score'] for r in treated]))
            for field in ('raw_error_median', 'raw_error_p95'):
                if all(field in r for r in records):
                    entry[field] = dict(control=stats([r[field] for r in control.values()]),
                                        cooperation=stats([r[field] for r in treated]),
                                        delta=stats([r[field] - control[r['trial']][field] for r in treated]))
            wall_stats.append(entry)
    analysis['wall_probes'] = wall_stats
    production = data.get('production', [])
    if production:
        diagnostics = [d for r in production for d in r['diagnostics']]
        modes = Counter()
        for d in diagnostics:
            modes.update(d['team_modes'])
        analysis['production'] = dict(rounds=len(production), crashed=sum(r['crashed'] for r in production),
                                      incomplete_inventory=sum(r['remaining_inventory'] != 0 for r in production),
                                      health_min=min(h for r in production for h in r['health']),
                                      removed=sum(d['removed_during_run'] for d in diagnostics),
                                      modes=dict(modes), revisit_turns=sum(d['revisit_turns'] for d in diagnostics),
                                      acknowledgements=sum(d['acknowledgements'] for d in diagnostics),
                                      rendezvous_started=sum(d['rendezvous_started'] for d in diagnostics),
                                      rendezvous_completed=sum(d['rendezvous_completed'] for d in diagnostics),
                                      rendezvous_timed_out=sum(d['rendezvous_timed_out'] for d in diagnostics),
                                      control_mean_ms=stats([d['timing_mean_ms']['control'] for d in diagnostics]),
                                      control_max_ms=max(d['timing_max_ms']['control'] for d in diagnostics))
    (root / 'analysis.json').write_text(json.dumps(analysis, indent=2))
    images = root / 'images'
    images.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    fig.suptitle('Baseline / production: 3 seeds per map; budget / core: 3 on Map01, 1 on other maps', fontsize=10)
    maps = ['Map01', 'Map02', 'Map03', 'Map04', 'Map05']
    for ax, field, label in zip(axes.flat, ('score_map', 'round_score', 'steps', 'control_ms'),
                                ('Map score (0-100)', 'Local weighted score (difficulty pending)', 'Simulation steps', 'Mean control time per drone (ms)')):
        for i, variant in enumerate(('baseline', 'budget', 'core', 'production')):
            values = [next((r[field]['mean'] for r in rows if r['variant'] == variant and r['map'] == name), np.nan) for name in maps]
            ax.bar(np.arange(5) + (i - 1.5) * .2, values, width=.2, label=variant)
        ax.set_xticks(range(5), maps)
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    fig.savefig(images / 'overview.png', dpi=160)
    plt.close(fig)
    if production:
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
        for col, name in enumerate(('Map01', 'Map03', 'Map05')):
            with np.load(final / 'no_filter' / f'{name}_n5_r0' / 'maps.npz') as arrays:
                truth = arrays['truth'] > 0
                pred = arrays['submitted'] > 0
            baseline_path = next((root / 'baseline' / f'{name}_n5_r0').glob('*_exploration.json'))
            original = np.asarray(json.loads(baseline_path.read_text())['grid']) > 0
            for row, (label, prediction) in enumerate((('baseline', original), ('production', pred))):
                overlay = np.full((*truth.shape, 3), 255, dtype=np.uint8)
                overlay[truth] = (60, 60, 60)
                overlay[prediction] = (220, 65, 65)
                overlay[truth & prediction] = (35, 160, 70)
                ax = axes[row, col]
                ax.imshow(overlay)
                ax.set_title(f'{name}, {label}, seed 0')
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle('Gray: wall geometry; red: predicted walls; green: exact overlap')
        fig.savefig(images / 'map_comparison.png', dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        for ax, name in zip(axes, ('Map01', 'Map03', 'Map05')):
            episode = final / 'no_filter' / f'{name}_n5_r0'
            record = json.loads((episode / 'diagnostics.json').read_text())
            with np.load(episode / 'maps.npz') as arrays:
                truth = arrays['truth']
            h, w = truth.shape
            ax.contour(truth[::-1], levels=[.5], extent=(-w/2, w/2, -h/2, h/2), colors='black', linewidths=.5)
            for d in record['diagnostics']:
                samples = [s for s in d['history'] if s['position'] is not None]
                xy = np.asarray([s['position'] for s in samples])
                ax.plot(xy[:, 0], xy[:, 1], '.-', lw=.8, ms=2, label=f'#{d["identifier"]}')
                returns = np.asarray([s['position'] for s in samples if s['team_mode'] == 'rendezvous'])
                if len(returns):
                    ax.scatter(returns[:, 0], returns[:, 1], s=12, color='red')
            ax.set_aspect('equal')
            ax.set_title(name + ': measured tracks, red = rendezvous')
            ax.legend(fontsize=7)
        fig.savefig(images / 'measured_tracks.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    matched = [r for r in wall_stats if r['probe'] == 'wall_slices_matched']
    for i, value in enumerate(matched):
        axes[0].scatter(np.full(len(value['delta']['samples']), i), value['delta']['samples'], color='black', s=25)
        axes[0].plot(i, value['delta']['mean'], 'D', color='tab:blue')
        for j, variant in enumerate(('control', 'cooperation')):
            axes[1].bar(i + (j - .5) * .3, value['raw_error_median'][variant]['mean'], width=.3,
                        color=('tab:blue', 'tab:orange')[j], label=variant if i == 0 else None)
    axes[0].axhline(0, color='gray', lw=.8)
    axes[0].set_ylabel('Map score change vs same-speed independent sweep')
    axes[1].set_ylabel('Mean raw median wall error (px)')
    for ax in axes:
        ax.set_xticks(range(len(matched)), [r['scene'] for r in matched])
    axes[1].legend()
    fig.savefig(images / 'wall_cooperation.png', dpi=160)
    plt.close(fig)
    print(json.dumps(analysis.get('production', {}), indent=2))


if __name__ == '__main__':
    main()
