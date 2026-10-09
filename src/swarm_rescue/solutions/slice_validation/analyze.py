"""Offline summaries and figures, using saved measurements and score grids."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/swarm_slice_matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(rows, keys, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, values in sorted(grouped.items()):
        entry = dict(zip(keys, key))
        entry['trials'] = len(values)
        for field in fields:
            data = [v[field] for v in values if v.get(field) is not None]
            if data:
                entry[field] = dict(mean=float(np.mean(data)), std=float(np.std(data, ddof=1)) if len(data) > 1 else 0.,
                                    min=float(np.min(data)), max=float(np.max(data)))
        result.append(entry)
    return result


def paired(rows, scene, arm, baseline, field, n=1, percent=False):
    a = {r['trial']: r[field] for r in rows if r['scene'] == scene and r['arm'] == arm and r['drones'] == n}
    b = {r['trial']: r[field] for r in rows if r['scene'] == scene and r['arm'] == baseline and r['drones'] == n}
    samples = np.array([(a[t] / b[t] - 1) * 100 if percent else a[t] - b[t] for t in sorted(a.keys() & b.keys())])
    return dict(mean=float(samples.mean()), min=float(samples.min()), max=float(samples.max()),
                positive=int(np.sum(samples > 0)), trials=len(samples), samples=samples.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('results_swarm_rescue/slice_validation_20261008'))
    args = parser.parse_args()
    out = args.output
    rows = {part: json.loads((out / f'{part}_summary.json').read_text()) for part in ('rotation', 'communication', 'cooperation', 'urge')}
    if (out / 'rate_summary.json').exists():
        rows['communication'] += json.loads((out / 'rate_summary.json').read_text())
    if (out / 'tiny_summary.json').exists():
        rows['rotation'] += json.loads((out / 'tiny_summary.json').read_text())
    analysis = {}
    analysis['rotation'] = summarize(rows['rotation'], ('scene', 'arm'), ('map_score', 'wall_hit_rate', 'penalty', 'every_step_map_score', 'raw_error_median', 'raw_error_p95', 'raw_under_280_hits'))
    analysis['rotation_deltas'] = [dict(scene=scene, arm=arm, **paired(rows['rotation'], scene, arm, 'fixed', 'map_score'))
                                   for scene in sorted({r['scene'] for r in rows['rotation']}) for arm in ('spin', 'dither', 'translation')]
    for row in rows['communication']:
        row['last_receiver_fraction'] = row['final_delivered_fraction'][-1]
        row['all_receivers_99'] = int(all(x >= .99 for x in row['final_delivered_fraction'][1:]))
    analysis['communication'] = summarize(rows['communication'], ('scene', 'arm'), ('last_receiver_fraction', 'all_receivers_99', 'packets', 'map_tiles_sent', 'final_60_steps_tiles'))
    analysis['cooperation'] = summarize(rows['cooperation'], ('scene', 'drones', 'arm'), ('union_known', 'candidate_map_score', 'duplicate_observation_fraction', 'coop_steps', 'escapes'))
    analysis['cooperation_deltas'] = [dict(scene=scene, drones=n, baseline=baseline,
                                          coverage=paired(rows['cooperation'], scene, 'cooperative', baseline, 'union_known', n, True),
                                          map=paired(rows['cooperation'], scene, 'cooperative', baseline, 'candidate_map_score', n))
                                      for scene in ('open', 'bottleneck') for n in (2, 3, 5) for baseline in ('fan', 'aligned')]
    analysis['urge'] = summarize(rows['urge'], ('arm',), ('delivered_at', 'urge_episodes', 'union_known', 'post_delivery_separation_mean', 'map_tiles_sent'))
    analysis['urge_delivery'] = {arm: dict(delivered=sum(r['delivered_at'] is not None for r in rows['urge'] if r['arm'] == arm),
                                         trials=sum(r['arm'] == arm for r in rows['urge'])) for arm in ('none', 'timer', 'age')}
    analysis['urge_coverage_deltas'] = [dict(arm=arm, **paired(rows['urge'], 'return', arm, 'none', 'union_known', 2, True))
                                       for arm in ('timer', 'age')]
    all_rows = [r for values in rows.values() for r in values]
    if (out / 'memory_summary.json').exists():
        memory = json.loads((out / 'memory_summary.json').read_text())
        analysis['memory'] = summarize(memory, ('scene',), ('first_revisit', 'route_laps', 'naive_known_fraction', 'revisit_fraction'))
        analysis['memory_detection'] = {scene: dict(detected=sum(r['first_revisit'] is not None for r in memory if r['scene'] == scene),
                                                    trials=sum(r['scene'] == scene for r in memory)) for scene in ('straight', 'loop')}
        all_rows += memory
    analysis['verification'] = dict(runs=len(all_rows), illegal_commands=sum(r['illegal_commands'] for r in all_rows),
                                    min_health=min(h for r in all_rows for h in r['health']),
                                    removed=sum(h <= 0 for r in all_rows for h in r['health']),
                                    walltime_sum=sum(r['walltime'] for r in all_rows),
                                    control_mean_ms_min=min(t for r in all_rows for t in r['controller_mean_ms']),
                                    control_mean_ms_max=max(t for r in all_rows for t in r['controller_mean_ms']))
    (out / 'analysis.json').write_text(json.dumps(analysis, indent=2))
    images = out / 'images'
    images.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    ax = axes[0, 0]
    for i, scene in enumerate(('near', 'far')):
        values = [r for r in analysis['rotation_deltas'] if r['scene'] == scene]
        for j, value in enumerate(values):
            x = j + (i - .5) * .25
            ax.scatter(np.full(value['trials'], x), value['samples'], s=17, alpha=.5, color=('tab:blue', 'tab:orange')[i])
            ax.plot(x, value['mean'], 'D', color=('tab:blue', 'tab:orange')[i], label=scene if j == 0 else None)
    ax.axhline(0, color='gray', lw=.8)
    ax.set_xticks(range(3), ['spin', 'dither', 'translation'])
    ax.set_ylabel('Map score change vs fixed (points)')
    ax.set_title('Rotation: repeated trials, mapping every 3 steps')
    ax.legend()
    ax = axes[0, 1]
    scenes = ['line', 'cycle', 'contact', 'recontact']
    for i, arm in enumerate(('native', 'native_fast', 'encounter')):
        vals = [next((r['last_receiver_fraction']['mean'] * 100 for r in analysis['communication'] if r['scene'] == scene and r['arm'] == arm), 0) for scene in scenes]
        ax.bar(np.arange(4) + (i - 1) * .23, vals, width=.23, label=arm)
    ax.set_xticks(range(4), scenes)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Missing source-region cells filled (%)')
    ax.set_title('Communication: final receiver')
    ax.legend()
    ax = axes[1, 0]
    vals = [r for r in analysis['cooperation_deltas'] if r['baseline'] == 'fan']
    means = [r['coverage']['mean'] for r in vals]
    ax.bar(range(6), means, color=['tab:blue'] * 3 + ['tab:orange'] * 3)
    for i, value in enumerate(vals):
        ax.scatter(np.full(value['coverage']['trials'], i), value['coverage']['samples'], s=13, color='black', alpha=.5)
    ax.axhline(0, color='gray', lw=.8)
    ax.set_xticks(range(6), [f"{r['scene']}\nn={r['drones']}" for r in vals])
    ax.set_ylabel('Unique observed cells change (%)')
    ax.set_title('Cooperation vs original spread-heading baseline')
    ax = axes[1, 1]
    for arm in ('none', 'timer', 'age'):
        times = [r['delivered_at'] for r in rows['urge'] if r['arm'] == arm and r['delivered_at'] is not None]
        horizons = np.arange(0, 721, 10)
        denominator = analysis['urge_delivery'][arm]['trials']
        ax.plot(horizons, [100 * sum(t <= x for t in times) / denominator for x in horizons], label=arm)
    ax.set_ylim(0, 105)
    ax.set_xlabel('Simulation steps')
    ax.set_ylabel('Confirmed full batch delivery (%)')
    ax.set_title('Rendezvous: acknowledgement-based delivery')
    ax.legend()
    fig.savefig(images / 'overview.png', dpi=160)
    plt.close(fig)
    # Measured tracks over offline wall/observation grids; never truth poses.
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row, (scene, count) in enumerate((('open', 3), ('bottleneck', 5))):
        for col, arm in enumerate(('fan', 'aligned', 'cooperative')):
            stem = f'cooperation_{scene}_{arm}_n{count}_r0'
            tracks = json.loads((out / 'raw' / f'{stem}_tracks.json').read_text())
            with np.load(out / 'raw' / f'{stem}_maps.npz') as arrays:
                truth = arrays['truth']
                observed = arrays['observed']
            w, h = truth.shape[1], truth.shape[0]
            ax = axes[row, col]
            ax.imshow(observed, extent=(-w/2, w/2, -h/2, h/2), cmap='Blues', alpha=.25, vmin=0, vmax=1)
            ax.contour(truth[::-1], levels=[.5], extent=(-w/2, w/2, -h/2, h/2), colors='black', linewidths=.6)
            for i, path in enumerate(tracks):
                xy = np.array([r['position'] for r in path if r['position'] is not None])
                ax.plot(xy[:, 0], xy[:, 1], '.-', lw=.8, ms=2, label=f'#{i}')
            ax.set_title(f'{scene}, n={count}, {arm}')
            ax.set_aspect('equal')
            ax.legend(fontsize=7, loc='lower right')
    fig.savefig(images / 'cooperation_tracks.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, arm in zip(axes, ('none', 'timer', 'age')):
        stem = f'urge_return_{arm}_n2_r0'
        paths = json.loads((out / 'raw' / f'{stem}_tracks.json').read_text())
        for sid, path in enumerate(paths):
            xy = np.array([r['position'] for r in path if r['position'] is not None])
            ax.plot(xy[:, 0], xy[:, 1], '.-', lw=.8, ms=2, label=f'#{sid}')
            if sid == 0:
                urged = np.array([r['position'] for r in path if r['urge'] and r['position'] is not None])
                if len(urged):
                    ax.scatter(urged[:, 0], urged[:, 1], s=10, color='red', label='rendezvous active')
        ax.set_xlim(-900, 150)
        ax.set_ylim(-500, 500)
        ax.set_title(arm)
        ax.set_aspect('equal')
        ax.legend(fontsize=7)
    fig.savefig(images / 'rendezvous_tracks.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for i, arm in enumerate(('fixed', 'spin', 'dither', 'translation')):
        values = [r for r in rows['rotation'] if r['scene'] == 'tiny' and r['arm'] == arm]
        if values:
            axes[0].bar(i, np.mean([r['raw_under_280_hits'] for r in values]))
            axes[1].scatter(np.full(len(values), i), [100 * r['wall_hit_rate'] for r in values], s=25, alpha=.6)
    for ax in axes:
        ax.set_xticks(range(4), ['fixed', 'spin', 'dither', 'translation'])
    axes[0].set_ylabel('Raw lidar hits below 280 px')
    axes[0].set_title('6 px obstacles at 260 px: detection')
    axes[1].set_ylabel('Final wall hit rate (%)')
    axes[1].set_title('Same obstacles: noisy map retention')
    fig.savefig(images / 'tiny_obstacles.png', dpi=160)
    plt.close(fig)
    if (out / 'memory_summary.json').exists():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for ax, scene in zip(axes, ('straight', 'loop')):
            stem = f'memory_{scene}_visit_n1_r0'
            path = json.loads((out / 'raw' / f'{stem}_tracks.json').read_text())[0]
            record = json.loads((out / 'raw' / f'{stem}.json').read_text())
            points = [r for r in path if r['position'] is not None]
            xy = np.array([r['position'] for r in points])
            ax.plot(xy[:, 0], xy[:, 1], '.-', lw=1, ms=2, label='measured path')
            detections = [r['step'] for r in record['memory_trace'] if r['revisit']]
            revisits = np.array([r['position'] for r in points if any(abs(r['step'] - t) <= 5 for t in detections)])
            if len(revisits):
                ax.scatter(revisits[:, 0], revisits[:, 1], s=12, color='red', label='old position revisited')
            ax.set_title(f'{scene}: first revisit {record["first_revisit"]}')
            ax.set_xlabel('Measured world x (px)')
            ax.set_ylabel('Measured world y (px)')
            if scene == 'straight':
                ax.set_ylim(-300, 100)
            ax.set_aspect('equal')
            ax.legend(fontsize=8)
        fig.savefig(images / 'memory_tracks.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for row, scene in enumerate(('near', 'far')):
        for col, arm in enumerate(('fixed', 'spin', 'dither')):
            stem = f'rotation_{scene}_{arm}_n1_r0'
            with np.load(out / 'raw' / f'{stem}_maps.npz') as arrays:
                truth = arrays['truth'] > 0
                predicted = arrays['union_walls'] > 0
            overlay = np.full((*truth.shape, 3), 255, dtype=np.uint8)
            overlay[truth] = (55, 55, 55)
            overlay[predicted] = (220, 65, 65)
            overlay[truth & predicted] = (40, 160, 75)
            h, w = truth.shape
            ax = axes[row, col]
            ax.imshow(overlay, extent=(-w / 2, w / 2, -h / 2, h / 2))
            ax.set_xlim(-350, 350)
            ax.set_ylim(-350, 350)
            ax.set_title(f'{scene}, {arm}, trial 0')
    fig.suptitle('Gray: wall geometry; red: predicted wall; green: exact overlap')
    fig.savefig(images / 'rotation_maps.png', dpi=170)
    plt.close(fig)
    print(json.dumps(analysis['verification'], indent=2))


if __name__ == '__main__':
    main()
