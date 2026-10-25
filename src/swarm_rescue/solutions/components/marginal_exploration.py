"""Temporary work coverage over native Frontier/BFS candidates and radio claims."""
import math
from collections import deque

import numpy as np

from swarm_rescue.solutions.components.exploration_coordination import (
    ExplorationCoordinator, NAMES, sectors,
)
from swarm_rescue.solutions.components.frontier_planner import reconstruct_path, line_is_clear


def tree_distance(a, b, resolution):
    """Known FREE BFS-tree distance; close points across a wall stay separate."""
    shared = 0
    for x, y in zip(a, b):
        if x != y:
            break
        shared += 1
    return (len(a) + len(b) - 2 * shared) * resolution


def known_distance(a, b, planner):
    # A BFS tree can have arbitrarily different tie-breaking branches in an
    # open room. A certified clear segment supplies its exact grid cost there;
    # otherwise use the actually discovered FREE route through the common root.
    if a and b and line_is_clear(planner.walkable, a[-1], b[-1]):
        return sum(abs(x-y) for x, y in zip(a[-1], b[-1])) * planner.snapshot.resolution
    return tree_distance(a, b, planner.snapshot.resolution)


def overlap(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


def observation_patch(snapshot, goal):
    """Coarse prospective UNKNOWN coverage, stopped by measured solid cells.

    Unknown beyond the first return is only a shallow observation potential,
    never a navigable cell or map evidence. No hidden map or teammate state.
    """
    state = snapshot.state
    h, w = state.shape
    result = set()
    r0, c0 = goal
    for angle in np.arange(24) * (2 * math.pi / 24):
        first = None
        for distance in np.arange(snapshot.resolution, 145., snapshot.resolution):
            r = int(round(r0 - math.sin(angle) * distance / snapshot.resolution))
            c = int(round(c0 + math.cos(angle) * distance / snapshot.resolution))
            if not (0 <= r < h and 0 <= c < w) or state[r, c] in (2, 3):
                break
            if state[r, c] == 0:
                if first is None:
                    first = distance
                if distance - first > 32.:
                    break
                x, y = snapshot.world((r, c))
                result.add((int(math.floor(x / 16)), int(math.floor(y / 16))))
    return frozenset(result)


def coverage_curve(patches, workers):
    """V(n): greedy union of independently observable work, diminishing tails."""
    covered = set()
    remaining = list(patches)
    values = [0.]
    for _ in range(workers):
        if not remaining:
            values.append(values[-1])
            continue
        k = max(range(len(remaining)), key=lambda i: len(remaining[i] - covered))
        chosen = remaining.pop(k)
        gain = len(chosen - covered)
        values.append(values[-1] + gain)
        covered.update(chosen)
    return np.asarray(values, float)


class MarginalCoordinator(ExplorationCoordinator):
    """Opening allocation unchanged; subsequent staffing uses residual work."""
    def __init__(self, owner):
        super().__init__(owner)
        self.opening_done = False
        self.first_frontier = None
        self.tracking = {}
        self.preview = False
        self.model = None
        self.decisions = {}
        self.last_review = -10000
        self.proposal = None
        self.preferred = None
        self.timings = []

    def progressing(self, now):
        active = self.d.missions.active
        if active is None or active.task.kind != 'frontier':
            return False
        q = self.tracking.get(active.task.key)
        return q is not None and q['advance'] >= 8. and now - q['progress_at'] <= 24

    def observe(self, obs, now, angles):
        super().observe(obs, now, angles)
        if self.first_frontier is not None and not self.opening_done:
            old = self.d.missions.records.get(self.first_frontier)
            if old is None or old.status in ('succeeded', 'failed', 'cancelled', 'expired'):
                self.opening_done = True
                self.log('opening_execution_finished', now, key=self.first_frontier)
        peers = self.peer_claims(now)
        own = self.d.source_network.claims.get(f'exploration:{self.id}')
        if own is None or own.get('phase') != 'frontier':
            return
        for peer, row in peers.items():
            if (now - self.d.source_network.direct.get(peer, -9999) > 12
                    or now - row['created'] > 48 or row.get('phase') != 'frontier'
                    or row.get('state') != 'active' or row.get('target') is None
                    or own.get('state') != 'active' or own.get('target') is None):
                continue
            if math.dist(own['target'], row['target']) > 96.:
                continue
            # Only the lower ID adjudicates this pair. The loser still needs a
            # reachable alternative before a decision can become a task switch.
            if self.id < peer:
                key = f'{self.id}:{peer}'
                old = self.decisions.get(key)
                tasks = [own['task'], row['task']]
                if old is not None and old['tasks'] == tasks and now < old['expires']:
                    continue
                def stay(claim):
                    return float(claim.get('advance', 0.)) + .2 * float(claim.get('invested', 0.))
                winner = self.id if (stay(own), -self.id) >= (stay(row), -peer) else peer
                self.decisions[key] = dict(owners=[self.id, peer], tasks=tasks,
                    targets=[own['target'], row['target']], winner=winner,
                    loser=peer if winner == self.id else self.id,
                    created=int(now), expires=int(now + 96), values=[stay(own), stay(row)])
                self.log('overlap_proposal', now, peer=peer, winner=winner, tasks=tasks)

    def loser_decision(self, now):
        active = self.d.missions.active
        if active is None or active.task.kind != 'frontier' or not self.opening_done:
            return None
        decisions = list(self.decisions.values())
        for row in self.peer_claims(now).values():
            if now - self.d.source_network.direct.get(row['owner'], -9999) <= 12:
                decisions.extend(q for q in row.get('work_decisions', ())
                    if q.get('owners', [None])[0] == row['owner'])
        for q in sorted(decisions, key=lambda x: (x['created'], x['owners'])):
            if (q['loser'] != self.id or not q['created'] <= now < q['expires']
                    or active.task.key != q['tasks'][q['owners'].index(self.id)]):
                continue
            peer = q['winner']
            row = self.peer_claims(now).get(peer)
            if (row is not None and now - self.d.source_network.direct.get(peer, -9999) <= 12
                    and row.get('task') == q['tasks'][q['owners'].index(peer)]
                    and row.get('state') == 'active'):
                return q
        return None

    def build_work(self, planner, candidates, search, now):
        snapshot = planner.snapshot
        cells = list(candidates)
        paths = {c: reconstruct_path(search, c) for c in cells}
        degree = np.zeros_like(planner.walkable, dtype=np.uint8)
        degree[1:] += planner.walkable[:-1]
        degree[:-1] += planner.walkable[1:]
        degree[:, 1:] += planner.walkable[:, :-1]
        degree[:, :-1] += planner.walkable[:, 1:]
        narrow = planner.walkable & (degree <= 2)
        narrow_paths = {c: frozenset(q for q in path if narrow[q]) for c, path in paths.items()}
        # The original generator often supplies several standoffs for the same
        # Frontier sample. Count that work once, keeping every candidate score.
        by_anchor = {}
        for c in cells:
            anchor = candidates[c][1]
            if anchor not in by_anchor or candidates[c][0] > candidates[by_anchor[anchor]][0]:
                by_anchor[anchor] = c
        nodes = list(by_anchor.values())
        patches = [observation_patch(snapshot, c) for c in nodes]
        parents = list(range(len(nodes)))
        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i
        distances = np.zeros((len(nodes), len(nodes)))
        for i in range(len(nodes)):
            for j in range(i):
                d = known_distance(paths[nodes[i]], paths[nodes[j]], planner)
                distances[i, j] = distances[j, i] = d
                shared = (len(paths[nodes[i]]) + len(paths[nodes[j]]) - d / snapshot.resolution) / 2
                same_entry = shared / max(1, min(len(paths[nodes[i]]), len(paths[nodes[j]]))) > .65
                if d <= 192. and (overlap(patches[i], patches[j]) >= .2 or same_entry):
                    parents[root(i)] = root(j)
        groups = {}
        for i in range(len(nodes)):
            groups.setdefault(root(i), []).append(i)
        index = {c: nodes.index(by_anchor[candidates[c][1]]) for c in cells}
        occupants = []
        for peer, row in self.peer_claims(now).items():
            target = row.get('target')
            if (row.get('phase') != 'frontier' or row.get('state') not in ('active', 'paused')
                    or target is None or len(target) != 2):
                continue
            cell = snapshot.cell(target)
            if cell is None or search[0][cell] < 0:
                continue
            path = reconstruct_path(search, cell)
            k = min(range(len(nodes)), key=lambda i: known_distance(path, paths[nodes[i]], planner))
            distance = known_distance(path, paths[nodes[k]], planner)
            if distance > 128.:
                continue
            patch = observation_patch(snapshot, cell)
            weight = max(0., 1. - (now - row['created']) / self.FADE)
            weight *= 1. if row['state'] == 'active' else .25
            # Last measured progress modifies expected throughput, never a
            # claim's source timestamp or a disconnected peer's position.
            weight *= .6 + .4 * bool(row.get('recent_progress', False))
            occupants.append(dict(peer=peer, node=k, group=root(k), patch=patch, weight=weight,
                narrow=frozenset(q for q in path if narrow[q])))
        curves = {g: coverage_curve([patches[k] for k in ids], self.n + 1) for g, ids in groups.items()}
        return dict(cells=cells, nodes=nodes, index=index, paths=paths, patches=patches, search=search,
            groups=groups, group={i: root(i) for i in range(len(nodes))}, curves=curves,
            occupants=occupants, distances=distances, narrow_paths=narrow_paths)

    def rank(self, planner, candidates, search, position, now):
        if not candidates or self.opening is None:
            return candidates
        import time
        started = time.perf_counter()
        # Reuse the first version's exact opening geometry and soft directional
        # preference, but never change roles merely because birth+144 elapsed.
        old_since = self.role_since
        self.role_since = now
        before_events = len(self.rank_events)
        directional = super().rank(planner, candidates, search, position, now)
        self.role_since = old_since
        if self.preview:
            del self.rank_events[before_events:]
        model = self.build_work(planner, candidates, search, now)
        scores = {}
        marginal_values = {}
        for c in candidates:
            k = model['index'][c]
            group = model['group'][k]
            patch = model['patches'][k]
            occupants = [o for o in model['occupants'] if o['group'] == group]
            n = sum(o['weight'] for o in occupants)
            curve = model['curves'][group]
            lower = min(self.n, int(n))
            upper = min(self.n, lower + 1)
            gains = np.diff(curve)
            marginal = (1 - (n - lower)) * gains[lower] + (n - lower) * gains[upper]
            residual = sum(math.prod(1 - o['weight'] for o in occupants if token in o['patch']) for token in patch)
            cost = float(search[0][c]) * planner.snapshot.resolution
            rate = (.5 * marginal + .5 * residual) * 256. / (48. + cost / 2.5)
            redundant = sum(o['weight'] * overlap(patch, o['patch']) for o in occupants)
            corridor = sum(o['weight'] * len(model['narrow_paths'][c] & o['narrow'])
                / max(1, len(model['narrow_paths'][c])) for o in model['occupants'])
            bonus = min(320., 1.5 * rate) - 150. * redundant - 40. * corridor
            direction = directional[c][0] - candidates[c][0]
            scores[c] = (float(candidates[c][0] + (1. if not self.opening_done else .35) * direction
                + (.25 if not self.opening_done else 1.) * bonus), candidates[c][1])
            marginal_values[c] = dict(group=int(group), workers=float(n), marginal=float(marginal),
                residual=float(residual), rate=float(rate), duplicate=float(redundant),
                shared_narrow_route=float(corridor), cost=cost)
        if self.preferred is not None and not self.preview:
            matches = [c for c in scores if math.dist(planner.snapshot.world(c), self.preferred) < planner.snapshot.resolution]
            if matches:
                chosen = max(matches, key=lambda c: scores[c][0])
                scores[chosen] = (max(v[0] for v in scores.values()) + 1., scores[chosen][1])
            self.preferred = None
        chosen = max(scores, key=lambda c: (scores[c][0], -c[0], -c[1]))
        model.update(scores=scores, values=marginal_values, chosen=chosen)
        self.model = model
        if not self.preview:
            row = self.rank_events[-1]
            original = max(candidates, key=lambda c: (candidates[c][0], -c[0], -c[1]))
            row.update(selected=planner.snapshot.world(chosen), changed=chosen != original,
                selected_cost=marginal_values[chosen]['cost'],
                selected_direction=NAMES[int(sectors(np.asarray(planner.snapshot.world(chosen)), self.opening['origin']))],
                clusters=[dict(local_id=int(g), tasks=len(ids), V=curve.tolist())
                    for (g, ids), curve in zip(model['groups'].items(), model['curves'].values())],
                selected_work=marginal_values[chosen], opening_execution=not self.opening_done)
        self.timings.append(time.perf_counter() - started)
        return scores

    def publish(self, now):
        active = self.d.missions.active
        if active is not None and active.task.kind == 'frontier':
            if self.first_frontier is None:
                self.first_frontier = active.task.key
            context = getattr(self.d.motion, 'context', None)
            remaining = None if context is None else context.get('remaining')
            if remaining is not None and math.isfinite(remaining):
                q = self.tracking.setdefault(active.task.key, dict(initial=remaining, best=remaining,
                    progress_at=now, advance=0., samples=deque(maxlen=24)))
                q['samples'].append((now, remaining))
                if remaining < q['best'] - 8.:
                    q['best'] = remaining
                    q['advance'] = max(0., q['initial'] - remaining)
                    q['progress_at'] = now
        previous = self.last_publish
        super().publish(now)
        if previous == self.last_publish:
            return
        key = f'exploration:{self.id}'
        claim = self.d.source_network.claims[key]
        q = self.tracking.get(claim['task'], {})
        claim.update(task_created=None if active is None else int(active.task.created),
            task_version=claim['task'], advance=float(q.get('advance', 0.)),
            invested=0. if active is None else float(active.active_steps) * 2.5,
            recent_progress=self.progressing(now),
            work_decisions=[v for v in self.decisions.values() if now < v['expires']])
        # Roles describe accepted task changes, never reset an executing path.
        if (self.opening_done and active is not None and active.task.kind == 'frontier'
                and claim['task'] != getattr(self, 'role_task', None)):
            self.role_task = claim['task']
            role = int(sectors(np.asarray(active.task.target), self.opening['origin']))
            if role != self.role:
                old = self.role
                self.role = role
                self.role_since = now
                claim['role'] = role
                self.log('direction_changed', now, old=NAMES[old], new=NAMES[role], reason='accepted_frontier')
