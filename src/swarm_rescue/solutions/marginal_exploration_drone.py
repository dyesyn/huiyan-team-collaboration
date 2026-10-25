"""Opt-in R2 staffing; unchanged MPC, producers, maps, transport and submission."""
import copy
import numpy as np

from swarm_rescue.solutions.components.marginal_exploration import (
    MarginalCoordinator, observation_patch, overlap, known_distance,
)
from swarm_rescue.solutions.release_parameters import RELEASE_PARAMETERS


def with_marginal_exploration(base, enabled=True):
    if not enabled:
        return base

    class MarginalDrone(base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.exploration_coordination = coordinator = MarginalCoordinator(self)
            old = self.planner

            class ExecutionPlanner(type(old)):
                def _rank_candidates(planner, candidates, search, position, heading, now):
                    ranked = super()._rank_candidates(candidates, search, position, heading, now)
                    return coordinator.rank(planner, ranked, search, position, now)

                def _clear(planner, reason, now, failed=False):
                    if reason == 'map_reconsidered' and coordinator.progressing(now):
                        # Goal validity, route blockage, MPC failure and genuine
                        # no-progress still use the original clear/finish flow.
                        if now - coordinator.last_review >= 48:
                            coordinator.proposal = dict(step=now, reason=reason)
                        coordinator.counts['progressing_route_retained'] += 1
                        return
                    return super()._clear(reason, now, failed)

                def update(planner, grid, obs, now, peers=(), heading=None):
                    waypoint = super().update(grid, obs, now, peers, heading)
                    decision = coordinator.loser_decision(now)
                    review = coordinator.proposal
                    if (not planner.path or obs.position is None or coordinator.preview
                            or now - coordinator.last_review < 48
                            or (decision is None and review is None)):
                        return waypoint
                    coordinator.last_review = now
                    coordinator.proposal = None
                    # A bounded native Frontier search registers proposals. It
                    # never borrows/reset the live path or MPC recovery state.
                    scratch = copy.copy(planner)
                    scratch.counts = planner.counts.copy()
                    scratch.failed = planner.failed.copy()
                    scratch.goal, scratch.anchor, scratch.path = None, None, ()
                    scratch.world_path = np.empty((0, 2))
                    coordinator.preview = True
                    try:
                        scratch._select(np.asarray(obs.position), peers, heading, now)
                    finally:
                        coordinator.preview = False
                    model = coordinator.model
                    if scratch.goal is None or model is None:
                        return waypoint
                    coordinator.log('candidate_registered', now,
                        target=scratch.snapshot.world(scratch.goal), executing=self.frontiers.key,
                        reason='received_overlap' if decision else 'map_discovery')
                    if decision is None:
                        return waypoint
                    target = decision['targets'][decision['owners'].index(decision['winner'])]
                    cell = planner.snapshot.cell(target)
                    # Reconstruct the winner target in OUR known-free topology.
                    # Its local cluster number is never a matching criterion.
                    from swarm_rescue.solutions.components.frontier_planner import reconstruct_path
                    if cell is None or model['search'][0][cell] < 0:
                        return waypoint
                    peer_path = reconstruct_path(model['search'], cell)
                    live_path = reconstruct_path(model['search'], planner.goal)
                    if known_distance(live_path, peer_path, planner) > 192.:
                        coordinator.counts['separate_entries_retained'] += 1
                        return waypoint
                    peer_patch = observation_patch(planner.snapshot, cell) if cell is not None else frozenset()
                    alternatives = []
                    for c in model['cells']:
                        k = model['index'][c]
                        patch = model['patches'][k]
                        if overlap(patch, peer_patch) >= .35:
                            continue
                        # Both endpoints must have a sufficiently different
                        # known-free route; Euclidean separation alone is weak.
                        if known_distance(model['paths'][c], peer_path, planner) < 128.:
                            continue
                        path = model['paths'][c]
                        if len(path) < 2:
                            continue
                        alternatives.append(c)
                    coordinator.counts['overlap_topology_checks'] += 1
                    current_patch = observation_patch(planner.snapshot, planner.goal)
                    if overlap(current_patch, peer_patch) < .55:
                        coordinator.counts['independent_tasks_retained'] += 1
                        return waypoint
                    if not alternatives:
                        coordinator.counts['no_alternative_fallback'] += 1
                        return waypoint
                    chosen = max(alternatives, key=lambda c: (model['scores'][c][0], -c[0], -c[1]))
                    cost = model['values'][chosen]['cost']
                    active = self.missions.active
                    if active is None or active.task.kind != 'frontier':
                        return waypoint
                    # Do not discard deep progress for a weak distant option.
                    remaining = coordinator.tracking.get(active.task.key, {}).get('best', active.task.cost)
                    if cost > max(96., remaining) + 256.:
                        coordinator.counts['switch_cost_retained'] += 1
                        return waypoint
                    new_target = planner.snapshot.world(chosen)
                    coordinator.preferred = new_target
                    coordinator.log('overlap_yield', now, key=active.task.key,
                        winner=decision['winner'], target=new_target, cost=cost,
                        previous=active.task.target, decision_created=decision['created'])
                    self.missions.finish(active.task.key, now, 'cancelled', 'overlap_reassigned')
                    planner._clear('overlap_reassigned', now)
                    planner.next_search = now
                    planner._select(np.asarray(obs.position), peers, heading, now)
                    # The original source owns the new revision; obtain its
                    # waypoint now so the router never receives a route gap.
                    return super().update(grid, obs, now, peers, heading)

            self.planner = ExecutionPlanner(int(self.identifier), self.wall_value,
                self.PLANNER_PARAMETERS, self._direction_preference)
            self.planner.review = self.wall_review
            self.planner.regional = self.regional
            for key in RELEASE_PARAMETERS.values()['planner']:
                setattr(self.planner, key, getattr(old, key))
            self.frontiers.planner = self.planner
            router = self.router

            class CheckedRouter(type(router)):
                def command(adapter, task, frontier, obs, grid, radio, now, heading, hold=False):
                    if (task is not None and task.kind == 'frontier' and not hold
                            and task.key == frontier.key and frontier.planner.path
                            and frontier.waypoint is None and obs.position is not None
                            and obs.heading is not None):
                        # A producer may finish placement between Frontier's
                        # suspension check and mission selection. Resume its
                        # still-valid native route before rejecting the task.
                        frontier.waypoint = frontier.planner.update(grid, obs, now, radio.positions(now), heading)
                    if (task is not None and task.kind == 'frontier' and not hold
                            and obs.position is not None and obs.heading is not None
                            and (task.key != frontier.key or not frontier.planner.path or frontier.waypoint is None
                                 or tuple(frontier.planner.snapshot.world(frontier.planner.goal)) != task.target)):
                        self.missions.finish(task.key, now, 'failed', 'frontier_route_unavailable')
                        coordinator.log('invalid_route_consumed', now, key=task.key,
                            planner_status=frontier.planner.status)
                        return None, None
                    return super().command(task, frontier, obs, grid, radio, now, heading, hold)

            self.router = CheckedRouter.__new__(CheckedRouter)
            self.router.__dict__.update(router.__dict__)

        def _motion_command(self, obs, now, angles, sites):
            self.exploration_coordination.observe(obs, now, angles)
            command = super()._motion_command(obs, now, angles, sites)
            self.exploration_coordination.publish(now)
            return command

    MarginalDrone.__name__ = 'Marginal' + base.__name__
    return MarginalDrone
