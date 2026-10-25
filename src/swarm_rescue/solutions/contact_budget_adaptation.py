"""Opt-in restoration of the native opportunity gate at wall-contact release.

ContactBudget's target producer, measured contact stop, intent ledger, marginal
wall accounting and pulse/inventory executor remain the only placement system.
The optional audit only records calls already made by that system.
"""
import math
from collections import Counter


def with_contact_budget_adaptation(base, enabled=True):
    if not enabled:
        return base

    class BudgetAdaptedDrone(base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.budget_adaptation_events = []
            self.budget_adaptation_counts = Counter()
            self.budget_search_audit = []
            self._budget_probe = None
            original = self.wall_value.final

            def observed_final(grid, obs, events, now, position=None):
                gain = original(grid, obs, events, now, position)
                audit = self._budget_probe
                if audit is not None:
                    if position is None:
                        audit['current'] = dict(gain)
                    else:
                        audit['queries'] += 1
                        if gain['remaining'] > audit['best_gain']:
                            audit['best_gain'] = float(gain['remaining'])
                            audit['best_target'] = list(map(float, position))
                return gain

            self.wall_value.final = observed_final

        def _placement_task_impl(self, obs, now):
            audit = dict(step=int(now), queries=0, best_gain=0., best_target=None)
            self._budget_probe = audit
            before = self.direct_counts['surface_candidates']
            try:
                tasks = super()._placement_task_impl(obs, now)
            finally:
                self._budget_probe = None
            if self.carried_bombs_count() > 0 and self.last_portfolio == now:
                active = self.missions.active
                audit.update(stock=int(self.carried_bombs_count()),
                    position=None if obs.position is None else list(map(float, obs.position)),
                    threshold=dict(self.opportunity.last),
                    candidates=int(self.direct_counts['surface_candidates'] - before),
                    offered=[q.key for q in tasks],
                    active=None if active is None else active.task.key,
                    local_attempts=int(self.local_attempts), local_spent=float(self.local_spent),
                    remaining_budget=float(self.remaining_budget),
                    oldest_pending_scan=min(getattr(self.grid, 'pose_pending', {}), default=None))
                self.budget_search_audit.append(audit)
            return tasks

        def _choose_bomb_site(self, obs, now):
            record = self.direct_record()
            if record is None:
                return super()._choose_bomb_site(obs, now)
            info = self.direct_targets[record.task.key]
            if info.get('contact_step') is None or obs.position is None:
                return super()._choose_bomb_site(obs, now)

            events = tuple(self.radio.bombs.values())
            gain = self.wall_value.final(self.grid, obs, events, now)
            stock = self.carried_bombs_count()
            remaining = self.remaining_budget
            if self.resource_critical:
                remaining = min(remaining, 50 * stock)
            # The original contact predicate owns physical stopping. Restore
            # the existing economic/history/stock gate, without reintroducing
            # the ordinary LiDAR18 retreat veto at a certified contact stop.
            previous = self.opportunity.settle_at_target
            self.opportunity.settle_at_target = True
            try:
                candidate = self.opportunity.decide(now, stock, remaining,
                    self.wall_value.scale, gain['remaining'], gain['remaining'], True)
            finally:
                self.opportunity.settle_at_target = previous
            timing = dict(self.opportunity.last)
            accepted = False
            if candidate:
                # Original evidence refutation, received-bomb/intent discounts,
                # declaration/broadcast readiness and actual release still run.
                accepted = super()._choose_bomb_site(obs, now)
            elif timing['reason'] == 'wait':
                # Do not spend the entire contact timeout pressing a wall whose
                # now-known marginal return no longer justifies this inventory.
                self._close_local(now, 'contact_budget_retain')
                self.intents.finish('cancelled', now)
                self.budget_adaptation_counts['retained_stock'] += 1
            self.budget_adaptation_counts['contact_budget_checks'] += 1
            self.budget_adaptation_counts['native_budget_accepted'] += int(candidate)
            self.budget_adaptation_counts['release_requests'] += int(accepted)
            self.budget_adaptation_events.append(dict(step=int(now), key=record.task.key,
                target=list(record.task.target), position=list(map(float, obs.position)),
                distance=math.dist(obs.position, record.task.target),
                selection_gain=info['predicted'], selection_threshold=float(info['threshold']),
                gain=gain, timing=timing, accepted=bool(accepted),
                release_reason=self.opportunity.last.get('reason'),
                known_bombs=[list(e) for e in events],
                received_intents=[list(r) for r in self.intents.records.values()]))
            return accepted

    BudgetAdaptedDrone.__name__ = 'BudgetAdapted' + base.__name__
    return BudgetAdaptedDrone
