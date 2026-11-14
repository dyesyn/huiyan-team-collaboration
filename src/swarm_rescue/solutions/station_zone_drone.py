"""Reusable basic station-visibility veto and its strict-boundary baseline."""
from collections import Counter, deque
import numpy as np
from swarm_rescue.solutions.boundary_reactive_drone import BoundaryReactiveDrone
from swarm_rescue.solutions.components.station_visibility import StationVisibility
from swarm_rescue.solutions.components.mission_manager import TERMINAL


class StationZoneMixin:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.station_gate = StationVisibility(self.grid)
        self.station_counts = Counter()
        self.station_events = deque(maxlen=1024)
        original = self.wall_value.final
        self._station_raw_value = original

        def allowed_value(grid, obs, events, now, position=None):
            gain = original(grid, obs, events, now, position)
            point = obs.position if position is None else self._release_proxy(position, obs.position)
            if self.station_gate.forbidden(point):
                # Occupancy, confirmed wall mass and source evidence stay
                # unchanged. A forbidden site simply has no eligible utility.
                gain = dict(gain, remaining=0., site_forbidden=True)
                self.station_counts['ineligible_site_queries'] += 1
            return gain
        self.wall_value.final = allowed_value

    def _release_proxy(self, target, position):
        if position is None: return target
        rr,cc,valid = self.grid.indices(*target)
        # Contact goals lie 5px inside a measured wall. Test the executor's
        # expected 16px centre standoff instead of certifying that WALL cell
        # as an allowed placement. Actual pulse position is always rechecked.
        if bool(valid) and self.grid.state[int(rr),int(cc)] == 2:
            delta = np.asarray(target) - position
            distance = float(np.linalg.norm(delta))
            if distance > 16.: return np.asarray(target) - delta/distance*16.
        return target

    def _placement_task_impl(self, obs, now):
        record = self.missions.records.get(self.local_key)
        if (record is not None and record.status not in TERMINAL
                and self.station_gate.forbidden(self._release_proxy(record.task.target, obs.position))):
            self._close_local(now, 'station_visibility_veto')
            self.intents.finish('cancelled', now)
            self.station_counts['cancelled_task'] += 1
            self.station_events.append(dict(step=now,event='cancelled_task',target=record.task.target))
        return super()._placement_task_impl(obs, now)

    def _choose_bomb_site(self, obs, now):
        if self.station_gate.forbidden(obs.position):
            self.station_counts['release_veto'] += 1
            return False
        accepted = super()._choose_bomb_site(obs, now)
        if accepted:
            self.station_counts['allowed_release'] += 1
            self.station_events.append(dict(step=now,event='allowed_release',position=obs.position.tolist(),
                                            certificate=dict(self.station_gate.last)))
        return accepted

    def diagnostics(self):
        result = super().diagnostics()
        result['station_visibility'] = dict(counts=dict(self.station_counts),
            queries=dict(self.station_gate.counts),cpu_seconds=self.station_gate.seconds,
            events=list(self.station_events),last=self.station_gate.last,
            placement_only=True,unknown_stops_visibility=True)
        return result


class StationZoneDrone(StationZoneMixin, BoundaryReactiveDrone):
    """Preserve the original strict-boundary station-zone comparison entry."""
    pass
