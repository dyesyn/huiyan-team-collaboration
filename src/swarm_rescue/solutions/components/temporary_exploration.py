"""Disposable planning view of pending F1 scans. Never a fact-map writer.

No odds are accumulated. At most nine timestamped keyframes are reprojected
from the CURRENT causal pose history, and disappear when F1 absorbs them.
Confirmed WALL/NON_WALL_OBSTACLE are never cleared by this view. Existing
real-time Motion sensing remains authoritative for obstacle avoidance.
"""
from collections import Counter
import math
import numpy as np
from swarm_rescue.solutions.experiment_mapping import ExplorationMap


class PlanningView:
    def __init__(self, grid, state):
        self.grid = grid
        self.state = state
        self.known_count = int(np.count_nonzero(state))

    def __getattr__(self, name):
        return getattr(self.grid, name)


class _Parameters:
    def __init__(self, p, margin):
        self.base = p
        self.ray_free_margin = margin

    def __getattr__(self, name):
        return getattr(self.base, name)


class _Projection:
    def __init__(self, grid, margin):
        self.grid = grid
        self.p = _Parameters(grid.p, margin)
        self.samples = grid.samples[grid.samples <= 240.]
        self.free = self.wall = np.empty(0, dtype=int)

    def __getattr__(self, name):
        return getattr(self.grid, name)

    def _apply(self, flat, values, *args, **kw):
        self.free = flat[values == 1]
        self.wall = flat[values == 2]
        return 0


class TemporaryExploration:
    PERIOD = 6
    KEYFRAME_PERIOD = 12
    MAX_KEYFRAMES = 9

    def __init__(self):
        self.last_step = -10000
        self.view = None
        self.last = {}
        self.counts = Counter()
        self.selected_stamps = ()

    def refresh(self, grid, now):
        if now-self.last_step < self.PERIOD and self.view is not None:
            return self.view
        self.last_step = now
        pending = sorted(grid.pose_pending)
        selected = []
        for stamp in reversed(pending):
            if not selected or selected[-1]-stamp >= self.KEYFRAME_PERIOD:
                selected.append(stamp)
            if len(selected) >= self.MAX_KEYFRAMES:
                break
        state = grid.state.copy()
        free = np.zeros(state.size, bool)
        wall = free.copy()
        # At smoothing ticks use the new RTS reference for ALL keyframes.
        # Between ticks, history provides causal filtered poses for new scans.
        history = {q['step']:q for q in grid.pose_filter.history}
        for stamp in selected:
            packet = grid.pose_pending[stamp]
            record = grid.pose_filter.latest.get(stamp)
            if record is None:
                q = history.get(stamp)
                if q is None:
                    continue
                ix = [0,1,4]
                record = q['filtered'][ix], q['cov'][np.ix_(ix,ix)]
            pose, cov = record
            sigma = math.sqrt(max(0., float(np.linalg.eigvalsh(cov[:2,:2]).max())))
            collector = _Projection(grid, max(grid.p.ray_free_margin, 12.+2.*sigma))
            lidar, angles, semantic, source, bombs = packet
            ExplorationMap.observe(collector,pose[:2],float(pose[2]),lidar,angles,
                                   semantic,stamp,source,bombs)
            free[collector.free] = True
            wall[collector.wall] = True
        flat = state.ravel()
        add = free & ~wall & (flat == 0)
        flat[add] = 1
        # Temporary endpoints block navigation, never clear stable obstacles.
        flat[wall & ((flat == 0) | (flat == 1))] = 2
        state[grid.nonwall.mask] = 3
        self.selected_stamps = tuple(selected)
        self.view = PlanningView(grid,state)
        self.last = dict(step=now,selected_scans=len(selected),
                         latest_scan_age=now-max(selected) if selected else None,
                         free_additions=int(add.sum()),temporary_walls=int(wall.sum()),
                         pending=len(pending),oldest_pending=min(pending,default=now))
        self.counts['refreshes'] += 1
        self.counts['projected_keyframes'] += len(selected)
        self.counts['view_changed_cells'] += int(np.count_nonzero(state != grid.state))
        return self.view


class TemporaryMapInput:
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.temporary = TemporaryExploration()

    def exploration_view(self,now):
        return self.temporary.refresh(self,now)


class FrontierViewAdapter:
    def __init__(self, original):
        object.__setattr__(self,'original',original)

    def __getattr__(self,name):
        return getattr(self.original,name)

    def update(self,manager,grid,obs,now,peers,heading):
        return self.original.update(manager,grid.exploration_view(now),obs,now,peers,heading)


class RouterViewAdapter:
    def __init__(self, original):
        self.original = original

    def __getattr__(self,name):
        return getattr(self.original,name)

    def command(self,task,frontier,obs,grid,radio,now,heading,hold=False):
        return self.original.command(task,frontier,obs,grid.exploration_view(now),
                                     radio,now,heading,hold)
