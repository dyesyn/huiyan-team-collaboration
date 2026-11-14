"""Placement-only station visibility from the existing semantic grid.

Port of the prior StationGate's complete grid-ray definition. Every queried
cell tests actual observed station boundary cells; no sparse angular spokes,
fixed radius, flood through corners or ground-truth geometry is used.
"""
from collections import Counter
import time
import cv2
import numpy as np


class StationVisibility:
    def __init__(self, grid):
        self.grid = grid
        self.state = None
        self.station = None
        self.passable = None
        self.origins = np.empty((0, 2), int)
        self.cache = {}
        self.counts = Counter()
        self.seconds = 0.
        self.last = {}

    def refresh(self):
        state = self.grid.state
        # The host's state3 currently comes from DISPOSAL_CENTER semantic
        # returns, including received source-preserving semantic corrections.
        station = self.grid.nonwall.mask
        if (self.state is not None and np.array_equal(state, self.state)
                and np.array_equal(station, self.station)):
            return
        self.state = state.copy()
        self.station = station.copy()
        self.cache.clear()
        edge = station & ~cv2.erode(station.astype(np.uint8), np.ones((3,3), np.uint8)).astype(bool)
        self.passable = (state == 1) | station
        self.passable[state == 2] = False
        self.origins = np.argwhere(edge & self.passable)
        self.counts['refreshes'] += 1

    def clear(self, origins, target):
        if not len(origins): return False
        delta = np.asarray(target) - origins
        steps = max(1, int(2*np.abs(delta).max()))
        t = np.linspace(0., 1., steps+1)
        cells = np.floor(origins[:,None,:] + .5 + delta[:,None,:]*t[None,:,None]).astype(int)
        rr,cc = cells[:,:,0],cells[:,:,1]
        good = self.passable[rr,cc].all(axis=1)
        diagonal = (rr[:,1:] != rr[:,:-1]) & (cc[:,1:] != cc[:,:-1])
        sides = self.passable[rr[:,:-1],cc[:,1:]] & self.passable[rr[:,1:],cc[:,:-1]]
        good &= (~diagonal | sides).all(axis=1)
        return bool(good.any())

    def forbidden_cell(self, cell):
        r,c = cell
        if not (0 <= r < self.state.shape[0] and 0 <= c < self.state.shape[1]): return False
        if self.station[r,c]: return True
        if not self.passable[r,c] or not len(self.origins): return False
        if cell not in self.cache:
            nearest = int(np.argmin(np.sum((self.origins - [r,c])**2, axis=1)))
            self.cache[cell] = (self.clear(self.origins[nearest:nearest+1], cell)
                                or self.clear(self.origins, cell))
        else:
            self.counts['cached_queries'] += 1
        return self.cache[cell]

    def forbidden(self, point):
        if point is None or np.shape(point) != (2,) or not np.isfinite(point).all(): return False
        started = time.perf_counter()
        self.refresh()
        rr,cc,valid = self.grid.indices(*point)
        result = bool(valid) and self.forbidden_cell((int(rr),int(cc)))
        self.seconds += time.perf_counter() - started
        self.counts['queries'] += 1
        self.counts['forbidden' if result else 'not_certified_visible'] += 1
        self.last = dict(forbidden=result, station_cells=int(self.station.sum()), origins=len(self.origins))
        return result
