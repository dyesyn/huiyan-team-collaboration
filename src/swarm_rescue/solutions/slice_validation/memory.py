"""Small measured-position history for an isolated revisit experiment."""
from collections import deque
import numpy as np


class VisitMemory:
    def __init__(self, minimum_age=180, radius=24., horizon=1000):
        self.minimum_age = minimum_age
        self.radius = radius
        self.horizon = horizon
        self.samples = deque()

    def update(self, now, position):
        while self.samples and self.samples[0][0] < now - self.horizon:
            self.samples.popleft()
        older = [point for stamp, point in self.samples if now - stamp >= self.minimum_age]
        revisited = bool(older and np.min(np.linalg.norm(np.asarray(older) - position, axis=1)) <= self.radius)
        self.samples.append((now, np.asarray(position).copy()))
        return revisited
