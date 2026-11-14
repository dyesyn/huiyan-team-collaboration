"""Known-FREE release repair without changing the completion credibility model."""
import numpy as np
from swarm_rescue.solutions.task_consistent_drone import TaskConsistentDrone


class FreeSiteTaskDrone(TaskConsistentDrone):
    def _site_allowed(self, point, now):
        if point is None or np.shape(point) != (2,) or not np.isfinite(point).all():return False
        rr, cc, valid = self.grid.indices(*point)
        if not bool(valid) or self.grid.state[int(rr), int(cc)] != 1:return False
        return super()._site_allowed(point, now)

    def _choose_bomb_site(self, obs, now):
        if not self._site_allowed(obs.position, now):
            self.consistency_counts['uncertified_actual_release_blocked'] += 1
            return False
        return super()._choose_bomb_site(obs, now)

    def diagnostics(self):
        result = super().diagnostics()
        result['version'] = 'station-free-site-task-consistency-v3'
        return result
