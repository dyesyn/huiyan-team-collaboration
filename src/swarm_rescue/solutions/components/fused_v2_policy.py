"""Small v2 policies: absolute submission eligibility and resource settlement."""
from collections import deque
import math

import numpy as np

from swarm_rescue.solutions.components.mission_handoff import MeteredTeamRadio, InformationTasks


class QualifiedSubmission:
    minimum_ratio = .60

    def __init__(self, identifier, team_size, width, height, resolution):
        self.identifier, self.team_size = identifier, max(1, team_size)
        self.total = math.ceil(width/resolution)*math.ceil(height/resolution)
        self.hard_since = None

    def decide(self, now, known, peers=(), requested=False, hard=False, urgent=False):
        """A common physical-step slot excludes simultaneous competing views.

        No all-member knowledge is assumed. Normal submission requires an
        absolute floor and being within 2% of the freshest local contenders.
        A hard deadline gives one cycle to eligible maps, then any surviving
        slot can submit. Urgent wall expiry prioritizes termination.
        """
        if hard and self.hard_since is None:
            self.hard_since = now
        if urgent:
            return 'urgent walltime fallback'
        if (now//2) % self.team_size != self.identifier:
            return None
        eligible = known >= self.minimum_ratio*self.total
        best = max([known]+[r[4] for r in peers if r[4] >= self.minimum_ratio*self.total])
        competitive = known+.02*self.total >= best
        if hard and now-self.hard_since >= 2*self.team_size:
            return 'ordered deadline fallback'
        if (requested or hard) and eligible and competitive:
            return 'qualified ordered submission'
        return None


class ResourceRadio(MeteredTeamRadio):
    """Normal TeamRadio continuously runs; critical stock just prioritizes it."""
    resource_critical = False

    def __init__(self, *args):
        super().__init__(*args)
        self.was_critical = False
        self.critical_prepares = 0

    def prepare(self, now, position, inventory, active=True, force=False, **kwargs):
        if self.resource_critical and active:
            if not self.was_critical and self.grid.known_count:
                # One latest snapshot subsumes the source's older observations.
                # Keep forwarding other sources; own undelivered chunks go first.
                self._originate(now)
            self.pending = deque(sorted(self.pending, key=lambda key: key[0] != self.identifier))
            self.critical_prepares += 1
        self.was_critical = self.resource_critical
        return super().prepare(now, position, inventory, active=active, force=force, **kwargs)


class ResourceInformationTasks(InformationTasks):
    resource_critical = False

    def propose(self, *args, **kwargs):
        if not self.resource_critical:
            return super().propose(*args, **kwargs)


def physical_release_margin(obs, sites):
    """Health-free measured physical margins; official deployer still decides."""
    if any(getattr(obs, name) is None for name in ('position', 'heading', 'velocity', 'lidar')):
        return False
    if not (np.isfinite(obs.position).all() and np.isfinite(obs.velocity).all()
            and math.isfinite(obs.heading)):
        return False
    valid = np.isfinite(obs.lidar) & (obs.lidar > 0)
    return bool(len(valid) and valid.sum() >= .6*len(valid)
                and np.min(obs.lidar[valid]) >= 18.
                and np.linalg.norm(obs.velocity) <= 3.5
                and all(math.dist(obs.position, p) >= 36. for p in sites))
