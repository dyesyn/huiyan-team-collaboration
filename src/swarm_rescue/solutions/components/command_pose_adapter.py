"""Add command-driven pose smoothing to an existing mapper/controller.

Composition preserves the supplied mapper's TLS, scan-matching, inverse model,
four-state merge and controller's placement/submission policies. No teammate
implementation or engine state is imported here. The host supplies its class.
"""
from collections import Counter
import math
import time
import numpy as np

from swarm_rescue.solutions.components.command_pose import CommandPoseFilter


class CommandObservationInput:
    """Bounded raw-scan buffer before the host's own observe pipeline."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.pose_filter=CommandPoseFilter()
        self.pose_pending={}
        self.pose_input_counts=Counter()

    def advance_command_pose(self,now,gps,heading,previous_command,lidar):
        self._commit_pose_scans(self.pose_filter.step(now,gps,heading,previous_command,lidar))

    def observe(self,position,heading,lidar,angles,semantic,now,source,known_bombs=()):
        if (position is None or heading is None or lidar is None or angles is None
                or np.shape(position)!=(2,) or not np.isfinite(position).all()
                or not math.isfinite(heading)):
            self.pose_input_counts['invalid_scan_skipped']+=1
            return 0
        self.pose_pending[int(now)]=(np.asarray(lidar).copy(),np.asarray(angles).copy(),
                                   tuple(semantic or ()),int(source),tuple(known_bombs))
        self.pose_input_counts['buffered_scans']+=1
        return 0

    def _commit_pose_scans(self,records):
        for stamp,pose,cov in records:
            q=self.pose_pending.pop(stamp,None)
            if q is None:
                continue
            lidar,angles,semantic,source,bombs=q
            self.pose_covariance=cov
            super().observe(pose[:2],float(pose[2]),lidar,angles,semantic,stamp,source,bombs)
            self.pose_input_counts['committed_scans']+=1

    def flush_command_pose(self,now):
        self._commit_pose_scans(self.pose_filter.smooth(now,flush=True))


class CommandPoseControl:
    """Only intercept sensor input and final pending evidence intake."""
    def control(self):
        start=time.perf_counter()
        if not self.removed and self.grid is not None:
            self.grid.advance_command_pose(int(self.elapsed_timestep),self.measured_gps_position(),
                self.measured_compass_angle(),getattr(self,'_pose_previous_command',None),
                self.lidar_values())
        self._command_pose_seconds=getattr(self,'_command_pose_seconds',0.)+time.perf_counter()-start
        result=super().control()
        self._pose_previous_command=result.copy()
        return result

    def _build_submission_grid(self):
        self.grid.flush_command_pose(int(self.elapsed_timestep))
        return super()._build_submission_grid()

    def diagnostics(self):
        result=super().diagnostics()
        result['command_pose_adapter']=dict(pose_seconds=getattr(self,'_command_pose_seconds',0.),
            lag=self.grid.pose_filter.lag,counts=dict(self.grid.pose_filter.counts),
            input_counts=dict(self.grid.pose_input_counts),pending=len(self.grid.pose_pending))
        return result


def with_command_pose(base_drone):
    """Return an independent candidate; never mutate the supplied classes."""
    base_map=base_drone.MAP_CLASS
    class CommandFilteredMap(CommandObservationInput,base_map):
        pass
    class CommandFilteredDrone(CommandPoseControl,base_drone):
        MAP_CLASS=CommandFilteredMap
    CommandFilteredMap.__name__='Command'+base_map.__name__
    CommandFilteredDrone.__name__='Command'+base_drone.__name__
    return CommandFilteredDrone
