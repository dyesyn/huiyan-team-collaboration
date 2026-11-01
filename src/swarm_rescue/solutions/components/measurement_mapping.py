"""Causal measurement pose and independent local evidence; native wire format."""
import math
import numpy as np
from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping
from swarm_rescue.solutions.components.measurement_pose import OdometryPoseFilter
from swarm_rescue.solutions.components.radar_frontend import local_lines

class PoseMap(ProbabilityMapping):
    DENOISE=False
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.observer=OdometryPoseFilter();self.pose_step=-1
        original=self.nonwall.update
        def nonwall(position,heading,semantic,now):
            position,heading=self.corrected(position,heading,now)
            return original(position,heading,semantic,now)
        self.nonwall.update=nonwall

    def measure(self,now,gps,heading,odometry,previous_command):
        self.observer.odometry=odometry
        self.observer.step(now,gps,heading,previous_command)
        self.pose_step=now

    def corrected(self,position,heading,now):
        if (now==self.pose_step and self.observer.x is not None and position is not None
                and heading is not None and np.isfinite(position).all() and math.isfinite(heading)):
            return self.observer.x[:2].copy(),float(self.observer.x[4])
        return position,heading

    def observe(self,position,heading,lidar,angles,semantic,now,source,known_bombs=()):
        position,heading=self.corrected(position,heading,now)
        if self.DENOISE and lidar is not None:lidar=local_lines(lidar,angles,self.p.lidar_range-self.p.no_hit_margin).ranges
        return super().observe(position,heading,lidar,angles,semantic,now,source,known_bombs)

class PoseDenoise(PoseMap):DENOISE=True

class PreserveEvidence:
    def _apply(self,flat,values,stamps,sources,now,local=False,semantic=None):
        if local:return super()._apply(flat,values,stamps,sources,now,local=local,semantic=semantic)
        flat=np.asarray(flat,dtype=int);odds=self.log_odds.ravel()[flat].copy()
        proof=self.semantic_stamp.ravel()[flat].copy()
        gained=super()._apply(flat,values,stamps,sources,now,local=local,semantic=semantic)
        keep=proof==self.semantic_stamp.ravel()[flat]
        self.log_odds.ravel()[flat[keep]]=odds[keep]
        return gained

class PosePreserve(PreserveEvidence,PoseDenoise):pass
class PoseKeep(PreserveEvidence,PoseMap):pass
