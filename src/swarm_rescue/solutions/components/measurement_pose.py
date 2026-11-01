"""Existing command/AR(1) observer with one body-frame odometry update.

All inputs are public readings and the previous issued command. The body
measurement avoids feeding compass-derived measured_velocity back as an
independent observation of the same compass. No scan/map/truth lookup.
"""
import math
import numpy as np
from swarm_rescue.solutions.components.command_pose import CommandPoseFilter


class OdometryPoseFilter(CommandPoseFilter):
    def __init__(self):
        super().__init__(lag=0)
        self.odometry=None

    def process_noise(self,near,continuous):
        # Same bounded process policy as the existing TrackingPoseFilter.
        return (.18 if continuous else .35,1e-4,.002)

    def correct_velocity(self):
        odo=self.odometry
        if odo is None or np.shape(odo)!=(3,) or not np.isfinite(odo).all():return
        distance,alpha,theta=odo
        # alpha uses the PREVIOUS body frame; current-frame displacement is
        # alpha-theta. Keep signed noisy distance: clipping biases stationarity.
        angle=alpha-theta
        z=distance*np.array([math.cos(angle),math.sin(angle)])
        c,s=math.cos(self.x[4]),math.sin(self.x[4])
        rot=np.array([[c,s],[-s,c]])
        predicted=rot@self.x[2:4]
        H=np.zeros((2,8));H[:,2:4]=rot;H[:,4]=[predicted[1],-predicted[0]]
        radial=np.array([math.cos(angle),math.sin(angle)])
        tangent=np.array([-radial[1],radial[0]])
        # Public sensor errors: distance .2px, alpha 8deg, theta 1deg.
        angle_var=math.radians(8.)**2+math.radians(1.)**2
        R=.2**2*np.outer(radial,radial)+(distance**2*angle_var)*np.outer(tangent,tangent)+np.eye(2)*.04
        residual=z-predicted
        norm=float(np.linalg.norm(residual));residual*=min(1.,2./max(norm,1e-9))
        S=H@self.P@H.T+R;K=np.linalg.solve(S,(self.P@H.T).T).T
        self.x+=K@residual
        A=np.eye(8)-K@H;self.P=A@self.P@A.T+K@R@K.T
        self.P=.5*(self.P+self.P.T)
