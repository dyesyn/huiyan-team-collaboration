"""Mapping-only observer intake; task/controller/finish parameters inherited."""
import time
from swarm_rescue.solutions.global_frontier_finish_drone import GlobalFrontierFinishDrone
from swarm_rescue.solutions.components.measurement_mapping import PoseMap,PoseKeep

class MappingPoseDrone(GlobalFrontierFinishDrone):
    MAP_CLASS=PoseMap
    def __init__(self,**kw):
        super().__init__(**kw);self.mapping_pose_times=[];self.mapping_previous_command=None
    def control(self):
        start=time.perf_counter()
        if not self.removed and self.grid is not None:
            self.grid.measure(int(self.elapsed_timestep),self.measured_gps_position(),
                self.measured_compass_angle(),self.odometer_values(),self.mapping_previous_command)
        self.mapping_pose_times.append(time.perf_counter()-start)
        command=super().control();self.mapping_previous_command=command.copy();return command
    def diagnostics(self):
        result=super().diagnostics();result['measurement_pose']=dict(
            variant=type(self.grid).__name__,counts=dict(self.grid.observer.counts),
            direct_pose_seconds=self.mapping_pose_times,causal=True,scan_delay=0,
            body_odometry=True,derived_world_velocity_used=False,wire_format_unchanged=True)
        return result

class MappingFusionDrone(MappingPoseDrone):MAP_CLASS=PoseKeep
