from swarm_rescue.solutions.baseline_v3 import BaselineV3Drone
from swarm_rescue.solutions.my_drone_rescue_example import MyDroneRescueExample

PLACE_DRONE_CLASS = BaselineV3Drone

def drone_class_for_mode(mode: str):
    if mode == "place":
        return PLACE_DRONE_CLASS
    return MyDroneRescueExample


class MyDroneEval(BaselineV3Drone):
    pass
