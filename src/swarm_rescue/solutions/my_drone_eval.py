from swarm_rescue.solutions.baseline_v2 import BaselineV2Drone
from swarm_rescue.solutions.my_drone_rescue_example import MyDroneRescueExample

PLACE_DRONE_CLASS = BaselineV2Drone

def drone_class_for_mode(mode: str):
    if mode == "place":
        return PLACE_DRONE_CLASS
    return MyDroneRescueExample


class MyDroneEval(BaselineV2Drone):
    pass
