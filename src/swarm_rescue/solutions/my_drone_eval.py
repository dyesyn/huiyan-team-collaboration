from swarm_rescue.solutions.baseline_v1 import BaselineV1Drone
from swarm_rescue.solutions.my_drone_rescue_example import MyDroneRescueExample

PLACE_DRONE_CLASS = BaselineV1Drone

def drone_class_for_mode(mode: str):
    if mode == "place":
        return PLACE_DRONE_CLASS
    return MyDroneRescueExample


class MyDroneEval(BaselineV1Drone):
    pass
