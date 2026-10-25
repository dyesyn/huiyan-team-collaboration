from swarm_rescue.solutions.control_exploration_a import ControlExplorationADrone
from swarm_rescue.solutions.my_drone_rescue_example import MyDroneRescueExample

PLACE_DRONE_CLASS = ControlExplorationADrone

def drone_class_for_mode(mode: str):
    if mode == "place":
        return PLACE_DRONE_CLASS
    return MyDroneRescueExample


class MyDroneEval(ControlExplorationADrone):
    pass
