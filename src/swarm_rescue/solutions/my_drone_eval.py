from swarm_rescue.solutions.cooperative_place_drone import CooperativePlaceDrone
from swarm_rescue.solutions.my_drone_rescue_example import MyDroneRescueExample

PLACE_DRONE_CLASS = CooperativePlaceDrone

def drone_class_for_mode(mode: str):
    if mode == "place":
        return PLACE_DRONE_CLASS
    return MyDroneRescueExample


class MyDroneEval(CooperativePlaceDrone):
    pass
