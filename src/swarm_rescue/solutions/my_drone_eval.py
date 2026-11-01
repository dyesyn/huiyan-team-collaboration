from swarm_rescue.solutions.mapping_repair_drone import MappingFusionDrone
from swarm_rescue.solutions.my_drone_rescue_example import MyDroneRescueExample

PLACE_DRONE_CLASS = MappingFusionDrone

def drone_class_for_mode(mode: str):
    if mode == "place":
        return PLACE_DRONE_CLASS
    return MyDroneRescueExample


class MyDroneEval(MappingFusionDrone):
    pass
