from swarm_rescue.solutions.free_site_task_drone import FreeSiteTaskDrone
from swarm_rescue.solutions.my_drone_rescue_example import MyDroneRescueExample

PLACE_DRONE_CLASS = FreeSiteTaskDrone

def drone_class_for_mode(mode: str):
    if mode == "place":
        return PLACE_DRONE_CLASS
    return MyDroneRescueExample


class MyDroneEval(FreeSiteTaskDrone):
    pass
