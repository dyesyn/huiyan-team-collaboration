"""Frozen A output policy; never changes the agent's authoritative map."""
import cv2
import numpy as np

from swarm_rescue.solutions.components.geometric_placement import boundary_frame


def submission_grid(grid):
    """Public arena frame + 6px output dilation, with semantic exclusions."""
    resolution = grid.p.resolution
    expand = lambda a: np.repeat(np.repeat(a, resolution, 0), resolution, 1)[
        :grid.height, :grid.width]
    walls = expand(grid.state == 2).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    output = cv2.dilate(walls, kernel)
    output |= boundary_frame((grid.height, grid.width)).astype(np.uint8)
    output[expand(grid.state == 3)] = 0
    return output
