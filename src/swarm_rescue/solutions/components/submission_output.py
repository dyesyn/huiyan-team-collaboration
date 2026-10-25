"""Frozen A output policy; never changes the agent's authoritative map."""
import cv2
import numpy as np

from swarm_rescue.solutions.components.geometric_placement import boundary_frame


def submission_grid(grid, dilation_radius=6):
    """Public arena frame + output dilation, with semantic exclusions."""
    resolution = grid.p.resolution
    expand = lambda a: np.repeat(np.repeat(a, resolution, 0), resolution, 1)[
        :grid.height, :grid.width]
    walls = expand(grid.state == 2).astype(np.uint8)
    if dilation_radius > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation_radius + 1, 2 * dilation_radius + 1))
        output = cv2.dilate(walls, kernel)
    else:
        output = walls.copy()
    output |= boundary_frame((grid.height, grid.width)).astype(np.uint8)
    output[expand(grid.state == 3)] = 0
    return output
