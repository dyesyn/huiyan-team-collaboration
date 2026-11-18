"""Frozen A output policy; never changes the agent's authoritative map."""
import cv2
import numpy as np

from swarm_rescue.solutions.components.geometric_placement import boundary_frame


def submission_grid(grid, cells=None):
    """Public arena frame + 6px output dilation, with semantic exclusions.

    ``cells`` overrides which grid cells count as walls (default: the live
    state). It exists for replay/audit work -- scoring the accumulated wall set
    against the live one to see what a destroyed-wall report would have been
    worth. The agent itself submits the live state; see §15.2 of
    doc/复赛-我方改动记录.md for why.
    """
    resolution = grid.p.resolution
    expand = lambda a: np.repeat(np.repeat(a, resolution, 0), resolution, 1)[
        :grid.height, :grid.width]
    cells = (grid.state == 2) if cells is None else np.asarray(cells, bool)
    walls = expand(cells).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    output = cv2.dilate(walls, kernel)
    output |= boundary_frame((grid.height, grid.width)).astype(np.uint8)
    output[expand(grid.state == 3)] = 0
    return output
