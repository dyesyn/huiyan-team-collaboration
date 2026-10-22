"""Frozen A output policy; never changes the agent's authoritative map.

H03 (2026-10-22, baseline-iteration round 2): the submission-side 6 px dilation
is responsible for 76-85 % of the charged pixels that sit beyond the 10 px
dead zone (map-score penalty).  Wall cells that carry a >=2-cell-thick band
(>=4 WALL neighbours in the 3x3 ring, centre excluded) are the repeat/offset
wall-band carriers: their 6 px halo is mostly charge, while the credit they
earn is already covered by the band itself.  Shrink the dilation only for
those cells (6 px -> 4 px) and keep 6 px everywhere else, so the credit that
6 px dilation recovers towards neighbouring FREE cells on thin, correct walls
is preserved.
"""
import cv2
import numpy as np

from swarm_rescue.solutions.components.geometric_placement import boundary_frame

THICK_BAND_NEIGHBOURS = 4
THICK_BAND_DILATION = 3


def submission_grid(grid, dilation_radius=6):
    """Public arena frame + output dilation, with semantic exclusions."""
    resolution = grid.p.resolution
    height, width = int(grid.height), int(grid.width)
    expand = lambda a: np.repeat(np.repeat(a, resolution, 0), resolution, 1)[
        :height, :width]
    cells = (grid.state == 2).astype(np.uint8)
    walls = expand(cells).astype(np.uint8)
    if dilation_radius > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilation_radius + 1, 2 * dilation_radius + 1))
        if THICK_BAND_DILATION < dilation_radius:
            ring = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32)
            neighbours = cv2.filter2D(cells.astype(np.float32), -1, ring,
                                      borderType=cv2.BORDER_CONSTANT)
            thick = ((cells == 1) & (neighbours >= float(THICK_BAND_NEIGHBOURS))).astype(np.uint8)
            thick_px = expand(thick).astype(np.uint8)
            thin_px = ((walls > 0) & (thick_px == 0)).astype(np.uint8)
            kernel_thick = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * THICK_BAND_DILATION + 1, 2 * THICK_BAND_DILATION + 1))
            output = (cv2.dilate(thin_px, kernel)
                      | cv2.dilate(thick_px, kernel_thick))
        else:
            output = cv2.dilate(walls, kernel)
    else:
        output = walls.copy()
    output |= boundary_frame((height, width)).astype(np.uint8)
    output[expand(grid.state == 3)] = 0
    return output
