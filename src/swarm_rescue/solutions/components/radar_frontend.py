"""Sensor-only geometry: edge-preserving local TLS and bounded scan matching.

No controller, map template, actions, entity geometry or random-number state.
All reference surfaces come from this instance's past measured scans.
"""
from collections import Counter, deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ScanGeometry:
    ranges: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    reliable: np.ndarray


def local_lines(ranges, angles, max_hit=292.0):
    """Fit five adjacent returns only across continuous, approximately flat arcs.

    The first/last rays are not wrapped: 181-beam sensors can duplicate 0/2pi.
    Reject corners, range limits, invalid neighbours, grazing fits and large
    corrections. Never convert a no-return ray into a hit.
    """
    ranges = np.asarray(ranges, dtype=float)
    angles = np.asarray(angles, dtype=float)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.where(np.isfinite(ranges), ranges, 0.)[:, None] * directions
    output = ranges.copy()
    normals = np.zeros_like(points)
    reliable = np.zeros(len(ranges), dtype=bool)
    if len(ranges) < 5:
        return ScanGeometry(output, points, normals, reliable)
    centers = np.arange(2, len(ranges)-2)
    ids = centers[:, None] + np.arange(-2, 3)
    values = ranges[ids]
    valid = np.all(np.isfinite(values) & (values > 12.) & (values < max_hit), axis=1)
    valid &= np.all(np.abs(np.diff(values, axis=1)) < 12. + .10*np.min(values, axis=1)[:, None], axis=1)
    ids, centers = ids[valid], centers[valid]
    if not len(centers):
        return ScanGeometry(output, points, normals, reliable)
    windows = points[ids]
    means = windows.mean(axis=1)
    centered = windows-means[:, None, :]
    covariance = np.einsum('nki,nkj->nij', centered, centered)/5.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, :, 0]
    denominator = np.einsum('ni,ni->n', directions[centers], normal)
    good = (eigenvalues[:, 0] < 6.25) & (eigenvalues[:, 1] > 16.) & (np.abs(denominator) > .20)
    fitted = np.divide(np.einsum('ni,ni->n', means, normal), denominator,
                       out=np.full(len(centers), np.nan), where=np.abs(denominator) > .20)
    good &= np.isfinite(fitted) & (np.abs(fitted-ranges[centers]) <= 6.) & (fitted > 0.) & (fitted < max_hit)
    centers = centers[good]
    output[centers] = fitted[good]
    points[centers] = output[centers, None]*directions[centers]
    normals[centers] = normal[good]
    reliable[centers] = True
    return ScanGeometry(output, points, normals, reliable)


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


class BoundedScanMatcher:
    """Rolling point-to-line registration with GPS/compass prior and fallback.

    Experimental, not the production default. A bounded 120-step submap avoids
    unbounded dead-reckoning drift. Degenerate geometry cannot override GPS.
    """
    def __init__(self):
        self.frames = deque(maxlen=10)
        self.last_keyframe = -10000
        self.correction = np.zeros(3)
        self.counts = Counter()

    def correct(self, position, heading, scan, now, excluded=None):
        position = np.asarray(position, dtype=float)
        use = scan.reliable.copy()
        if excluded is not None:
            use &= ~excluded
        local = scan.points[use]
        local_normals = scan.normals[use]
        prior = np.array([position[0], position[1], heading])
        pose = prior.copy()
        while self.frames and now-self.frames[0][0] > 120:
            self.frames.popleft()
        if len(local) >= 20 and self.frames:
            from scipy.spatial import cKDTree  # only the experimental matcher needs scipy
            target = np.concatenate([f[1] for f in self.frames])
            normals = np.concatenate([f[2] for f in self.frames])
            tree = cKDTree(target)
            pose += .9*self.correction
            accepted = False
            for _ in range(4):
                rotated = local @ rotation(pose[2]).T
                world = rotated+pose[:2]
                distance, nearest = tree.query(world)
                n = normals[nearest]
                residual = np.einsum('ni,ni->n', world-target[nearest], n)
                keep = (distance < 24.) & (np.abs(residual) < 12.)
                if keep.sum() < 20:
                    break
                n = n[keep]
                # Reject parallel-only walls (corridor aperture ambiguity).
                eig = np.linalg.eigvalsh(n.T@n)
                if eig[0] < .06*keep.sum():
                    self.counts['degenerate'] += 1
                    break
                rp = rotated[keep]
                jacobian = np.column_stack((n, (-n[:, 0]*rp[:, 1]+n[:, 1]*rp[:, 0])/100.))
                residual = residual[keep]
                weight = np.minimum(1., 3./np.maximum(np.abs(residual), 1e-6))
                # Pose prior is repeated per effective scan, not per point.
                regularizer = np.diag([.16, .16, .10])*keep.sum()
                error = (pose-prior)*np.array([1., 1., 100.])
                hessian = jacobian.T@(weight[:, None]*jacobian)+regularizer
                rhs = jacobian.T@(weight*residual)+regularizer@error
                delta = np.linalg.solve(hessian, -rhs)/np.array([1., 1., 100.])
                pose += delta
                accepted = True
                if np.linalg.norm(delta[:2]) < .05 and abs(delta[2]) < .0005:
                    break
            correction = pose-prior
            if (accepted and np.linalg.norm(correction[:2]) <= 12. and abs(correction[2]) <= .14
                    and np.isfinite(pose).all()):
                self.correction = correction
                self.counts['accepted'] += 1
            else:
                pose = prior
                self.correction[:] = 0.
                self.counts['fallback'] += 1
        else:
            self.correction[:] = 0.
            self.counts['warmup'] += 1
        if len(local) >= 20 and now-self.last_keyframe >= 12:
            rot = rotation(pose[2])
            self.frames.append((now, local@rot.T+pose[:2], local_normals@rot.T))
            self.last_keyframe = now
        return pose[:2].copy(), float(pose[2])
