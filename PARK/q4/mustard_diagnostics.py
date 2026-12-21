"""Partition the mustard fixture along the long axis in its measured pose."""
import numpy as np

from Module.palmreach6.__main__ import FIXTURES
from Module.wrist_active.evaluate import Reference

BANDS = ("base", "middle", "cap")


class Bottle:
    """The fixture lies along world -Y. Its wide flat base is at maximum Y."""
    def __init__(self):
        self.ref = Reference(FIXTURES / "mustard/surface.obj")
        self.vertices = self.ref.graph.vertices_m
        self.base_y = self.vertices[:, 1].max()
        self.length = np.ptp(self.vertices[:, 1])
        self.weights = self.ref.ledger.vertex_area / self.ref.ledger.vertex_area.sum()
        self.band = self.zone(self.vertices)

    def axial(self, xyz):
        return self.base_y - xyz[..., 1]

    def zone(self, xyz):
        # Also extends the end bins beyond the mesh to classify external wrist and target poses.
        return np.digitize(self.axial(xyz), self.length * np.array([1/3, 2/3]))

    def coverage(self, points, normals, ticks, end):
        # The published scorer returns the area curves only. Retain its first tick per vertex
        # to partition those same 25 mm geodesic neighborhoods by surface area.
        never = end + 1
        registered = np.full(len(self.vertices), never, dtype=np.int32)
        count = 0
        for lo in range(0, len(ticks), 10000):
            ix = slice(lo, lo + 10000)
            ids, distance = self.ref.graph.oriented_nearest_vertices(points[ix], normals[ix])
            hit = (distance <= .005) & (np.einsum("ij,ij->i", self.ref.graph.normals[ids], normals[ix]) >= .5)
            np.minimum.at(registered, ids[hit], ticks[ix][hit])
            count += int(hit.sum())
        first = np.full_like(registered, never)
        for v in np.flatnonzero(registered <= end):
            ids = self.ref.neighbors(int(v))[1]
            first[ids] = np.minimum(first[ids], registered[v])
        curves = []
        for band in range(3):
            select = self.band == band
            hist = np.bincount(first[select], weights=self.weights[select], minlength=never+1)
            curves.append(100 * np.cumsum(hist)[:end+1])
        return np.asarray(curves), count
