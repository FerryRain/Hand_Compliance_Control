"""Reachability representations on the published PARK palm frame and query lattice."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from PARK.acquisition import MODELS
from PARK.core.common import FINGERS, configuration, digest, read
from PARK.core.probe import Probe


class FKWorkspace:
    """A query ball intersects a sampled joint-limited pad workspace, per finger."""

    def __init__(self):
        from Module.palmreach6.__main__ import FIXTURES

        spec = configuration()["probe"]
        self.radius, self.spacing = spec["radius_m"], spec["grid_m"]
        source = MODELS / "fk.npz"
        if digest(source) != read(MODELS / "probe.json")["fk_source_sha256"]:
            raise ValueError("The FK sample archive differs from the frozen probe input")
        with np.load(source, allow_pickle=False) as data:
            if str(data["hand_sha256"]) != read(FIXTURES / "fixtures.json")["hand_sha256"]:
                raise ValueError("FK samples and controller use different hands")
            points = data["points"]
        if points.shape[1:] != (len(FINGERS), 3) or not np.isfinite(points).all():
            raise ValueError("Invalid FK points")
        self.fields = [self.occupancy(samples) for samples in points.transpose(1, 0, 2)]

    def occupancy(self, points):
        lo = np.floor((points.min(0) - self.radius) / self.spacing).astype(int) - 1
        hi = np.ceil((points.max(0) + self.radius) / self.spacing).astype(int) + 1
        shape = tuple(hi - lo + 1)
        grid = np.empty(shape, dtype=np.float32)
        tree = cKDTree(points)
        yz = np.indices(shape[1:]).reshape(2, -1).T + lo[1:]
        for i, plane in enumerate(grid):
            xyz = np.column_stack((np.full(len(yz), lo[0] + i), yz)) * self.spacing
            distance, _ = tree.query(xyz, distance_upper_bound=np.nextafter(self.radius, np.inf))
            plane[:] = (distance <= self.radius).reshape(plane.shape)
        return lo * self.spacing, grid

    def fingers(self, points):
        xyz = np.asarray(points).reshape(-1, 3)
        fields = [map_coordinates(grid, ((xyz - origin) / self.spacing).T, order=1,
                                  prefilter=False, mode="constant", cval=0.)
                  for origin, grid in self.fields]
        return np.stack(fields, axis=-1).reshape((*points.shape[:-1], len(FINGERS)))


class UncertaintyAperture:
    """A local surface patch at the common palm anchor, independent of finger workspace."""

    def __init__(self, center, width):
        self.center, self.width = center, width

    def fingers(self, points):
        d2 = np.square(points - self.center).sum(axis=-1)
        patch = np.exp(-0.5 * d2 / self.width**2)
        return np.broadcast_to(patch[..., None], (*patch.shape, len(FINGERS)))


@lru_cache(maxsize=2)
def fixed_field(method):
    if method == "fk":
        return FKWorkspace()
    if method == "kde":
        return Probe(MODELS, "D")
    raise ValueError(method)
