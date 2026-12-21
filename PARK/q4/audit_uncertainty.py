"""Audit archived 240 s reachability trials from measured pad forces and the fixture mesh."""


import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import trimesh




def coverage(mesh, native):
    """Union of 10 and 25 mm geodesic disks by one multi-source shortest-path query."""
    vertices = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)
    tree = cKDTree(vertices)
    edge = mesh.edges_unique
    metric = np.linalg.norm(vertices[edge[:, 0]] - vertices[edge[:, 1]], axis=1)
    edges = np.concatenate([edge, edge[:, ::-1]])
    graph = coo_matrix((np.tile(metric, 2), edges.T), shape=(len(vertices),) * 2).tocsr()
    with np.load(native / "trace.npz", allow_pickle=False) as trace:
        force, direction = trace["pad_force_n"], trace["normals_outward"]
        measured = (force >= .2) & (np.linalg.norm(direction, axis=-1) > .99)
        np.testing.assert_array_equal(measured, trace["pad_valid"])
        allowed = measured & (trace["region_load_n"].max(axis=1) < 8)[:, None]
        assert allowed.shape == (24001, 4)
        contacts, directions = trace["points_m"][allowed], direction[allowed]
    registered = []
    for start in range(0, len(contacts), 3000):
        points = contacts[start:start + 3000]
        ns = directions[start:start + 3000]
        distance, index = tree.query(points, k=min(24, len(vertices)))
        unit = ns / np.linalg.norm(ns, axis=1, keepdims=True)
        alignment = (normals[index] @ unit[:, :, None]).squeeze(axis=-1)
        candidates = np.where(distance <= distance[:, :1] + .0015, alignment, -np.inf)
        best = np.argmax(candidates, axis=1)
        take = np.arange(len(points))
        ids = index[take, best]
        ok = (distance[take, best] <= .005) & ((normals[ids] * ns).sum(axis=1) >= .5)
        registered.extend(ids[ok])
    sources = np.unique(registered)
    assert len(sources)
    distances = dijkstra(graph, directed=False, indices=sources, min_only=True, limit=.025)
    # Count the fraction of each triangle's three vertices in the covered set, weighted by area.
    def area(radius):
        fraction = (distances[mesh.faces] <= radius).mean(axis=1)
        return 100 * np.average(fraction, weights=mesh.area_faces)
    return area(.010), area(.025), int(allowed[1:].sum()), len(sources)
