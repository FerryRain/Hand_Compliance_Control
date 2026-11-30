"""Build the centered Stanford Bunny fixture at the published pear's longest dimension."""
from hashlib import sha256
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from Module.acitive_02.active_a import save_model
from Module.i04_geometric_traversal.fingertip_hand import FingertipHand, build_model
from Module.i04_geometric_traversal.fingertip_traversal import STATE
from Module.i04_geometric_traversal.fixtures import SurfaceGraph
from Module.i04_geometric_traversal.i01_a_fair import initial_grasp
from Module.palmreach6 import __main__ as registry
from Module.wrist_active import experiment
from Module.wrist_active.history import read_model
from PARK.core.common import digest, read, write

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PARK_BUNNY_OUT", HERE / "recorded")).resolve()
OBJECT = "stanford-bunny"
SEED = 20261127
START = "start-02"
FIXTURES = HERE / "fixtures"
CASE = FIXTURES / OBJECT
SOURCE = registry.ROOT / "Module/assets/stanford_bunny.ply"
REFERENCE = registry.FIXTURES / "pear/surface.obj"
SOURCE_LF = "7fb5395ff0bdfcab05a61e03748db28556cff2484d2fd6b3c81845a29b8886ef"


def close_collision_boundaries(surface):
    import mapbox_earcut

    _, first, counts = np.unique(surface.edges_sorted, axis=0, return_index=True, return_counts=True)
    boundary = surface.edges[first[counts == 1]]
    backward = {int(b): int(a) for a, b in boundary}
    if len(backward) != len(boundary) or counts.max() > 2:
        raise ValueError("Non-manifold source boundary")
    caps, lengths = [], []
    while backward:
        start = min(backward)
        ring = []
        current = start
        while current in backward:
            ring.append(current)
            current = backward.pop(current)
        if current != start:
            raise ValueError("Open boundary chain")
        idx = np.asarray(ring)
        points = surface.vertices[idx]
        centered = points - points.mean(axis=0)
        basis = np.linalg.svd(centered, full_matrices=False)[2][:2]
        xy = np.ascontiguousarray(centered @ basis.T)
        area2 = (xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1)).sum()
        if area2 < 0:
            xy[:, 1] *= -1
        faces = mapbox_earcut.triangulate_float64(xy, np.array([len(idx)], np.uint32)).reshape(-1, 3)
        if len(faces) != len(idx) - 2:
            raise ValueError("Incomplete collision cap")
        caps.extend(idx[faces])
        lengths.append(len(idx))
    solid = trimesh.Trimesh(surface.vertices.copy(), np.vstack((surface.faces, caps)), process=False)
    if not (solid.is_watertight and solid.is_winding_consistent and solid.volume > 0):
        raise ValueError("The closed collision input must be a positive oriented solid")
    return solid, lengths


def geometry():
    receipt = CASE / "geometry.json"
    if receipt.is_file():
        info = read(receipt)
        if digest(CASE / "surface.obj") != info["surface_sha256"] or digest(REFERENCE) != info["pear_sha256"]:
            raise ValueError("A geometry input differs from the saved receipt")
        return info
    if os.environ.get("VHACDX_SITE"):
        sys.path.append(os.environ["VHACDX_SITE"])
    import vhacdx

    if sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != SOURCE_LF:
        raise ValueError("Unexpected Stanford Bunny scan")
    surface = trimesh.load_mesh(SOURCE, process=True)
    pear = trimesh.load_mesh(REFERENCE, process=False)
    original = surface.extents.copy()
    scale = float(pear.extents.max() / original.max())
    center = surface.bounds.mean(axis=0)
    rotation = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    surface.vertices = (surface.vertices - center) @ rotation.T * scale
    solid, ring_lengths = close_collision_boundaries(surface)
    if not np.isclose(surface.extents.max(), pear.extents.max(), atol=1e-9):
        raise ValueError("Bounding-box scale mismatch")
    print("Bounding extents (m)", surface.extents, "scale", scale, "collision-only caps", ring_lengths, flush=True)
    options = dict(maxConvexHulls=128, resolution=1000000, minimumVolumePercentErrorAllowed=.1,
                   maxRecursionDepth=12, shrinkWrap=True, minEdgeLength=1, maxNumVerticesPerCH=96, asyncACD=False)
    triangles = np.column_stack((np.full(len(solid.faces), 3), solid.faces)).astype(np.uint32)
    parts = vhacdx.compute_vhacd(np.asarray(solid.vertices, np.float64), triangles.ravel(), **options)
    if not parts:
        raise ValueError("No collision hulls")
    FIXTURES.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FIXTURES) as temporary:
        stage = Path(temporary) / OBJECT
        collision = stage / "collision"
        collision.mkdir(parents=True)
        path = stage / "surface.obj"
        surface.export(path, include_normals=False, include_color=False, include_texture=False, digits=10)
        sample, _ = trimesh.sample.sample_surface(surface, 10000, seed=20261111)
        separation = np.full(len(sample), np.inf)
        checksums = {}
        for i, (v, f) in enumerate(parts):
            piece = trimesh.Trimesh(v, f, process=True)
            if not piece.is_volume:
                raise ValueError(f"Invalid collision hull {i}")
            target = collision / f"part_{i:03d}.obj"
            piece.export(target, include_normals=False)
            checksums[target.name] = digest(target)
            planes = ConvexHull(v).equations
            separation = np.minimum(separation, (sample @ planes[:, :3].T + planes[:, 3]).max(axis=1))
        info = dict(object=OBJECT, source="Stanford 3D Scanning Repository, bun_zipper.ply",
                    source_file="Module/assets/stanford_bunny.ply", source_sha256=digest(SOURCE), source_lf_sha256=SOURCE_LF,
                    source_extents_m=original.tolist(), source_center=center.tolist(), rotation=rotation.tolist(),
                    scale=scale, extents_m=surface.extents.tolist(), pear_extents_m=pear.extents.tolist(),
                    pear_sha256=digest(REFERENCE), reference_faces=len(surface.faces), surface_sha256=digest(path),
                    collision_only_boundary_loops=ring_lengths, collision_added_faces=len(solid.faces)-len(surface.faces),
                    collision_added_area_fraction=solid.area/surface.area-1,
                    vhacd_options=options, collision_count=len(parts), collision_sha256=checksums,
                    sampled_abs_union_plane_gap_p95_mm=float(np.percentile(np.abs(separation), 95)*1000))
        write(stage / "geometry.json", info)
        stage.rename(CASE)
    print("Convex parts", len(parts), "original reference faces", len(surface.faces), flush=True)
    return info


def prepare():
    info = geometry()
    protocol = FIXTURES / "fixtures.json"
    if protocol.is_file():
        return read(protocol)["objects"][OBJECT]
    surface = CASE / "surface.obj"
    parts = [CASE / "collision" / name for name in sorted(info["collision_sha256"])]
    for part in parts:
        if digest(part) != info["collision_sha256"][part.name]:
            raise ValueError(f"Collision checksum mismatch for {part}")
    binary = CASE / "model.mjb"
    if not binary.is_file():
        save_model(build_model(surface=surface, collision_parts=parts, object_name=OBJECT,
                               model_name="PARK-Stanford-Bunny"), binary)
    model = read_model(binary)
    hand = FingertipHand(model, object_name=OBJECT)
    hand.inward_in_palm[:] = (0., 0., -1.)
    graph = SurfaceGraph(trimesh.load_mesh(surface, process=False), coverage_radius_m=.025)
    for direction in ((0., -1., 0.), (0., 1., 0.), (0., 0., 1.)):
        print("Finding a four-pad initial contact on the bunny, facing", direction, flush=True)
        try:
            grasp, _, start_info = initial_grasp(hand, graph, np.array(direction))
        except ValueError as exc:
            if not str(exc).startswith("No four-tip, low-load initial grasp"):
                raise
        else:
            break
    else:
        raise ValueError("Could not establish the registered four-pad start")
    data = hand.initialize(*grasp)
    state = np.empty(mujoco.mj_stateSize(model, STATE))
    mujoco.mj_getState(model, data, state, STATE)
    np.savez(CASE / "initial.npz", integration_state=state)
    with patch.object(experiment, "scenario", return_value=(CASE, surface)):
        _, _, _, _, touch, actual, _ = experiment.setup(OBJECT, START)
    np.testing.assert_array_equal(state, actual)
    original = read(registry.FIXTURES / "fixtures.json")
    copyfile(registry.FIXTURES / "hand.mjb", FIXTURES / "hand.mjb")
    if digest(FIXTURES / "hand.mjb") != original["hand_sha256"]:
        raise ValueError("Hand-only model differs from the release")
    row = {name: digest(CASE / name) for name in ("model.mjb", "surface.obj", "initial.npz")}
    row.update(start=START, seed=experiment.seed_for(OBJECT, START),
               integration_state=sha256(state.tobytes()).hexdigest(), pad_force_n=touch.forces.tolist(),
               region_load_n=touch.loads.tolist())
    write(CASE / "origin.json", dict(object=OBJECT, start_solver=start_info, wrist_xyz_m=data.qpos[:3].tolist(),
          contact_points_m=touch.points.tolist(), geometry_sha256=digest(CASE/"geometry.json")))
    write(protocol, dict(objects={OBJECT: row}, fixtures={OBJECT+"/"+START: row},
                         checkpoint=original["checkpoint"], hand_sha256=original["hand_sha256"]))
    print("Registered four-pad initial forces (N)", np.round(touch.forces, 3), flush=True)
    return row


if __name__ == "__main__":
    prepare()
