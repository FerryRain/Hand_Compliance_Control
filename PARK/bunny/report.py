"""Verify the 600 s acquisition, localize measured ear contacts, and plot the scored meshes."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra
import trimesh

from Module.active_1_b.video import view_axes
from Module.wrist_active.evaluate import Reference
from PARK import acquisition, comparison
from PARK.baseline_comparison import draw_mesh
from PARK.core import study
from PARK.core.common import digest, read, table, write
from PARK.evaluation import metrics
from PARK.replay_video import read_csv
from prepare_fixture import CASE, FIXTURES, OBJECT, ROOT, SEED
from run import SECONDS, TRIAL

BUDGETS = (240, 600)


def ear_contacts(ref, points, normals, ticks, n_registered):
    g = ref.graph
    vertices = g.vertices_m
    bound = vertices[:, 2].min() + .80 * np.ptp(vertices[:, 2])
    ids = np.flatnonzero(vertices[:, 2] >= bound)
    count, labels = connected_components(g.adjacency[ids][:, ids], directed=False)
    if count != 2:
        raise ValueError("The two upper ear regions do not separate at the registered height")
    regions = [ids[labels == i] for i in range(count)]
    regions.sort(key=lambda i: vertices[i, 0].mean())
    sites = [idx[np.argmax(vertices[idx, 2])] for idx in regions]
    graph_distance = dijkstra(g.adjacency, directed=False, indices=sites)
    vertex_labels = np.full(len(vertices), -1, dtype=int)
    for i, idx in enumerate(regions):
        vertex_labels[idx] = i
    ids_registered, times = [], []
    for start in range(0, len(ticks), 10000):
        sl = slice(start, start + 10000)
        near, error = g.oriented_nearest_vertices(points[sl], normals[sl])
        matched = (error <= .005) & (np.einsum("ij,ij->i", g.normals[near], normals[sl]) >= .5)
        ids_registered.append(near[matched])
        times.append(ticks[sl][matched])
    near = np.concatenate(ids_registered)
    times = np.concatenate(times)
    if len(near) != n_registered:
        raise ValueError("Surface registration differs from coverage scoring")
    result = []
    for i, idx in enumerate(regions):
        local = vertex_labels[near] == i
        row = dict(peak_xyz_m=vertices[sites[i]].tolist(), first_registered_s=None,
                   region_vertices=len(idx), by_checkpoint={})
        if local.any():
            row["first_registered_s"] = float(times[local][0]/100)
        for s in BUDGETS:
            by = times <= s*100
            row["by_checkpoint"][str(s)] = dict(registered_samples=int(np.count_nonzero(local & by)),
                    nearest_contact_to_ear_tip_geodesic_mm=float(1000 * graph_distance[i, near[by]].min()))
        result.append(row)
    return dict(height_fraction=.8, cutoff_z_m=float(bound), ears=result)


def verify():
    native, score = TRIAL / "native", TRIAL / "score"
    saved = read(score / "metrics.json")
    with patch.object(study, "FIXTURES", FIXTURES):
        run = study.check_run(native, OBJECT, SECONDS, SEED, "PARK")
    comparison.verify_adapter(native, OBJECT, SECONDS, SEED, run)
    spec = read(FIXTURES / "fixtures.json")["objects"][OBJECT]
    assert saved["meta"] == read(score / "trial.json") and saved["meta"]["seed"] == SEED
    assert saved["signature"]["trace"] == saved["meta"]["trace_sha256"] == run["trace_sha256"]
    assert saved["signature"]["metrics"] == digest(Path(metrics.__file__))
    assert saved["signature"]["gpis"] == digest(acquisition.ROOT / "outputs/PARK/models/evaluator/gpis.pt")
    assert spec["surface.obj"] == run["offline_mesh_sha256"] == digest(CASE / "surface.obj")
    assert run["policy"]["inference_seed"] == SEED
    with np.load(native / "trace.npz", allow_pickle=False) as trace:
        q = trace["qpos"]
        registered_pads = (trace["pad_force_n"] >= .2) & (np.linalg.norm(trace["normals_outward"],axis=2) > .99)
        np.testing.assert_array_equal(registered_pads, trace["pad_valid"])
        assert q.shape == (SECONDS*100+1, 23) and np.isfinite(q).all()
        valid = registered_pads & (trace["region_load_n"].max(axis=1) < 8.)[:, None]
        assert valid[0].all() and int(valid[1:].sum()) == saved["final"]["valid_samples"]
        t, f = np.nonzero(valid)
        points, normals = trace["points_m"][t, f], trace["normals_outward"][t, f]
    ref = Reference(CASE / "surface.obj")
    ears = ear_contacts(ref, points, normals, t, saved["registered"])
    motion = read_csv(score / "coverage-motion.csv")
    np.testing.assert_array_equal([float(v["seconds"]) for v in motion], np.arange(SECONDS+1))
    checkpoints = read_csv(score / "reconstruction.csv")
    late_tick = 300 * 100
    local_modes = Counter(r["mode"] for r in comparison.records(native / "plans.jsonl")
                          if r.get("apply_tick", r["tick"]) >= late_tick)
    global_reasons = Counter(r["reason"] for r in comparison.records(native / "global-plans.jsonl")
                             if r["apply_tick"] >= late_tick)
    _, first_in_cell = np.unique(np.floor(points/.0045).astype(int), axis=0, return_index=True)
    last_cell_s = float(t[first_in_cell].max() / 100)
    rows = []
    for checkpoint in checkpoints:
        s = int(checkpoint["seconds"])
        row = motion[s]
        assert float(row["c25"]) == float(checkpoint["c25"])
        rows.append(dict(object=OBJECT, method="PARK", seed=SEED, seconds=s,
                c10_pct=100*float(row["c10"]), c25_pct=100*float(row["c25"]), f5_pct=100*float(checkpoint["f5"]),
                surface_error_mm=float(checkpoint["surface_error_mm"]) if checkpoint["surface_error_mm"] else None,
                chamfer_mm2=float(checkpoint["chamfer_mm2"]) if checkpoint["chamfer_mm2"] else None,
                valid_samples=int(row["valid_samples"]), new_voxels=int(row["new_voxels"]),
                wrist_path_m=float(row["path_m"]), reconstruction_status=checkpoint["status"]))
    table(ROOT / "results.csv", rows)
    write(TRIAL / "verification.json", dict(method="PARK", object=OBJECT, seed=SEED, seconds=SECONDS,
          steps=run["steps"], trace_sha256=run["trace_sha256"], initial_sha256=run["initial_sha256"],
          model_sha256=run["model_sha256"], reference_sha256=run["offline_mesh_sha256"],
          score_sha256=digest(score / "metrics.json"), geometry_sha256=digest(CASE / "geometry.json"),
          final_mesh_sha256=digest(score / "signed-600s.ply") if (score / "signed-600s.ply").is_file() else None,
          qualified_samples_including_initial=len(t), registered_samples=int(saved["registered"]),
          last_valid_touch_s=float(t[-1]/100), last_new_voxel_s=last_cell_s, ear_contacts=ears,
          last_300s=dict(qualified_samples=int(np.count_nonzero(t > late_tick)),
                         local_modes=dict(local_modes), global_decisions=dict(global_reasons))))
    for row in rows:
        if row["seconds"] in BUDGETS:
            print(row, flush=True)
    print("Measured upper-ear contacts", ears, flush=True)
    return rows, motion


def figure(rows, motion):
    score = TRIAL / "score"
    source = trimesh.load_mesh(CASE / "surface.obj", process=False)
    snapshots = []
    for s in BUDGETS:
        path = score / f"signed-{s}s.ply"
        snapshots.append(trimesh.load_mesh(path, process=False) if path.is_file() else None)
    meshes = [source, *snapshots]
    colors = ("#a8afb0", "#79b3a5", "#46a397")
    with plt.rc_context({"font.family":"Microsoft YaHei", "axes.unicode_minus":False}):
        fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.85), gridspec_kw={"width_ratios":[1.55, 1., 1., 1.]})
        fig.subplots_adjust(top=.795, bottom=.105, left=.067, right=.985, hspace=.46, wspace=.22)
        fig.text(.039,.95,"斯坦福兔的触觉探索与重建",fontsize=21,weight="bold",color="#18313a")
        fig.text(.040,.894,f"PARK   ·   种子 {SEED}   ·   同一条 600 秒轨迹   ·   最长边 36.0 cm",
                 fontsize=11,color="#415b62")
        for ax, title in zip(axes[0], ("实触覆盖率", "参考表面", "240 秒重建", "600 秒重建")):
            ax.set_title(title, fontsize=14, weight="semibold", pad=11)
        for i, (eye, name) in enumerate([((-.7,-1.,.23),"正面斜视"),((.6,-1.,.22),"侧面斜视")]):
            basis = view_axes(np.asarray(eye))
            projections = [np.asarray(mesh.vertices) @ basis if mesh is not None else None for mesh in meshes]
            xy = np.vstack([v[:,:2] for v in projections if v is not None])
            center = .5*(xy.min(axis=0)+xy.max(axis=0))
            half = .54*max(np.ptp(xy,axis=0))
            for j,(mesh,vertices,color) in enumerate(zip(meshes,projections,colors),start=1):
                ax = axes[i,j]
                ax.set(aspect="equal", xlim=(center[0]-half,center[0]+half), ylim=(center[1]-half,center[1]+half))
                ax.set_axis_off()
                if mesh is None:
                    ax.text(.5,.5,"无可用重建",ha="center",va="center",transform=ax.transAxes)
                else:
                    draw_mesh(ax,mesh,vertices,basis,color)
                if j == 1:
                    ax.text(.5,-.06,name,transform=ax.transAxes,ha="center",fontsize=10,color="#52666d")
        time = np.arange(len(motion))
        for field,name,color in (("c25","C25 · 25 mm","#177e70"),("c10","C10 · 10 mm","#416f9d")):
            axes[0,0].plot(time,[float(r[field]) for r in motion],lw=2.4,label=name,color=color)
        axes[0,0].legend(loc="lower right",fontsize=8)
        ax = axes[1,0]
        ax.set_title("重建 F@5 mm",fontsize=13,weight="semibold",pad=8)
        ax.plot([r["seconds"] for r in rows],[r["f5_pct"]/100 for r in rows],"-o",color="#166f67",lw=2,ms=4)
        for ax in axes[:,0]:
            ax.set(xlim=(0,600),ylim=(0,1.04),xticks=(0,120,240,360,480,600),yticks=(0,.25,.5,.75,1))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.grid(axis="y",alpha=.22)
            ax.spines[["top","right"]].set_visible(False)
        axes[1,0].set_xlabel("仿真时间（秒）",fontsize=10)
        fig.savefig(ROOT / "overview.png",dpi=150,facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    rows, motion = verify()
    figure(rows, motion)
