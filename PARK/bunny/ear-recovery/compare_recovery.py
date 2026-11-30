"""Compare a supplemental bunny recovery trial with its unchanged measured baseline."""
import argparse
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh

from evaluate_recovery import BASE, OBJECT, SEED, CASE, ROOT
import report
from Module.active_1_b.video import view_axes
from Module.i04_geometric_traversal.fingertip_surface_report import MESH_SAMPLES, METRIC_SEED
from PARK.baseline_comparison import draw_mesh
from PARK.comparison import records
from PARK.core.common import read, table, write
from PARK.replay_video import read_csv

TIMES = (240, 600)
LABELS = ("原设置", "复触微调")


def upper_ear_samples(mesh):
    pts, faces = trimesh.sample.sample_surface(mesh, MESH_SAMPLES, seed=METRIC_SEED+1)
    cutoff = mesh.bounds[0,2] + .80 * mesh.extents[2]
    high = mesh.vertices[:,2] >= cutoff
    vertices = np.flatnonzero(high)
    edges = mesh.edges_unique
    a,b = edges[high[edges].all(axis=1)].T
    adjacency = coo_matrix((np.ones(len(a)),(a,b)),shape=(len(high),len(high))).tocsr()
    n, groups = connected_components(adjacency[vertices][:,vertices], directed=False)
    assert n == 2
    regions = [vertices[groups == i] for i in range(n)]
    regions.sort(key=lambda v: mesh.vertices[v,0].mean())
    label = np.full(len(high), -1, int)
    for i, v in enumerate(regions):
        label[v] = i
    # An above-cutoff sample belongs to the high component on that same triangle.
    membership = label[mesh.faces[faces]].max(axis=1)
    top = pts[:,2] >= cutoff
    assert (membership[top] >= 0).all()
    return [pts[top & (membership == i)] for i in range(2)]


def comparison(folder):
    trial = folder / "600s" / BASE.name
    report.verify()
    with patch.object(report, "ROOT", folder), patch.object(report, "TRIAL", trial):
        report.verify()
    truth = trimesh.load_mesh(CASE / "surface.obj", process=False)
    uppers = upper_ear_samples(truth)
    rows, curves, meshes = [], {}, {}
    for label, trial_path, result in zip(LABELS,(BASE,trial),(ROOT/"results.csv",folder/"results.csv")):
        original = {int(r["seconds"]):r for r in read_csv(result)}
        stats = read(trial_path / "verification.json")
        ears = stats["ear_contacts"]["ears"]
        motion = read_csv(trial_path / "score/coverage-motion.csv")
        curves[label] = np.array([float(r["c25"]) for r in motion])
        with np.load(trial_path / "native/trace.npz") as trace:
            under_limit = trace["region_load_n"].max(axis=1) < 8.
            touch_ticks, _ = np.nonzero(trace["pad_valid"] & under_limit[:, None])
        for s in TIMES:
            row = original[s]
            mesh = trimesh.load_mesh(trial_path / f"score/signed-{s}s.ply", process=False)
            meshes[label,s] = mesh
            samples, _ = trimesh.sample.sample_surface(mesh, MESH_SAMPLES, seed=METRIC_SEED)
            tree = cKDTree(samples)
            recalls = [100 * float(np.mean(tree.query(region)[0] <= .005)) for region in uppers]
            es = [ear["by_checkpoint"][str(s)] for ear in ears]
            rows.append(dict(condition=label, **row, ear1_samples=es[0]["registered_samples"],
                         ear2_samples=es[1]["registered_samples"],
                         ear1_closest_tip_mm=es[0]["nearest_contact_to_ear_tip_geodesic_mm"],
                         ear2_closest_tip_mm=es[1]["nearest_contact_to_ear_tip_geodesic_mm"],
                         ear1_recall5_pct=recalls[0], ear2_recall5_pct=recalls[1],
                         upper_ear_recall5_pct=float(np.average(recalls,weights=[len(v) for v in uppers])),
                         last_valid_touch_s=float(touch_ticks[touch_ticks <= s*100][-1]/100),
                         valid_samples_after_300s=(int(np.count_nonzero((touch_ticks > 30000) &
                                                                       (touch_ticks <= s*100)))
                                                   if s > 300 else None)))
    table(folder/"comparison.csv",rows)
    native = trial/"native"
    changed = []
    for row in records(native/"plans.jsonl"):
        event = (row.get("global_event") or {}).get("mesh_recontact_query") or {}
        if any(k in event for k in ("retry_station_tick","measured_frame_tick","recovery_adjustment")):
            changed.append(dict(tick=row["tick"], apply_tick=row["apply_tick"], feasible=event["feasible"],
                                installed=row.get("mesh_recontact_installed",False)))
        elif "recovery_adjustment" in row:
            changed.append(dict(tick=row["tick"], apply_tick=row["apply_tick"], feasible=None, installed=True))
    if not changed:
        raise ValueError("The recovery change was never exercised")
    first = min(row["tick"] for row in changed)
    installed = [row for row in changed if row["installed"]]
    first_apply = min((row["apply_tick"] for row in installed), default=None)
    fields = ("qpos","palm_command","pad_force_n","pad_valid","points_m","normals_outward","region_load_n","finger_nominal")
    with np.load(BASE/"native/trace.npz") as previous, np.load(native/"trace.npz") as current:
        def equal_through(last):
            return {k:np.array_equal(previous[k][:last+1],current[k][:last+1],equal_nan=True) for k in fields}
        equal = equal_through(first)
        at_budget = equal_through(24000)
        at_apply = equal_through(first_apply) if first_apply is not None else None
        q = np.any(previous["qpos"] != current["qpos"],axis=1)
        first_q = float(np.nonzero(q)[0][0]/100) if q.any() else None
    old_run, new_run = [read(p/"native/run.json") for p in (BASE,trial)]
    found = read(native/"adapter.json")["supplemental_recovery"]
    write(folder/"comparison-checks.json",dict(variant=found, same_initial=old_run["initial_sha256"]==new_run["initial_sha256"],
          same_model=old_run["model_sha256"]==new_run["model_sha256"], seed=new_run["seed"], steps=new_run["steps"],
          before_first_intervention_equal=equal, first_intervention_observed_s=first/100,
          equal_through_240s=at_budget, first_adjusted_target_installed_s=(first_apply/100 if first_apply is not None else None),
          equal_through_first_install=at_apply, first_changed_measured_pose_s=first_q, adjustment_queries=len(changed),
          installed_adjustments=len(installed),ear_reference_samples=[len(v) for v in uppers],
          baseline_trace_sha256=old_run["trace_sha256"], tuned_trace_sha256=new_run["trace_sha256"]))
    print("SUMMARY",[(r["condition"],r["seconds"],r["c25_pct"],r["f5_pct"],r["ear1_closest_tip_mm"],r["upper_ear_recall5_pct"]) for r in rows],flush=True)
    return rows, curves, meshes, truth


def figure(folder, rows, curves, meshes, truth):
    colors = ("#bc7849","#257e72")
    views = (view_axes(np.array([-.7,-1.,.23])), view_axes(np.array([.6,-1.,.22])))
    with plt.rc_context({"font.family":"Microsoft YaHei","axes.unicode_minus":False}):
        fig,axes=plt.subplots(2,4,figsize=(13.,6.9),gridspec_kw={"width_ratios":[1.55,1.,1.,1.]})
        fig.subplots_adjust(top=.79,bottom=.106,left=.069,right=.983,hspace=.45,wspace=.23)
        fig.text(.042,.95,"兔子耳部复触微调",fontsize=21,weight="bold",color="#1a343b")
        fig.text(.042,.897,f"PARK   ·   相同初态和种子 {SEED}   ·   600 仿真秒",fontsize=11,color="#425b65")
        for col, title in enumerate(("实触覆盖率 C25","参考表面",*LABELS)):
            axes[0,col].set_title(title,fontsize=14,weight="semibold",pad=10)
        for label,color in zip(LABELS,colors):
            axes[0,0].plot(np.arange(len(curves[label])),curves[label],label=label,color=color,lw=2.2)
            values=[r for r in rows if r["condition"]==label]
            axes[1,0].plot(TIMES,[r["upper_ear_recall5_pct"]/100 for r in values],"-o",color=color,lw=2)
        axes[0,0].legend(loc="lower right",fontsize=9)
        axes[0,0].set(xticks=(0,120,240,360,480,600),xlim=(0,600))
        axes[1,0].set_title("两只耳朵上段的 5 mm 召回率",fontsize=12,weight="semibold")
        axes[1,0].set(xticks=TIMES,xlim=(188,648))
        for ax in axes[:,0]:
            ax.set(ylim=(0,1.04),yticks=(0,.25,.5,.75,1))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
            ax.grid(axis="y",alpha=.2); ax.spines[["top","right"]].set_visible(False)
        axes[1,0].set_xlabel("仿真时间（秒）")
        for row_index,s in enumerate(TIMES):
            basis=views[0]
            ms=[truth,meshes[LABELS[0],s],meshes[LABELS[1],s]]
            projected=[np.asarray(m.vertices)@basis for m in ms]
            all_xy=np.vstack([p[:,:2] for p in projected]); low,high=all_xy.min(0),all_xy.max(0)
            center=(low+high)/2;half=.55*max(high-low)
            for j,(m,proj,color) in enumerate(zip(ms,projected,("#a1aeb0","#d4a583","#78b6a7")),1):
                ax=axes[row_index,j];ax.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),aspect="equal")
                ax.set_axis_off();draw_mesh(ax,m,proj,basis,color)
                if j==1: text=f"{s} 秒"
                else:
                    r=next(r for r in rows if r["condition"]==LABELS[j-2] and int(r["seconds"])==s)
                    text=f"F@5  {float(r['f5_pct']):.2f}%"
                ax.text(.5,-.06,text,ha="center",transform=ax.transAxes,fontsize=10,color="#314952")
        fig.savefig(folder/"comparison.png",dpi=155,facecolor="white");plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment",type=Path)
    dest=cli.parse_args().experiment.resolve()
    figure(dest,*comparison(dest))
