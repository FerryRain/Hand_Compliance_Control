"""Publication figures for the observed AUDE motion and its paired PARK comparison."""
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
import numpy as np
import trimesh

from .score import read
from .fixtures import ROOT
from .paper_metrics import ORDER, PAPER


FIG = ROOT/"output/pdf"
ENDPOINT = ROOT/"outputs/park-khadivar-4x5"
NAMES = dict(coffee="Coffee can",cracker="Cracker box",mustard="Mustard bottle",bleach="Bleach bottle",pear="Pear")
INK = "#20343c"
COLORS = {"PARK":"#007b78","AUDE":"#b6542b","single_all":"#007b78","compliance":"#8b5774"}
MARK = {"PARK":"o","AUDE":"s","single_all":"o","compliance":"s"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelcolor":INK,
    "text.color":INK,"xtick.color":INK,"ytick.color":INK,"axes.edgecolor":"#becbcc",
    "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"savefig.facecolor":"white"})


def save(fig,name,endpoint=False):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/f"{name}.pdf",bbox_inches="tight",pad_inches=.09)
    png=FIG/f"{name}.png"
    if not (endpoint and name.endswith("endpoint-metrics")):
        fig.savefig(png,dpi=190,bbox_inches="tight",pad_inches=.09)
        if endpoint:
            ENDPOINT.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(png,ENDPOINT/png.name)
    plt.close(fig)


def legend(fig,items,labels=None):
    handles=[Line2D([],[],marker=MARK[m],color=COLORS[m],ls="none",markersize=6) for m in items]
    fig.legend(handles,labels or items,ncol=len(items),frameon=False,loc="upper right",
               bbox_to_anchor=(.99,.986),handlelength=.85,columnspacing=1.1)


def pair(axes,left,right,labels,methods):
    y=np.arange(len(left))[::-1]
    for a,b,h in zip(left,right,y):
        axes.plot([a,b],[h,h],color="#b5c4c4",lw=1.6,zorder=1)
    for values,method in zip((left,right),methods):
        axes.scatter(values,y,color=COLORS[method],marker=MARK[method],s=31,zorder=3,edgecolors="white",linewidths=.45)
    axes.set_yticks(y,labels)
    axes.set_ylim(-.65,len(y)-.35)
    axes.tick_params(axis="y",length=0)
    axes.grid(axis="x",alpha=.21)
    axes.spines["left"].set_visible(False)
    axes.set_axisbelow(True)


def efficiency(rows):
    fig,axs=plt.subplots(2,3,figsize=(10.2,5.15))
    fig.subplots_adjust(left=.22,right=.98,bottom=.14,top=.82,hspace=.66,wspace=.27)
    fig.text(.015,.958,"Planning time and tactile information",size=14,weight="bold")
    fig.text(.015,.902,"Each pair shares its initial state and its final motion tick.",size=9)
    legend(fig,("AUDE","PARK"))
    for i,budget in enumerate((240,600)):
        def rows_for(method):
            return [next(r for r in rows if (r["view"],r["object"],r["method"],r["budget_s"])==("paired",o,method,budget)) for o in ORDER]
        sets=[rows_for(m) for m in ("AUDE","PARK")]
        labels=[f'{NAMES[r["object"]]}  ·  {r["scored_s"]:g} s' for r in sets[0]]
        for j,(metric,scale,label) in enumerate((("median_update_ms",.001,"Median time per update (s)"),
                      ("new_info_nat",1.,"New tactile information (nat)"),("nat_per_planner_s",1.,"Information / planning time (nat/s)"))):
            ax=axs[i,j]
            if j!=1:
                ax.set_xscale("log")
            pair(ax,*[[r[metric]*scale for r in group] for group in sets],labels if j==0 else [],("AUDE","PARK"))
            if j==0:
                ax.set_xlim(.085,27);ax.set_xticks([.1,1,10],["0.1","1","10"])
            elif j==1:
                ax.set_xlim(-120,4870);ax.set_xticks([0,2000,4000],["0","2,000","4,000"])
            else:
                ax.set_xlim(.05,105);ax.set_xticks([.1,1,10,100],["0.1","1","10","100"])
            ax.set_title(label,loc="left",pad=7)
            if j==0:
                ax.text(-.83,1.095,f"{budget} s budget",transform=ax.transAxes,weight="bold",size=10)
    fig.text(.015,.016,"Time is logged high-level planner wall time, including failed AUDE updates. The outer panels use logarithmic scales.",size=8)
    save(fig,"planning-time-and-tactile-information")


def cumulative(curves,budget):
    fig,axs=plt.subplots(1,5,figsize=(11.4,2.95),sharey=True)
    fig.subplots_adjust(left=.065,right=.99,bottom=.22,top=.70,wspace=.18)
    fig.text(.012,.932,f"Tactile information over {budget} s of motion budget",size=13,weight="bold")
    handles=[]
    maximum=max(r["info_nat"][-1] for r in curves if r["budget_s"]==budget)
    for ax,obj in zip(axs,ORDER):
        for m in ("AUDE","PARK"):
            row=next(r for r in curves if (r["budget_s"],r["method"],r["object"])==(budget,m,obj))
            t,v=row["motion_s"],row["info_nat"]
            h,=ax.plot(t,v,color=COLORS[m],lw=1.9,linestyle="-" if m=="PARK" else "--")
            if obj==ORDER[0]:
                handles.append(h)
            if t[-1]<budget:
                ax.scatter(t[-1],v[-1],marker="x",s=42,linewidths=1.65,color=COLORS[m],zorder=3)
        ax.set_title(NAMES[obj],loc="left")
        ax.set_xlim(-.025*budget,1.025*budget);ax.set_xticks([0,budget//2,budget])
        ax.set_ylim(-.025*maximum,1.065*maximum);ax.grid(axis="y",alpha=.23)
    fig.legend(handles+ [Line2D([],[],marker="x",ls="none",color=COLORS["AUDE"])],
               ["AUDE","PARK","AUDE retry limit"],loc="upper right",bbox_to_anchor=(.994,.995),ncol=3,frameon=False)
    axs[0].set_ylabel("New information (nat)")
    fig.text(.52,.038,"Simulated motion time (s)",ha="center")
    save(fig,f"cumulative-tactile-information-{budget}s")


def table(name,title,head,values,note,*,width=11.5,widths=None,highlights=(),endpoint=False):
    height=1.57+.225*(len(values)+1)
    fig,ax=plt.subplots(figsize=(width,height))
    fig.subplots_adjust(left=.018,right=.987,bottom=.16,top=.845)
    ax.axis("off")
    fig.text(.018,.92,title,fontsize=13,weight="bold")
    tbl=ax.table(cellText=values,colLabels=head,colWidths=widths,loc="center",cellLoc="right",bbox=[0,0,1,1])
    tbl.auto_set_font_size(False);tbl.set_fontsize(8.5)
    for (r,c),cell in tbl.get_celld().items():
        cell.set_linewidth(.38);cell.set_edgecolor("white")
        cell.set_facecolor("#305460" if r==0 else "#dce9e8" if r-1 in highlights else "#f1f5f4" if r%2 else "white")
        cell.get_text().set_color("white" if r==0 else INK)
        if r==0 or r-1 in highlights:
            cell.get_text().set_weight("bold")
        if c<2 and r:
            cell.get_text().set_ha("left")
    fig.text(.018,.035,note,fontsize=8)
    save(fig,name,endpoint=endpoint)


def reconstruction(rows):
    data=[r for r in rows if r["view"]=="deadline"]
    def select(o,m,b):
        return next(r for r in data if (r["object"],r["method"],r["budget_s"])==(o,m,b))
    def pct(v): return f"{100*v:.2f}"
    for error in (False,True):
        headers=["Budget","Object","AUDE end (s)","AUDE C25 (%)","PARK C25 (%)","AUDE F@5 (%)","PARK F@5 (%)"]
        if error: headers+=["AUDE error (mm)","PARK error (mm)"]
        matrix=[];highlight=[]
        for b in (240,600):
            for o in ORDER+("mean",):
                group=ORDER if o=="mean" else (o,)
                def m(key,method): return np.mean([select(x,method,b)[key] for x in group])
                row=[f"{b} s",NAMES.get(o,"Five-object mean"),"—" if o=="mean" else f"{m('scored_s','AUDE'):g}"]
                for k in ("c25","f5"):
                    row.extend(pct(m(k,method)) for method in ("AUDE","PARK"))
                if error:row.extend(f"{m('mean_surface_error_mm',method):.2f}" for method in ("AUDE","PARK"))
                if o=="mean":highlight.append(len(matrix))
                matrix.append(row)
        table("park-khadivar-c25-f5"+("-error" if error else "")+"-table","Surface reconstruction at the motion deadline",
              headers,matrix,"Each method contributes its last available mesh. PARK reaches the budget on all five objects.",highlights=highlight,endpoint=True)
    matrix=[]
    head=["Budget","Object","Method","Observed (s)","C25 (%)","F@5 (%)","C10 (%)","P@5 (%)","R@5 (%)","Mean error (mm)","Chamfer (mm²)"]
    for b in (240,600):
        for o in ORDER:
            for method in ("PARK","AUDE"):
                r=select(o,method,b)
                matrix.append([f"{b} s",NAMES[o],method,f"{r['scored_s']:g}",*[pct(r[k]) for k in ("c25","f5","c10","precision5","recall5")],
                               f"{r['mean_surface_error_mm']:.2f}",f"{r['chamfer_mm2']:,.1f}"])
    table("park-khadivar-endpoint-metrics","Coverage and final mesh reconstruction",head,matrix,
          "Coverage uses measured contacts and geodesic distance. Precision, recall and F-score use a 5 mm tolerance.",endpoint=True)
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.0))
    fig.subplots_adjust(bottom=.22,top=.75,left=.21,right=.98,wspace=.28)
    fig.text(.015,.93,"Surface coverage and reconstruction",fontsize=13,weight="bold")
    legend(fig,("AUDE","PARK"))
    labels=["240 s · paired","240 s · deadline","600 s · paired","600 s · deadline"]
    for ax,k,title in zip(axes,("c25","f5"),("C25 coverage (%)","F@5 reconstruction (%)")):
        vals=[[100*np.mean([r[k] for r in rows if (r["view"],r["method"],r["budget_s"])==(v,m,b)]) for b in (240,600) for v in ("paired","deadline")] for m in ("AUDE","PARK")]
        pair(ax,*vals,labels if k=="c25" else [],("AUDE","PARK"));ax.set_xlim(0,103);ax.set_title(title,loc="left")
    fig.text(.015,.035,"Five-object means. Paired uses equal observed time. Deadline uses the last mesh each method delivered.",fontsize=8)
    save(fig,"active_exploration_c")


def matched_meshes(rows):
    """Use the two surfaces measured at the same recorded tick in Table II."""
    paired = {(r["object"], r["method"]): r for r in rows
              if r["view"] == "paired" and r["budget_s"] == 600}
    right = np.array([.82, .57, 0.])
    right /= np.linalg.norm(right)
    depth = np.array([right[1], -right[0], .62])
    depth /= np.linalg.norm(depth)
    basis = np.array([right, np.cross(depth, right), depth]).T
    fig, axs = plt.subplots(2, 5, figsize=(10.5, 4.3))
    fig.subplots_adjust(left=.075, right=.99, bottom=.02, top=.84, wspace=.08, hspace=.05)
    for j, obj in enumerate(ORDER):
        group = [paired[obj, method] for method in ("PARK", "AUDE")]
        if group[0]["scored_s"] != group[1]["scored_s"]:
            raise ValueError(f"Unmatched surface times for {obj}")
        meshes = [trimesh.load_mesh(ROOT / r["mesh"], process=False) for r in group]
        xy = np.vstack([m.vertices @ basis for m in meshes])[:, :2]
        center = (xy.max(0) + xy.min(0)) * .5
        radius = np.ptp(xy, axis=0).max() * .52
        for i, (row, mesh) in enumerate(zip(group, meshes)):
            ax = axs[i, j]
            triangles = (mesh.vertices @ basis)[mesh.faces]
            order = np.argsort(triangles[:, :, 2].mean(1))
            colors = np.clip((mesh.face_normals @ basis + 1) * .5, 0, 1)
            ax.add_collection(PolyCollection(triangles[order, :, :2], facecolors=colors[order],
                                             edgecolors="none", rasterized=True))
            ax.set_xlim(center[0] - radius, center[0] + radius)
            ax.set_ylim(center[1] - radius, center[1] + radius)
            ax.set_aspect("equal")
            ax.axis("off")
            if i == 0:
                ax.set_title(f"{NAMES[obj]}\n{row['scored_s']:.2f} s", weight="bold", pad=5)
            if j == 0:
                ax.text(-.08, .5, row["method"], transform=ax.transAxes, ha="right", va="center", weight="bold")
    save(fig, "swift-fig4-matched-meshes")


def information_panel(curves):
    """Keep all measured samples up to each method's own endpoint, without extrapolation."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    markers = ("o", "s", "^", "D", "v")
    colors = ("#2878c3", "#dc6b33", "#008478", "#c34886", "#6e54b5")
    lines = []
    with np.load(ROOT / "data/swift/information-600s/curves.npz", allow_pickle=False) as samples:
        for obj, marker, color in zip(ORDER, markers, colors):
            for method in ("PARK", "AUDE"):
                record = next(r for r in curves if (r["budget_s"], r["method"], r["object"]) == (600, method, obj))
                values = samples[f"{obj}_{method}"]
                ticks = np.rint(np.asarray(record["motion_s"]) * 100).astype(int)
                if ticks[-1] != len(values) - 1:
                    raise ValueError(f"Invalid last tick for {obj}/{method}")
                np.testing.assert_allclose(values[ticks], record["info_nat"], atol=1e-7, rtol=0)
                time = np.arange(len(values)) / 100
                main = method == "PARK"
                line, = ax.plot(time, values, color=color, ls="-" if main else "--", lw=1.25,
                                marker=marker, ms=4, markevery=12000, mfc=color if main else "white")
                if main:
                    lines.append(line)
                if time[-1] < 600:
                    ax.plot(time[-1], values[-1], "x", color=color, ms=7)
    ax.set(xlim=(0, 601), ylim=(0, None), xticks=range(0, 601, 120),
           xlabel="Simulated motion time (s)", ylabel="Information gain (nat)")
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)
    ax.set_title("(a) Information accumulation", loc="left", weight="bold")
    fig.legend(lines, [NAMES[o] for o in ORDER], ncol=5, frameon=False,
               loc="lower center", bbox_to_anchor=(.5, -.105))
    keys = [Line2D([], [], color=INK, ls=ls, marker=m, mfc=fc)
            for ls, m, fc in (("-", "o", INK), ("--", "o", "white"), ("none", "x", INK))]
    fig.legend(keys, ["PARK", "AUDE", "Early termination"], ncol=3, frameon=False,
               loc="lower center", bbox_to_anchor=(.5, -.18))
    save(fig, "swift-fig5a-information")


def reachability_panels():
    """Plot the 240 s trials paired with the Table I seeds."""
    import csv
    from matplotlib.patches import Patch

    path = ROOT / "data/swift/reachability/main-240s-means.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        values = {row["method"]: row for row in csv.DictReader(stream)}
    methods = ("no-reachability", "fk", "kde")
    colors = ("#B8BAC2", "#EF9B6C", "#2D7DD2")
    borders = ("#8E919A", "#CC774B", "#2164B2")
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.35))
    fig.subplots_adjust(wspace=.22, bottom=.2)
    series = (("c25_pct", "(b1) C25 (%)", 100), ("f5_pct", "(b2) F@5 (%)", 100),
              ("new_info_nat", "(b3) Information gain (nat)", 3000))
    for ax, (key, title, limit) in zip(axes, series):
        heights = [float(values[method][key]) for method in methods]
        bars = ax.bar(range(3), heights, width=.64, color=colors, edgecolor=borders, linewidth=1)
        ax.set_ylim(0, limit)
        ax.set_title(title, weight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        labels = [f"{v:,.0f}" if key == "new_info_nat" else f"{v:.2f}%" for v in heights]
        ax.bar_label(bars, labels=labels, padding=3)
    keys = [Patch(facecolor=face, edgecolor=edge) for face, edge in zip(colors, borders)]
    fig.legend(keys, ("w/o reachability", "FK workspace", "PARK (KDE)"), loc="lower center", ncol=3, frameon=False)
    save(fig, "swift-fig5b-reachability")


def information_tables(rows,curves):
    matrix=[]
    for b in (240,600):
        for v in ("paired","deadline"):
            for m in ("PARK","AUDE"):
                g=[r for r in rows if (r["view"],r["method"],r["budget_s"])==(v,m,b)]
                matrix.append([f"{b} s",v,m,*[f"{np.mean([r[k] for r in g]):,.2f}" for k in
                    ("new_info_nat","issued_exploration_targets","nat_per_issued_decision","planner_wall_s","nat_per_planner_s")]])
    table("information-acquisition-efficiency","Tactile information and high-level planning cost",
          ["Budget","Comparison","Method","New info (nat)","Targets issued","Gain (nat/target)","Planner time (s)","Info / planner s"],
          matrix,"Five-object means. Gain per target excludes information acquired before the first exploration target.")
    fig,axs=plt.subplots(1,5,figsize=(11.4,3.0),sharey=True)
    fig.subplots_adjust(left=.065,right=.99,bottom=.25,top=.73,wspace=.17)
    fig.text(.015,.934,"Information per exploration target",fontsize=13,weight="bold")
    legend(fig,("AUDE","PARK"))
    maximum_gain=0.
    for ax,obj in zip(axs,ORDER):
        for m in ("AUDE","PARK"):
            curve=next(r for r in curves if (r["budget_s"],r["method"],r["object"])==(240,m,obj))
            intervals=np.array(curve["issued_target_intervals"])
            ends,gains=intervals[:,1],intervals[:,2]
            bins=np.maximum(0,np.ceil(ends/30).astype(int)-1)
            t=[np.mean(ends[bins==k]) if np.any(bins==k) else np.nan for k in range(8)]
            v=[np.mean(gains[bins==k]) if np.any(bins==k) else np.nan for k in range(8)]
            maximum_gain=max(maximum_gain,np.nanmax(v))
            ax.plot(t,v,color=COLORS[m],marker=MARK[m],ms=3.5,lw=1.4,ls="--" if m=="AUDE" else "-")
        ax.set_title(NAMES[obj],loc="left")
        ax.set_xlim(-6,246);ax.set_xticks([0,120,240]);ax.grid(axis="y",alpha=.2)
        ax.axhline(6,linestyle=":",color="#76898e",lw=1)
    axs[0].set_ylim(-.025*maximum_gain,1.07*maximum_gain)
    axs[0].set_ylabel("Gain (nat / target)")
    fig.text(.52,.113,"Simulated motion time (s)",ha="center")
    fig.text(.015,.02,"Means over target intervals ending in each 30 s window, placed at their mean end time. The dotted line marks 6 nat per target.",fontsize=8)
    save(fig,"information-gain-per-decision-240s-reference-6")


if __name__=="__main__":
    source = PAPER if (PAPER / "paper-data.json").exists() else PAPER.parent / "paper"
    data = read(source / "paper-data.json")
    efficiency(data["rows"])
    for budget in (240,600):cumulative(data["curves"],budget)
    reconstruction(data["rows"])
    matched_meshes(data["rows"])
    information_panel(data["curves"])
    reachability_panels()
    information_tables(data["rows"],data["curves"])
