"""Reconcile the published PARK tables with recorded AUDE trials on two explicit time bases."""
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

from PARK import information_assets as atlas
from .score import read
from .fixtures import ROOT, digest
from .motion_clock import DEST, atomic_json
from .motion_compare import audit_run


SITE = ROOT / "data/swift"
PAPER = DEST / "paper-recomputed"
ORDER = ("coffee", "cracker", "mustard", "bleach", "pear")
METHODS = ("AUDE", "PARK")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contact_at(trace, tick):
    # Same eligibility, ordering and initial condition as the site information evaluator.
    raw = trace["pad_valid"][:tick+1]
    peak = trace["region_load_n"][:tick+1].max(axis=1)
    valid = raw & (peak < atlas.LOAD_LIMIT)[:,None]
    points = trace["points_m"][:tick+1][valid]
    cells = np.unique(np.floor(points/atlas.VOXEL_M).astype(np.int64),axis=0)
    counts = valid[1:].sum(axis=1)
    return dict(new_cells=len(cells)-4,two_pad_pct=100.*float(np.mean(counts>=2)),
                three_pad_pct=100.*float(np.mean(counts>=3)),no_qualified_s=float((counts==0).sum()/100),
                overload_s=float((peak[1:]>=atlas.LOAD_LIMIT).sum()/100),qualified_pad_seconds=float(counts.sum()/100))


def timing(plans, tick, method, reason):
    if method == "PARK":
        rows = [r for r in plans if r["apply_tick"] < tick]
        ms = [r["planning_ms"] for r in rows]
        handoffs = [r["apply_tick"] for r in rows if r["reason"]=="new_target"]
        terminal = 0.
        attempts = []
    else:
        # At an early endpoint the failed request occurs before any further physics,
        # occasionally after the final complete 10 ms sensor frame.
        rows = plans
        ms = [r["plan_ms"] for r in rows]
        handoffs = [r["applied_step"]//5 for r in rows if not r["initial"] and r["publish"]]
        terminal = ms[-1]/1000 if reason=="source_retry_limit" else 0.
        attempts = [a for r in rows for a in r["attempts"]]
    assert min(ms)>=0 and np.isfinite(ms).all() and all(0<=t<=tick for t in handoffs)
    return dict(updates=len(rows),median_update_ms=float(np.median(ms)),planner_wall_s=sum(ms)/1000,
                terminal_failed_update_s=terminal,sqp_calls=len(attempts) if method=="AUDE" else None,
                failed_sqp=sum(not a["success"] for a in attempts) if method=="AUDE" else None,
                median_sqp_ms=float(np.median([a["solve_ms"] for a in attempts])) if attempts else None,
                sqp_wall_s=sum(a["solve_ms"] for a in attempts)/1000 if attempts else None),handoffs


def observed(obj, method, budget, tick, reason, trace, info, plans, mesh, c10, initial, trace_sha, plan_sha):
    time, handoffs = timing(plans,tick,method,reason)
    gains = np.diff(info[np.r_[handoffs,tick].astype(int)])
    before = float(info[handoffs[0] if handoffs else tick])
    np.testing.assert_allclose(before+gains.sum(),info[tick],atol=1e-7)
    s = tick/100
    return dict(budget_s=budget,object=obj,method=method,scored_s=s,end_reason=reason,**time,
                new_info_nat=float(info[tick]),nat_per_motion_s=float(info[tick]/s),
                nat_per_planner_s=float(info[tick]/time["planner_wall_s"]),issued_exploration_targets=len(handoffs),
                nat_per_issued_decision=float(gains.mean()) if len(gains) else None,
                zero_gain_decision_pct=float((gains<=atlas.ZERO_NAT).mean()*100) if len(gains) else None,
                info_before_first_issued_nat=before,**contact_at(trace,tick),c10=c10,**mesh,
                initial_sha256=initial,trace_sha256=trace_sha,plan_sha256=plan_sha)


def sampled(info, tick, method, plans):
    times = np.unique(np.r_[np.arange(0,tick+1,100),tick])
    if method=="PARK":
        steps=[5*r["apply_tick"] for r in plans if r["apply_tick"]<tick and r["reason"]=="new_target"]
    else:
        steps=[r["applied_step"] for r in plans if r["publish"] and not r["initial"]]
    edges=np.r_[steps,tick*5].astype(int)
    assert np.all(np.diff(edges)>=0)
    gain=np.diff(info[edges//5])
    targets=[[int(a)/500,int(b)/500,float(g)] for a,b,g in zip(edges[:-1],edges[1:],gain)]
    return dict(motion_s=(times/100).tolist(),info_nat=info[times].tolist(),issued_target_intervals=targets)


def main():
    import json
    PAPER.mkdir(parents=True,exist_ok=True)
    site_info = read(SITE/"park/information.json")
    site_recon = read(SITE/"park/results.json")
    score_csv = list(csv.DictReader((SITE/"park/scores.csv").open(encoding="utf-8-sig")))
    info_csv = list(csv.DictReader((SITE/"park/information-summary.csv").open(encoding="utf-8-sig")))
    def find(rows,obj,budget):
        return next(r for r in rows if r["object"]==obj and r["method"]=="PARK" and int(r["seconds"])==budget)
    rows,curves = [],[]
    for budget in (240,600):
        reconstruction = read(DEST/f"reconstruction-{budget}s.json")
        for obj in ORDER:
            folder,meta,ap = audit_run(DEST,obj,budget)
            actual = meta["last_scored_tick"]
            src = next(r for r in reconstruction["objects"] if r["object"]==obj)
            match = read(DEST/"scores"/f"{budget}s"/obj/"scores.json")["matched"]
            pfile,pplan,identity = atlas.canonical_inputs(obj,"PARK",budget)
            site = find(site_info["trials"],obj,budget)
            site_curve = find(site_info["series"],obj,budget)["cumulative_nat"]
            tab = find(info_csv,obj,budget)
            assert all(site[k]==v==tab[k] for k,v in identity.items() if k.endswith("sha256"))
            assert src["aude_trace_sha256"]==meta["hashes"]["trace.npz"]
            assert identity["initial_sha256"]==meta["initial_state_sha256"] and identity["trace_sha256"]==src["park_trace_sha256"]
            assert int(tab["seed"])==identity["seed"]==meta["fixture_seed"]
            pp = [json.loads(line) for line in pplan.read_bytes().splitlines()]
            for method,path,plans in (("AUDE",folder/"trace.npz",ap),("PARK",pfile,pp)):
                fulltick = actual if method=="AUDE" else budget*100
                full_mesh = src["aude_last" if method=="AUDE" else f"park_{budget}s"]
                assert digest(ROOT/full_mesh["mesh"])==full_mesh["mesh_sha256"]
                with np.load(path,allow_pickle=False) as trace:
                    info,physical = atlas.measured_information(trace,Fraction(fulltick,100))
                    full = observed(obj,method,budget,fulltick,meta["end_reason"] if method=="AUDE" else "budget",
                        trace,info,plans,full_mesh,match["aude"]["c10"] if method=="AUDE" else find(site_recon["trials"],obj,budget)["c10_pct"]/100,
                        identity["initial_sha256"],meta["hashes"]["trace.npz"] if method=="AUDE" else identity["trace_sha256"],
                        meta["hashes"]["plans.jsonl"] if method=="AUDE" else identity["decisions_sha256"])
                    for k,v in physical.items():
                        np.testing.assert_allclose(full[k],v,atol=1e-8,rtol=0)
                    same = full
                    if method=="PARK":
                        np.testing.assert_allclose(info[::100],site_curve,rtol=0,atol=1e-7)
                        for k,field in (("new_info_nat","new_info_nat"),("issued_exploration_targets","issued_decisions"),
                            ("updates","high_level_updates"),("median_update_ms","planning_median_ms"),
                            ("planner_wall_s","planning_total_s"),("nat_per_issued_decision","nat_per_issued_decision"),
                            ("zero_gain_decision_pct","zero_gain_decision_pct"),*((m,m) for m in physical)):
                            np.testing.assert_allclose(full[k],[site[field],float(tab[field])],rtol=0,atol=1e-7)
                        score=find(score_csv,obj,budget)
                        for k,col,factor in (("f5","f5_pct",100),("c25","c25_pct",100),("c10","c10_pct",100),
                                ("mean_surface_error_mm","surface_error_mm",1),("chamfer_mm2","chamfer_mm2",1),
                                ("precision5","precision5_pct",100),("recall5","recall5_pct",100)):
                            np.testing.assert_allclose(full[k]*factor,float(score[col]),rtol=0,atol=1e-7)
                        if actual!=fulltick:
                            paired_mesh=src["park_same_time"]
                            assert digest(ROOT/paired_mesh["mesh"])==paired_mesh["mesh_sha256"]
                            same=observed(obj,method,budget,actual,"matched_prefix",trace,info,plans,paired_mesh,
                                match["park"]["c10"],identity["initial_sha256"],identity["trace_sha256"],identity["decisions_sha256"])
                    for view,r in (("deadline",full),("paired",same)):
                        rows.append(dict(view=view,seed=identity["seed"],**r))
                    curves.append(dict(object=obj,method=method,budget_s=budget,**sampled(info,fulltick,method,plans)))
                print(budget,obj,method,round(same["new_info_nat"],2),round(same["median_update_ms"],2),flush=True)
    sources={str(p.relative_to(ROOT)).replace("\\","/"):digest(p) for p in
        (SITE/"park/information-summary.csv",SITE/"park/information.json",SITE/"park/scores.csv",SITE/"park/results.json",
         Path(atlas.__file__),Path(atlas.information_score.__file__),
         DEST/"reconstruction-240s.json",DEST/"reconstruction-600s.json",Path(__file__))}
    atomic_json(PAPER/"paper-data.json",dict(rows=rows,sources=sources,atlas_version=36,
        atlas_url="https://tactile-hand-experiment-atlas.spunky-brook-2549.chatgpt.site",curves=curves))
    write_csv(PAPER/"paired-efficiency.csv",rows)


if __name__=="__main__":
    main()
