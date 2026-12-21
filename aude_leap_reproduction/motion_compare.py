"""Score time-limited AUDE execution against PARK at the very same physics ticks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from PARK.evaluation import metrics
from .score import NAMES, distribution
from .score import FIELDS, park_directory, read, score_trace
from .fixtures import FIXTURES, OBJECTS, ROOT, UPSTREAM, digest
from .motion_clock import CLOCK, DEST, METHOD, PHYSICS_HZ, SUBSTEPS, TRACE_HZ, atomic_json


def audit_run(base,obj,budget):
    folder=base/"runs"/f"{budget}s"/obj
    meta=read(folder/"run.json")
    assert meta["clock"]==CLOCK and meta["implementation"]==METHOD and meta["upstream"]==UPSTREAM
    assert meta["budget_s"]==budget and meta["object"]==obj and meta["source_step_cap_enforced"] is False
    assert meta["physics_hz"]==PHYSICS_HZ and meta["score_hz"]==TRACE_HZ
    end=meta["last_physics_step"]
    assert 0<=end<=budget*PHYSICS_HZ and meta["last_scored_tick"]==end//SUBSTEPS
    assert meta["end_reason"] in ("budget","source_retry_limit","initial_negative_exitflag")
    assert (meta["end_reason"]=="budget")==(end==budget*PHYSICS_HZ)
    if Path(base).resolve() == DEST.resolve():
        pinned = read(ROOT / "data/swift/aude/acquisition-sources.json")
        if meta["code"] != pinned[obj]:
            raise ValueError(f"Unexpected AUDE source or fixture for {obj}")
    assert meta["code"]["motion_clock.py"]==digest(Path(__file__).with_name("motion_clock.py"))
    for k,v in meta["hashes"].items():
        if digest(folder/k)!=v:
            raise ValueError(f"Changed acquisition file {folder/k}")
    plans=[json.loads(line) for line in (folder/"plans.jsonl").read_bytes().splitlines()]
    for i,r in enumerate(plans):
        assert i==r["decision"] and (i==0)==r["initial"]
        assert r["request_step"]==r["completed_step"] and r["request_step"]<budget*PHYSICS_HZ
        assert r["physics_time_before_s"]==r["physics_time_after_s"]
        assert r["integration_before_sha256"]==r["integration_after_sha256"]
        assert r["request_step"]==0 if i==0 else r["request_step"]>=plans[i-1]["completed_step"]
        assert r["applied_step"]==(r["completed_step"] if r["publish"] else None)
        assert len(r["x43"])==43 and r["x43"][7:11]==[1.]*4 and len(r["attempts"])<=39
    assert len(plans)==meta["completed_decisions"]+1 and sum(r["publish"] for r in plans)==meta["published"]
    if meta["completed_decisions"]>=200:
        assert plans[200]["completed_step"]/PHYSICS_HZ==meta["step_200_motion_s"]
    else:
        assert meta["step_200_motion_s"] is None
    if meta["end_reason"]=="source_retry_limit":
        assert len(plans[-1]["attempts"])==39 and not plans[-1]["success"]
    with np.load(folder/"trace.npz",allow_pickle=False) as data:
        assert all(len(data[k])==1+end//SUBSTEPS for k in FIELDS)
    return folder,meta,plans


def verify_prefix(base,obj):
    short=base/"runs/240s"/obj
    long=base/"runs/600s"/obj
    assert (long/"plans.jsonl").read_bytes().startswith((short/"plans.jsonl").read_bytes())
    with np.load(short/"trace.npz",allow_pickle=False) as a,np.load(long/"trace.npz",allow_pickle=False) as b:
        for k in FIELDS:
            np.testing.assert_array_equal(a[k],b[k][:len(a[k])],err_msg=f"AUDE checkpoint mismatch, {obj}/{k}")


def score_pair(base,obj,budget,common_tick,output):
    folder,meta,plans=audit_run(base,obj,budget)
    tick=meta["last_scored_tick"]
    native_parent=park_directory(obj,budget,meta["fixture_seed"])
    archived=read(native_parent/"score/metrics.json")
    native=native_parent/"native"
    park=read(native/"run.json")
    for a,p in (("initial_state_sha256","initial_sha256"),("model_sha256","model_sha256"),
                ("hand_sha256","robot_sha256"),("surface_sha256","offline_mesh_sha256")):
        assert meta[a]==park[p]
    assert park["signature"]["paced"] is False
    assert digest(native/"trace.npz")==park["trace_sha256"]==archived["signature"]["trace"]
    scorer_sha=digest(Path(metrics.__file__))
    assert archived["signature"]["metrics"]==scorer_sha
    target=output/"scores"/f"{budget}s"/obj
    target.mkdir(exist_ok=True,parents=True)
    signature=dict(aude=meta["hashes"],park=park["trace_sha256"],scorer=scorer_sha,
                   score_adapter=digest(Path(score_trace.__code__.co_filename)),analysis=digest(Path(__file__)),
                   common_tick=common_tick)
    receipt=target/"scores.json"
    if receipt.exists() and read(receipt)["signature"]==signature:
        return read(receipt)
    ref=metrics.Reference(FIXTURES/obj/"surface.obj")
    with np.load(folder/"trace.npz",allow_pickle=False) as z:
        start={k:z[k][0] for k in FIELDS}
        q=z["qpos"]
        aude_path=float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).sum())
    a=score_trace(folder/"trace.npz",start,[tick,common_tick],ref,target/"aude")
    p=score_trace(native/"trace.npz",start,[tick,common_tick,budget*TRACE_HZ],ref,target/"park")
    ref.neighbors.cache_clear()
    keys=("c25","c10","f5","valid_samples")
    error=max(abs(p[budget*TRACE_HZ][k]-archived["final"][k]) for k in keys)
    assert error<=2e-5
    with np.load(native/"trace.npz",allow_pickle=False) as z:
        q=z["qpos"][:tick+1]
        park_path=float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).sum())
    attempts=[t for r in plans for t in r["attempts"]]
    data=dict(signature=signature,object=obj,budget_s=budget,seed=meta["fixture_seed"],clock=CLOCK,
              matched_sim_s=tick/TRACE_HZ,actual_sim_s=meta["actual_sim_s"],end_reason=meta["end_reason"],
              completed_decisions=meta["completed_decisions"],published_exploration=sum(r["publish"] for r in plans[1:]),
              step_200_motion_s=meta["step_200_motion_s"],verified_frozen_handoffs=len(plans),
              total_sqp=len(attempts),failed_sqp=sum(not t["success"] for t in attempts),
              sqp_ms=distribution([t["solve_ms"] for t in attempts]),
              exploration_ms=distribution([r["plan_ms"] for r in plans[1:]]),
              solver_wall_s=sum(t["solve_ms"] for t in attempts)/1000,
              plan_wall_s=meta["completed_plan_wall_s"],acquisition_wall_s=meta["acquisition_wall_s"],
              aude_path_m=aude_path,park_path_m=park_path,archive_max_abs_error=error,
              matched=dict(aude=a[tick],park=p[tick]),common=dict(aude=a[common_tick],park=p[common_tick]))
    atomic_json(receipt,data)
    print(obj,budget,"matched",tick/TRACE_HZ,"s; C25, F@5",[(v["c25"],v["f5"]) for v in data["matched"].values()],flush=True)
    return data


def write_results(base,budgets,run_dir):
    paired=[]
    stats={}
    sections=[
      "# AUDE 与 PARK 按仿真运动时间配对的五物体实验",
      "240 秒和 600 秒均为 MuJoCo 物理执行时间。每 2 ms 执行一步，每 10 ms 留一帧。每次 AUDE 规划同步返回后才下发目标，"
      "求解期间 MuJoCo 的积分状态和时间都保持不变。动作执行、到位检查和接触保持期间正常计时。规划墙钟开销单独记录。",
      "采用相同 LEAP 手、场景、完整物理初态与公共评分器。AUDE 使用原 43 变量约束 SQP、串行差分、全量 GP 和失败重试。"
      "按本次时长实验要求，第 200 轮只做标记。作者公开配置的 200 是高层探索循环次数，单轮允许多次 SQP 尝试，初始化另计。"
      "若作者的求解失败终止条件触发，保留真实终点。"
      f" [作者的 200 轮配置](https://github.com/epfl-lasa/object_exploration/blob/{UPSTREAM}/src/main_exploration.m#L27) "
      f"[作者的探索循环](https://github.com/epfl-lasa/object_exploration/blob/{UPSTREAM}/src/run_problem.m#L438)",
      "同一物体的 AUDE 从冻结初态运行一次，先封存 240 秒的完整轨迹，再从相同物理和规划状态继续到 600 秒。"
      "两档分别与 PARK 的原生 240 秒、600 秒试次配对。五个物体并行开始采集，每个物体内部的求解按原顺序串行执行。"
      "墙钟耗时受当时机器负载影响。",
    ]
    for budget in budgets:
        records=[read(base/"scores"/f"{budget}s"/obj/"scores.json") for obj in OBJECTS]
        common_tick=records[0]["signature"]["common_tick"]
        assert all(r["signature"]["common_tick"]==common_tick for r in records)
        rows=[]
        for r in records:
            pair=r["matched"]
            x=dict(budget_s=budget,object=r["object"],seed=r["seed"],matched_sim_s=r["matched_sim_s"],
                   end_reason=r["end_reason"],decisions=r["completed_decisions"],published=r["published_exploration"],
                   step_200_motion_s=r["step_200_motion_s"],failed_sqp=r["failed_sqp"],sqp_calls=r["total_sqp"],
                   planning_wall_s=r["plan_wall_s"],verified_frozen_handoffs=r["verified_frozen_handoffs"])
            for key in ("c25","c10","f5","valid_samples","reconstruction_contacts","precision5","recall5"):
                for method in ("aude","park"):
                    x[method+"_"+key]=pair[method][key]
            x.update(aude_wrist_path_m=r["aude_path_m"],park_wrist_path_m=r["park_path_m"])
            rows.append(x)
        paired.extend(rows)
        fixed=[r for r in records if r["matched_sim_s"]==budget]
        def means(group,window):
            return {method+"_"+k:float(np.mean([r[window][method][k] for r in group])) if group else None
                    for method in ("aude","park") for k in ("c25","f5","c10")}
        stats[budget]=dict(reached=[r["object"] for r in fixed],fixed_means=means(fixed,"matched"),
                           all_five_common_s=common_tick/TRACE_HZ,all_five_common_means=means(records,"common"),
                           checked_planning_handoffs=sum(r["verified_frozen_handoffs"] for r in records),
                           returned_exploration_decisions=sum(r["completed_decisions"] for r in records),
                           returned_sqp=sum(r["total_sqp"] for r in records),
                           objects_past_200=[r["object"] for r in records if r["completed_decisions"]>200],
                           archive_max_abs_error=max(r["archive_max_abs_error"] for r in records))
        sections += [f"## {budget} 秒运动预算",
            f"{len(fixed)}/5 个物体实际到达 {budget} 秒。表中每一行的两种方法评分均截止于同一个物理采样点。"
            "C25 为 25 mm 测地半径的实触覆盖率，F@5 为 5 mm 容差的表面重建 F 分数。"]
        table=["| 物体 | 配对仿真秒 | AUDE 决策 | 达到第 200 轮的仿真秒 | AUDE C25 | PARK C25 | AUDE F@5 | PARK F@5 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for x in rows:
            at="—" if x["step_200_motion_s"] is None else f"{x['step_200_motion_s']:g}"
            table.append(f"| {NAMES[x['object']]} | {x['matched_sim_s']:g} | {x['decisions']} | {at} | " +
                " | ".join(f"{100*x[k]:.2f}%" for k in ("aude_c25","park_c25","aude_f5","park_f5"))+" |")
        if fixed:
            m=stats[budget]["fixed_means"]
            table.append(f"| **满时长等权均值（{len(fixed)} 个）** | {budget} | | | "+
                " | ".join(f"{100*m[k]:.2f}%" for k in ("aude_c25","park_c25","aude_f5","park_f5"))+" |")
        sections.append("\n".join(table))
        sections.append(f"在这档窗口内逐次核对了 {stats[budget]['checked_planning_handoffs']} 次规划请求，"
                        "每一次求解期间的物理时钟增量均为 0 秒。"
                        f"PARK 满时长各项成绩与原归档的最大绝对差为 {stats[budget]['archive_max_abs_error']:.3g}。")
        if len(fixed)<len(records):
            m=stats[budget]["all_five_common_means"]
            sections.append(f"全部五物体共同可观测到 {common_tick/TRACE_HZ:g} 秒，此时 AUDE / PARK 的 C25 为 "
                            f"{m['aude_c25']:.2%} / {m['park_c25']:.2%}，F@5 为 {m['aude_f5']:.2%} / {m['park_f5']:.2%}。")
    sections += ["## 计时核验和复现",
        "每个规划请求都记录发起和返回物理步号，以及求解前后完整积分状态 SHA-256。两者逐条一致。初始四指接触、"
        "关节位姿和力通道与 PARK 原始第零帧一致。收到动作后，来源控制器的 1 秒首次到位检查、5 ms 轮询、20 秒超时"
        "在执行时钟上运行。不同物体各用一个配对初态。",
        "```powershell\npython -m aude_leap_reproduction.motion_clock --object coffee --seconds 600 --output runs/aude\n"
        "python -m aude_leap_reproduction.motion_compare --root runs/aude\n```",
        f"[逐物体配对数据](paired-scores.csv) · [数值摘要](summary.json) · [原生轨迹与求解记录]({run_dir}/) · [评分和网格](scores/)"]
    if (base/"resume-verification.json").exists():
        qa=read(base/"resume-verification.json")
        sections.append(f"从{NAMES[qa['object']]}已提交的状态恢复后，独立重算第 {qa['repeated_decision']} 个探索目标。"
                        "该轮所有尝试的目标、解、迭代及退出状态一致，后续实测位姿、触点、法向和力通道逐帧相同。"
                        " [恢复核验](resume-verification.json)")
    with (base/"paired-scores.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=paired[0])
        writer.writeheader()
        writer.writerows(paired)
    atomic_json(base/"summary.json",dict(clock=CLOCK,source_step_cap_enforced=False,outcomes=stats))
    (base/"REPORT.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget",type=int,choices=(240,600))
    parser.add_argument("--root",type=Path,default=DEST)
    args=parser.parse_args()
    # Keep the published scores and meshes immutable when replaying the archive.
    published = args.root.resolve() == DEST.resolve()
    output = args.root / "recomputed" if published else args.root
    for h in ([args.budget] if args.budget else [240,600]):
        common=min(read(args.root/"runs"/f"{h}s"/obj/"run.json")["last_scored_tick"] for obj in OBJECTS)
        for obj in OBJECTS:
            if h==600:
                verify_prefix(args.root,obj)
            score_pair(args.root,obj,h,common,output)
    available=[h for h in (240,600) if all((output/"scores"/f"{h}s"/obj/"scores.json").is_file() for obj in OBJECTS)]
    write_results(output, available, "../runs" if published else "runs")


if __name__=="__main__":
    main()
