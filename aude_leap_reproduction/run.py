"""Run one serial Python Type-11 planner beside the independent MuJoCo plant."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import mujoco
import numpy as np
import scipy
from scipy.spatial.distance import cdist

from . import acquisition,control,fixtures,hand_quality,solver
from .fixtures import OUTPUT,OBJECTS,FIXTURES,SOURCE_JOINTS,UPSTREAM,digest,load_trial


class Policy:
    def __init__(self,obj):
        _,(_,_,robot,_,_,_,_),_,_=load_trial(FIXTURES,obj)
        self.hand=solver.Hand(robot)
        self.cloud=solver.Cloud(obj)
        self.s=None
        self.first_feedback=True

    def packet(self,s):
        s["pose"][:3]=(s["pose"][:3]-self.cloud.origin_m)*1000
        for key in ("points","centers","segment"):
            s[key]=(s[key]-self.cloud.origin_m)*1000
        return s

    def plan(self,packet,initial,fresh,send):
        started=perf_counter()
        if fresh:
            self.s=self.packet(packet)
        s=self.s
        pose,joints=s["pose"],s["joints"]
        if initial:
            current=np.array([self.cloud.truth[cdist(p[None],self.cloud.truth).argmin()] for p in s["centers"]])
            self.gp=acquisition.Acquisition(current)
            self.registered=current.copy()
            targets=current
            alpha=np.full(4,.5)  # The serialized author hand uses alp=.5, phi=0 before bound enforcement.
            phi=np.zeros(4)
        else:
            current=s["points"]
            self.gp.feedback(s,self.first_feedback,fresh)
            self.first_feedback=False
            direction=self.gp.direction(s["normals"])
            anchors,tips,_=self.hand.fk(joints)
            # solveForCylindricalCoordinates substitutes into HT_this itself.
            # In the source this symbolic link transform begins at the finger
            # base in palm coordinates; the palm transform is applied in generateSymbolicContacts.
            delta=current-anchors[:,3]
            with np.errstate(divide="ignore",invalid="ignore"):
                phi=np.arctan(delta[:,1]/delta[:,0])
            alpha=delta[:,2]/np.linalg.norm(tips-anchors[:,3],axis=1)
            targets=None
        attempts=[]
        for count in range(1,2 if initial else 40):
            if not initial:
                if count>1:
                    direction=self.gp.retry(direction,count)
                targets=self.cloud.project(current,current+50*direction)
            send(("attempt_started",count))
            x,info=solver.solve(self.hand,self.cloud,pose,joints,alpha,phi,targets)
            attempts.append(info)
            send(("attempt_finished",info))
            if info["success"]:
                break
        cmd=np.r_[x[:3]/1000+self.cloud.origin_m,x[3:7]/np.linalg.norm(x[3:7]),x[15:31]]
        return cmd,dict(initial=initial,attempts=attempts,x43=x.tolist(),source_pose=pose.tolist(),
            source_contacts_mm=current.tolist(),plan_ms=(perf_counter()-started)*1000,
            publish=info["publish"],success=info["success"],exitflag=info["exitflag"],
            cloud_remaining=len(self.cloud.available),gp_training_rows=len(self.gp.X))


def worker(pipe,obj):
    try:
        policy=Policy(obj)
        pipe.send(("ready",None))
        while True:
            request=pipe.recv()
            if request is None:
                return
            cmd,row=policy.plan(*request,pipe.send)
            pipe.send(("plan",(cmd,row)))
    except (EOFError,BrokenPipeError):
        pass
    except BaseException:
        pipe.send(("error",traceback.format_exc()))
    finally:
        pipe.close()


def run(obj,seconds,dest):
    if dest.exists():
        raise FileExistsError(dest)
    if seconds<=0:
        raise ValueError("A positive simulation duration is required")
    spec,(plant,data,hand,_,touch,_,_),case,mesh=load_trial(FIXTURES,obj)
    manifest=json.loads((OUTPUT/"inputs/manifest.json").read_bytes())
    assert manifest["upstream"]==UPSTREAM
    assert manifest["objects"][obj]["initial_state_sha256"]==spec["integration_state"]
    assert manifest["hand_sha256"]==digest(FIXTURES/"hand.mjb")
    paths=[Path(x.__file__) for x in (fixtures,solver,acquisition,control,hand_quality)]
    paths.extend([Path(__file__),control.ROTATIONS,hand_quality.FILE,OUTPUT/"inputs"/f"{obj}.mat",
                  OUTPUT/"inputs/leap.mat"])
    code_hashes={p.name:digest(p) for p in paths}
    ctrl=control.Control(plant,data,hand)
    fields=("qpos","points_m","normals_outward","pad_valid","pad_force_n","region_load_n")
    def sample(t):
        return data.qpos,t.points,t.normals,t.measured_heads,t.forces,t.loads
    tr={k:np.empty((100*seconds+1,*v.shape),dtype=v.dtype) for k,v in zip(fields,sample(touch))}
    def record(tick,t):
        for k,v in zip(fields,sample(t)):
            tr[k][tick]=v
    record(0,touch)
    ctx=mp.get_context("spawn")
    pipe,other=ctx.Pipe()
    proc=ctx.Process(target=worker,args=(other,obj),daemon=True)
    proc.start()
    other.close()
    steps=tick=decisions=published=0
    initial=True
    ready=True
    pending=False
    fresh=True
    reason="budget"
    initial_sim=data.time
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary:
        stage=Path(temporary)/"run"
        stage.mkdir()
        try:
            typ,value=pipe.recv()
            if typ!="ready":
                raise RuntimeError(value)
            begin=perf_counter()
            with (stage/"plans.jsonl").open("w",encoding="utf-8") as logs:
                def save(r):
                    logs.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
                    logs.flush()
                while steps<500*seconds:
                    if ready and not pending:
                        if not initial and decisions>=200:
                            reason="author_200_steps"
                            break
                        request_step=steps
                        request_wall=perf_counter()
                        completed_attempts=[]
                        attempt_number=0
                        pipe.send((ctrl.snapshot(),initial,fresh))
                        pending=True
                        ready=False
                    if pending and (pipe.poll() or ctrl.sent is None):
                        typ,value=pipe.recv()
                        if typ=="error":
                            raise RuntimeError(value)
                        if typ=="attempt_finished":
                            completed_attempts.append(value)
                        elif typ=="attempt_started":
                            attempt_number=value
                        elif typ=="plan":
                            cmd,row=value
                            pending=False
                            assert len(completed_attempts)==len(row["attempts"])
                            row.update(request_step=request_step,completed_step=steps,
                                       applied_step=steps if row["publish"] else None)
                            save(row)
                            if not initial:
                                decisions+=1
                            if row["publish"]:
                                ctrl.install(cmd)
                                published+=1
                                fresh=True
                            elif not initial and not row["success"]:
                                reason="source_retry_limit"
                                break
                            elif initial and row["exitflag"]<0:
                                reason="initial_negative_exitflag"
                                break
                            else:
                                ready=True
                                fresh=False
                            initial=False
                    if ctrl.sent is None:
                        continue  # the source plant waits for its first goal
                    if not pending and not ready:
                        ready=ctrl.arrival()
                    ctrl.step()
                    steps+=1
                    if steps%5==0:
                        tick=steps//5
                        mujoco.mj_forward(plant.model,data)
                        record(tick,plant.measure(data))
                        if tick%6000==0:
                            print(obj,tick/100,"sim s,",decisions,"completed decisions",flush=True)
                if pending:
                    save(dict(initial=initial,request_step=request_step,completed_step=None,applied_step=None,
                              censored_at_step=steps,observed_wall_ms=(perf_counter()-request_wall)*1000,
                              attempts=completed_attempts,last_announced_attempt=attempt_number))
                wall=perf_counter()-begin
        finally:
            if proc.is_alive():
                if pending:
                    proc.terminate()  # task horizon. Never issue or time a counterfactual completion.
                else:
                    pipe.send(None)
            proc.join()
            pipe.close()
        assert abs((data.time-initial_sim)-.002*steps)<1e-7
        assert np.isfinite(tr["qpos"][:tick+1]).all()
        np.savez_compressed(stage/"trace.npz",**{k:v[:tick+1] for k,v in tr.items()})
        run_info=dict(object=obj,budget_s=seconds,fixture_seed=spec["seed"],last_scored_tick=tick,
            actual_sim_s=steps*.002,end_reason=reason,completed_decisions=decisions,published=published,
            solver_backend="scipy.optimize.minimize(method='SLSQP'), ftol=.01",implementation="serial Python translation",
            wall_s=wall,physical_limit_corrections=ctrl.clamps,upstream=UPSTREAM,
            python=platform.python_version(),scipy=scipy.__version__,mujoco=mujoco.__version__,
            planner_rng="MATLAB rng(0,twister)",contact_packet="source contact_view/ncon; pre-torque contact and post-torque feedback",
            initial_state_sha256=spec["integration_state"],model_sha256=digest(case/"model.mjb"),
            hand_sha256=digest(FIXTURES/"hand.mjb"),surface_sha256=digest(mesh),
            hashes={f:digest(stage/f) for f in ("trace.npz","plans.jsonl")},code=code_hashes)
        (stage/"run.json").write_text(json.dumps(run_info,indent=2),encoding="utf-8")
        stage.rename(dest)
    print(obj,reason,steps*.002,"sim s,",decisions,"decisions",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object",choices=OBJECTS)
    parser.add_argument("--seconds",type=int,default=600)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.out and not args.object:
        parser.error("--out requires --object")
    for obj in (args.object,) if args.object else OBJECTS:
        run(obj,args.seconds,args.out or OUTPUT/"runs"/obj)
