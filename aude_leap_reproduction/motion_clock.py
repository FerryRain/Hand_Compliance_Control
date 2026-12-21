"""Collect AUDE trajectories with a frozen plant at every planning handoff."""
import argparse
import json
import pickle
import platform
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mujoco
import numpy as np
import scipy

from . import acquisition, control, fixtures, hand_quality, run as original_run, solver
from .fixtures import FIXTURES, OBJECTS, OUTPUT, ROOT, UPSTREAM, digest, load_trial
from .run import Policy


DEST = ROOT/"outputs/aude-leap-motion-clock"
PHYSICS_HZ = 500
TRACE_HZ = 100
SUBSTEPS = PHYSICS_HZ//TRACE_HZ
FIELDS = ("qpos","points_m","normals_outward","pad_valid","pad_force_n","region_load_n")
INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION
METHOD = "serial Python translation with frozen planning handoffs"
CLOCK = "physics execution only; zero MuJoCo steps and zero contact samples during planning"
CONTROL_STATE = ("target","sent","next_poll","first","reached","mid_clamp","clamps","trail",
                 "contact_positions","contact_forces","contact_live","normals","latest")


def atomic_json(path,value):
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(path)


class Trial:
    def __init__(self,obj,budget,dest):
        self.obj, self.budget, self.dest = obj,budget,dest
        self.work = dest/"work"/obj
        self.work.mkdir(exist_ok=True,parents=True)
        self.spec,(self.plant,self.data,hand,_,self.touch,_,_),case,mesh = load_trial(FIXTURES,obj)
        self.initial_sim = self.data.time
        self.ctrl = control.Control(self.plant,self.data,hand)
        self.policy = Policy(obj)
        self.steps = self.decisions = self.published = 0
        self.initial = self.fresh = self.ready = True
        self.sent_step = self.poll_step = None
        self.end_reason = None
        self.saved_wall = self.planning_wall = 0.
        self.round200_s = None
        manifest = json.loads((OUTPUT/"inputs/manifest.json").read_bytes())
        assert self.spec["integration_state"] == manifest["objects"][obj]["initial_state_sha256"]
        paths = [Path(m.__file__) for m in (fixtures,control,hand_quality,solver,acquisition,original_run)]
        paths += [Path(__file__),control.ROTATIONS,hand_quality.FILE,OUTPUT/"inputs"/f"{obj}.mat",OUTPUT/"inputs/leap.mat"]
        self.identity = dict(implementation=METHOD,upstream=UPSTREAM,clock=CLOCK,object=obj,
                             fixture_seed=self.spec["seed"],code={p.name:digest(p) for p in paths},
                             initial_state_sha256=self.spec["integration_state"],model_sha256=digest(case/"model.mjb"),
                             hand_sha256=digest(FIXTURES/"hand.mjb"),surface_sha256=digest(mesh))
        self.plan_file = self.work/"plans.jsonl"
        self.event_file = self.work/"attempts.jsonl"
        self.restart = self.work/"resume.pkl"
        has_checkpoint = self.restart.is_file()
        if not has_checkpoint and any(self.work.glob("*.npy")):
            raise FileExistsError(f"Uncommitted acquisition at {self.work}")
        self.traces = {}
        for key,array in zip(FIELDS,self.sample(self.touch)):
            path = self.work/(key+".npy")
            shape = (TRACE_HZ*budget+1,*array.shape)
            if has_checkpoint:
                mem = np.lib.format.open_memmap(path,"r+")
                if mem.shape != shape or mem.dtype != array.dtype:
                    raise ValueError(f"Resume trace mismatch for {path}")
            else:
                mem = np.lib.format.open_memmap(path,"w+",dtype=array.dtype,shape=shape)
            self.traces[key] = mem
        self.log = self.plan_file.open("a+b")
        self.events = self.event_file.open("a+b")
        self.started = perf_counter()
        if has_checkpoint:
            self.restore()
        else:
            self.record(self.touch)
            self.checkpoint()

    def sample(self,touch):
        return self.data.qpos,touch.points,touch.normals,touch.measured_heads,touch.forces,touch.loads

    def record(self,touch):
        tick = self.steps//SUBSTEPS
        for field,value in zip(FIELDS,self.sample(touch)):
            self.traces[field][tick] = value

    def physics_state(self):
        buffer = np.empty(mujoco.mj_stateSize(self.plant.model,INTEGRATION))
        mujoco.mj_getState(self.plant.model,self.data,buffer,INTEGRATION)
        return buffer

    def wall(self):
        return self.saved_wall+perf_counter()-self.started

    def checkpoint(self):
        """Persist only committed handoffs and physics; the large GP factor is reconstructible."""
        for mem in self.traces.values():
            mem.flush()
        self.log.flush()
        self.events.flush()
        gp = getattr(self.policy,"gp",None)
        state = dict(identity=self.identity,budget=self.budget,wall=self.wall(),physics=self.physics_state(),
                     trial={k:getattr(self,k) for k in ("steps","decisions","published","initial","fresh",
                          "ready","sent_step","poll_step","end_reason","planning_wall","round200_s")},
                     ctrl={k:getattr(self.ctrl,k) for k in CONTROL_STATE if hasattr(self.ctrl,k)},
                     policy={k:getattr(self.policy,k) for k in ("s","first_feedback","registered") if hasattr(self.policy,k)},
                     available=self.policy.cloud.available,
                     gp=None if gp is None else {k:v for k,v in vars(gp).items() if k not in ("L","alpha")},
                     plan_bytes=self.log.tell(),event_bytes=self.events.tell())
        temp = self.work/"resume.partial"
        with temp.open("wb") as stream:
            pickle.dump(state,stream,protocol=5)
        temp.replace(self.restart)
        atomic_json(self.work/"progress.json",dict(object=self.obj,motion_s=self.steps/PHYSICS_HZ,
                    decisions=self.decisions,published_including_initial=self.published,
                    wall_s=self.wall(),planning_wall_s=self.planning_wall,end_reason=self.end_reason,
                    gp_rows=0 if gp is None else len(gp.X)))

    def restore(self):
        # This private checkpoint is produced by this collector alongside its trace.
        with self.restart.open("rb") as stream:
            saved = pickle.load(stream)
        if saved["identity"] != self.identity or saved["budget"] != self.budget:
            raise ValueError("The saved run has a different method, fixture, code or horizon")
        self.saved_wall = saved["wall"]
        for key,value in saved["trial"].items():
            setattr(self,key,value)
        for key,value in saved["ctrl"].items():
            setattr(self.ctrl,key,value)
        for key,value in saved["policy"].items():
            setattr(self.policy,key,value)
        self.policy.cloud.available = saved["available"]
        if saved["gp"] is not None:
            gp = acquisition.Acquisition.__new__(acquisition.Acquisition)
            vars(gp).update(saved["gp"])
            gp.refit()
            self.policy.gp = gp
        mujoco.mj_setState(self.plant.model,self.data,saved["physics"],INTEGRATION)
        mujoco.mj_forward(self.plant.model,self.data)
        mujoco.mj_setState(self.plant.model,self.data,saved["physics"],INTEGRATION)
        np.testing.assert_array_equal(self.physics_state(),saved["physics"])
        for stream,offset in ((self.log,saved["plan_bytes"]),(self.events,saved["event_bytes"])):
            stream.seek(0,2)
            if stream.tell()<offset:
                raise IOError("Truncated committed journal")
            if stream.tell()>offset:
                # Preserve any interrupted, uncommitted tail before retrying that decision.
                stream.seek(offset)
                with (self.work/(Path(stream.name).name+f".interrupted-{stream.tell()}")).open("ab") as audit:
                    audit.write(stream.read())
                stream.truncate(offset)
            stream.seek(0,2)

    @staticmethod
    def append(stream,row):
        stream.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode("utf-8"))
        stream.flush()

    def plan(self):
        before = self.physics_state()
        state_digest = sha256(before.tobytes()).hexdigest()
        request_step = self.steps
        request_sim = float(self.data.time)
        decision = 0 if self.initial else self.decisions+1
        # The historical planner received its own copy through the process pipe.
        packet = {k:v.copy() for k,v in self.ctrl.snapshot().items()}
        def event(message):
            kind,value = message
            self.append(self.events,dict(decision=decision,step=self.steps,event=kind,
                    detail=value,session_wall_s=self.wall()))
        cmd,row = self.policy.plan(packet,self.initial,self.fresh,event)
        after = self.physics_state()
        if before.tobytes() != after.tobytes() or self.steps != request_step or self.data.time != request_sim:
            raise AssertionError("MuJoCo advanced during planning")
        self.planning_wall += row["plan_ms"]/1000
        row.update(decision=decision,request_step=request_step,completed_step=self.steps,
                   applied_step=self.steps if row["publish"] else None,
                   physics_time_before_s=request_sim,physics_time_after_s=self.data.time,
                   integration_before_sha256=state_digest,integration_after_sha256=sha256(after.tobytes()).hexdigest())
        self.append(self.log,row)
        if not self.initial:
            self.decisions += 1
            if self.decisions==200:
                self.round200_s = self.steps/PHYSICS_HZ
        if row["publish"]:
            self.ctrl.install(cmd)
            self.published += 1
            self.fresh = True
            self.ready = False
            self.sent_step = self.steps
            self.poll_step = self.steps+PHYSICS_HZ
        elif self.initial and row["exitflag"]<0:
            self.end_reason = "initial_negative_exitflag"
        elif not self.initial and not row["success"]:
            self.end_reason = "source_retry_limit"
        else:
            self.fresh = False
            self.ready = True
        self.initial = False
        self.checkpoint()

    def advance(self):
        self.ctrl.step()
        self.steps += 1
        if self.steps%SUBSTEPS==0:
            mujoco.mj_forward(self.plant.model,self.data)
            self.record(self.plant.measure(self.data))
        # Source ROS waits 1 s, polls at 5 ms, and can report a 20 s timeout.
        # Use the same durations on the execution clock. The next observable
        # 5 ms polling instant lies three 2 ms physical steps away.
        if self.steps >= self.poll_step:
            self.poll_step = self.steps+3
            self.ready = self.ctrl.reached or self.steps-self.sent_step>20*PHYSICS_HZ

    def publish(self,budget):
        folder = self.dest/"runs"/f"{budget}s"/self.obj
        if folder.exists():
            old=json.loads((folder/"run.json").read_bytes())
            if (old["last_physics_step"]!=self.steps or old["code"]!=self.identity["code"]
                    or any(digest(folder/k)!=v for k,v in old["hashes"].items())):
                raise ValueError(f"Existing result differs at {folder}")
            return
        folder.parent.mkdir(exist_ok=True,parents=True)
        ticks=self.steps//SUBSTEPS
        reason=self.end_reason or "budget"
        assert abs(self.data.time-self.initial_sim-self.steps/PHYSICS_HZ)<1e-7
        if reason=="budget":
            assert self.steps==budget*PHYSICS_HZ
        with TemporaryDirectory(dir=folder.parent) as temp:
            stage=Path(temp)/"run"
            stage.mkdir()
            np.savez_compressed(stage/"trace.npz",**{k:a[:ticks+1] for k,a in self.traces.items()})
            for src in (self.plan_file,self.event_file):
                (stage/src.name).write_bytes(src.read_bytes())
            raw = ("trace.npz","plans.jsonl","attempts.jsonl")
            record=dict(**self.identity,budget_s=budget,last_physics_step=self.steps,last_scored_tick=ticks,
                    actual_sim_s=self.steps/PHYSICS_HZ,end_reason=reason,completed_decisions=self.decisions,
                    published=self.published,step_200_motion_s=self.round200_s,source_step_cap_enforced=False,
                    contact_packet="source contact_view/ncon; pre-torque contact and post-torque feedback",
                    physics_hz=PHYSICS_HZ,score_hz=TRACE_HZ,motion_clock_during_solve_s=0,
                    acquisition_wall_s=self.wall(),completed_plan_wall_s=self.planning_wall,
                    physical_limit_corrections=self.ctrl.clamps,python=platform.python_version(),
                    scipy=scipy.__version__,mujoco=mujoco.__version__,
                    hashes={k:digest(stage/k) for k in raw})
            atomic_json(stage/"run.json",record)
            stage.rename(folder)
        print(self.obj,budget,"s window",record["actual_sim_s"],"motion s",reason,self.decisions,"decisions",flush=True)

    def collect(self):
        horizons=sorted({min(240,self.budget),self.budget})
        try:
            for h in horizons:
                existing = self.dest/"runs"/f"{h}s"/self.obj/"run.json"
                if self.steps>h*PHYSICS_HZ:
                    if not existing.exists():
                        raise IOError(f"Missing committed checkpoint at {h}s")
                    continue
                while self.steps<h*PHYSICS_HZ and not self.end_reason:
                    if self.ready:
                        self.plan()
                    else:
                        self.advance()
                self.publish(h)
                self.checkpoint()
        finally:
            self.log.close()
            self.events.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object",choices=OBJECTS,required=True)
    parser.add_argument("--seconds",type=int,default=600)
    parser.add_argument("--output",type=Path,default=DEST)
    args=parser.parse_args()
    if args.seconds<=0:
        parser.error("seconds must be positive")
    Trial(args.object,args.seconds,args.output).collect()
