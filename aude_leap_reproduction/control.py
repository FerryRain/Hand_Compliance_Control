"""No-arm source controller on the saved MuJoCo LEAP plant."""
import importlib.util
from time import perf_counter

import mujoco
import numpy as np
from .fixtures import DIGITS, ROOT, SOURCE_JOINTS, head_centers


ROTATIONS=ROOT/".tmp/acitive-02-aude-upstream/mujoco_sim/include/rotations.py"
def load_rotations():
    # Only acquisition requires the upstream implementation. Scoring uses stored poses.
    from hashlib import sha256

    # Git checkouts may have LF or CRLF. Verify the upstream blob in LF form.
    expected = "998f86e5f82d37223bfb44128a8ae758d4028d5195c651068b29fd63eaf778c4"
    raw = ROTATIONS.read_bytes() if ROTATIONS.is_file() else b""
    if sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise RuntimeError("Install the pinned AUDE rotations.py as described in data/swift/README.md")
    spec = importlib.util.spec_from_file_location("aude_upstream_rotations", ROTATIONS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Control:
    def __init__(self,plant,data,hand):
        self.rot = load_rotations()
        self.plant,self.data,self.hand=plant,data,hand
        self.fk=mujoco.MjData(hand.model)
        self.active_bodies=plant.tip_bodies[DIGITS]
        self.tip_centers=head_centers(hand)[0][DIGITS]
        self.wrench=np.zeros(6)
        self.normals=np.zeros((4,3))
        self.limits=plant.limits[SOURCE_JOINTS].copy()
        for j in (5,6,7,9,10,11,13,14,15):
            self.limits[j]=[max(self.limits[j,0],.1),min(self.limits[j,1],1.3)]
        self.rest=np.array([.5,.4,.4,.4,0,.3,.3,.3,0,.3,.3,.3,0,.3,.3,.3])
        self.sent=None
        self.next_poll=None
        self.first=True
        self.reached=False
        self.mid_clamp=False
        self.clamps=0
        self.trail=[[] for _ in range(4)]
        self.contact_positions=np.zeros((4,3))
        self.contact_forces=np.zeros(4)
        self.contact_live=np.zeros(4,dtype=bool)
        model=plant.model
        assert model.nu==16 and np.isclose(model.opt.timestep,.002)
        np.testing.assert_array_equal(model.jnt_dofadr[model.actuator_trnid[:,0]],plant.dof)
        np.testing.assert_allclose(model.actuator_gear[:,0],1.)
        data.ctrl[:]=data.actuator_force
        model.actuator_gainprm[:]=0
        model.actuator_gainprm[:,0]=1
        model.actuator_biasprm[:]=0
        model.actuator_ctrllimited[:]=0
        live,points,_,tips=self.feedback()
        self.remember(live,points,tips)

    def centers(self,data,bodies):
        return data.xpos[bodies]+np.einsum("fij,fj->fi",data.xmat[bodies].reshape(4,3,3),self.tip_centers)

    def feedback(self):
        d,p=self.data,self.plant
        # contact_view recomputes exploration_contact only inside its ncon branch.
        # A listed pair remains a contact even with zero constraint force.
        if d.ncon:
            grouped=[[] for _ in range(4)]
            for k,c in enumerate(d.contact):
                a,b=int(c.geom1),int(c.geom2)
                if a in p.pad_index and b in p.objects:
                    digit,sign=p.pad_index[a],1.
                elif b in p.pad_index and a in p.objects:
                    digit,sign=p.pad_index[b],-1.
                else:
                    continue
                mujoco.mj_contactForce(p.model,d,k,self.wrench)
                F=sign*c.frame.reshape(3,3).T@self.wrench[:3]
                grouped[digit].append(np.r_[c.pos,F])
            for i,physical in enumerate(DIGITS):
                self.contact_live[i]=bool(grouped[physical])
                if self.contact_live[i]:
                    mean=np.mean(grouped[physical],axis=0)
                    self.contact_positions[i]=mean[:3]
                    self.contact_forces[i]=np.linalg.norm(mean[3:])
                else:
                    self.contact_forces[i]=0.
        live=self.contact_live.copy()
        points=self.contact_positions.copy()
        tips=self.centers(self.data,self.active_bodies)
        for i in range(4):
            if live[i]:
                v=tips[i]-points[i]
                self.normals[i]=v/(np.linalg.norm(v)+1e-10)
            else:
                points[i]=tips[i]
        return live,points,self.contact_forces.copy(),tips

    def remember(self,live,points,tips):
        root=self.plant.model.jnt_bodyid[0]
        self.latest=dict(pose=np.r_[self.data.xpos[root],self.data.xquat[root]],
            joints=self.data.qpos[self.plant.q[SOURCE_JOINTS]].copy(),live=live.copy(),
            points=points.copy(),centers=tips.copy(),normals=self.normals.copy())

    def snapshot(self):
        trail=[lst for lst in self.trail if lst]
        return dict(**self.latest,segment=np.vstack(trail) if trail else np.empty((0,3)))

    def install(self,command):
        self.target=command.copy()
        self.sent=perf_counter()
        self.next_poll=self.sent+1.
        self.trail=[[] for _ in range(4)]
        self.reached=False

    def arrival(self):
        if self.sent is None:
            return True
        now=perf_counter()
        if now<self.next_poll:
            return False
        self.next_poll=now+.005
        return self.reached or now-self.sent>20.

    def step(self):
        p,d=self.plant,self.data
        m=p.model
        qid=p.q[SOURCE_JOINTS]
        dof=p.dof[SOURCE_JOINTS]
        xd,qd=self.target[:3],self.target[3:7].copy()
        if not self.mid_clamp:
            if self.first:
                d.mocap_pos[p.driver]=xd
                d.mocap_quat[p.driver]=qd
                self.first=False
            else:
                x=d.mocap_pos[p.driver].copy()
                q=d.mocap_quat[p.driver].copy()
                if q[0]<0:
                    q=-q
                if qd[0]<0:
                    qd=-qd
                dx=-.27*(x-xd)/(np.linalg.norm(x-xd)+.002)
                b=9./(self.rot.ori_dis(q,qd)+np.pi/180)
                w=-b*self.rot.log(self.rot.quat_mul(q,self.rot.quat_conjugate(qd)))
                d.mocap_pos[p.driver]=x+.002*dx
                d.mocap_quat[p.driver]=self.rot.quat_mul(self.rot.axisangle2quat(.002*w),q)
                if np.linalg.norm(d.qvel[:3])<.009 and np.linalg.norm(xd-x)<.002:
                    self.reached=True
            qa=np.clip(d.qpos[qid],*self.limits.T)
            if np.any(d.qpos[qid]!=qa):
                d.qpos[qid]=qa
                mujoco.mj_step(m,d)
                self.mid_clamp=True
                self.clamps+=1
                return
        self.mid_clamp=False
        mujoco.mj_forward(m,d)
        live,points,forces,tips=self.feedback()
        qh=np.clip(self.target[7:],*self.limits.T)
        self.fk.qpos[:3]=d.mocap_pos[p.driver]
        self.fk.qpos[3:7]=d.mocap_quat[p.driver]
        self.fk.qpos[self.hand.q[SOURCE_JOINTS]]=qh
        mujoco.mj_kinematics(self.hand.model,self.fk)
        targets=self.centers(self.fk,self.hand.tip_bodies[DIGITS])
        F=np.zeros(16)
        for i,body in enumerate(self.active_bodies):
            if live[i] and (not self.trail[i] or np.linalg.norm(self.trail[i][-1]-points[i])>.005):
                self.trail[i].append(points[i].copy())
            error=targets[i]-tips[i]
            if live[i]:
                error-=np.dot(self.normals[i],error)*self.normals[i]
                Fd=-.5 if forces[i]>.5 else .2
            else:
                Fd=.5
            full=np.empty((3,m.nv))
            mujoco.mj_jac(m,d,full,None,tips[i],body)
            J=full[:,dof]
            F+=J.T@(10*error-.01*(full@d.qvel))
            F+=J.T@(-Fd*self.normals[i])
            N=np.eye(16)-J.T@np.linalg.solve(J@J.T+1e-10*np.eye(3),J)
            acc=.004*(self.rest-d.qpos[qid])-.000008*d.qvel[dof]
            F+=N@acc
        tau=d.qfrc_bias[dof]+F
        limits=np.array([320.,320.,176.,176.,110.,40.,40.])/2
        tau[:7]=np.clip(tau[:7],-limits,limits)
        d.ctrl[SOURCE_JOINTS]=tau
        mujoco.mj_step(m,d)
        # The ROS packet uses the contacts already read for the torque law,
        # the joint state after send_torque, and the currently published site frames.
        self.remember(live,points,self.centers(d,self.active_bodies))
