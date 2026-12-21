"""Serial translation of the published Type-11 wrist/finger SQP problem."""
from itertools import permutations
from math import exp
from time import perf_counter

import mujoco
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .fixtures import DIGITS, FIXTURES, OUTPUT, SOURCE_JOINTS, digest, head_centers
from .hand_quality import FILE


class Cloud:
    def __init__(self,obj):
        data=loadmat(OUTPUT/"inputs"/f"{obj}.mat",simplify_cells=True)
        self.origin_m=data["author_frame_origin_world_m"].astype(float)
        self.truth=data["author_point_cloud_m"].astype(float)*1000
        self.available=self.truth.copy()
        self.low=self.truth.min(0)-200
        self.high=self.truth.max(0)+200
        self.center=(self.low+self.high)/2

    def project(self,current,virtual):
        while len(self.available):
            points=[]
            for goal in virtual:
                ds=cdist(goal[None],self.available)[0]
                points.append(self.available[np.argmin(ds)])
            nearest=np.array(points)
            best_error=np.inf
            for permutation in permutations((3,2,1,0)):
                ordered=nearest[list(permutation)]
                error=np.linalg.norm(current-ordered,ord=2)
                if error<best_error:
                    best_error=error
                    targets=ordered
            if np.linalg.norm(current-targets,ord=2)>10:
                return targets
            for p in targets:
                self.available=self.available[~np.all(self.available==p,axis=1)]
        raise RuntimeError("The authors' target-selection loop exhausted the cloud")


class Hand:
    def __init__(self,robot):
        self.h=robot
        self.data=mujoco.MjData(robot.model)
        self.data.qpos[:7]=[0,0,0,1,0,0,0]
        self.bodies=robot.tip_bodies[DIGITS]
        self.joints=robot.model.dof_jntid[robot.dof].reshape(4,4)[DIGITS]
        local_center,radius=head_centers(robot)
        self.center=local_center[DIGITS]
        self.radius=radius[DIGITS]*1000
        self.axis=robot.head_axes[DIGITS]
        radial=np.cross(robot.model.jnt_axis[self.joints[:,3]],self.axis)
        self.radial=radial/np.linalg.norm(radial,axis=1,keepdims=True)
        self.binormal=np.cross(self.axis,self.radial)
        shape=loadmat(OUTPUT/"inputs/leap.mat",simplify_cells=True)
        self.link_radius=np.column_stack((self.radius,shape["middle_radius_mm"]))
        self.limits=robot.limits[SOURCE_JOINTS].copy()
        flex=[0,2,3,5,6,7,9,10,11,13,14,15]
        for j in flex:
            self.limits[j,0]=max(self.limits[j,0],0)+np.deg2rad(10)
            self.limits[j,1]=min(self.limits[j,1],np.pi/2)-np.deg2rad(30)
        self.natural=np.zeros(16)
        self.natural[flex]=self.limits[flex,0]
        with np.load(FILE) as f:
            if str(f["robot_sha"])!=digest(FIXTURES/"hand.mjb"):
                raise ValueError("LEAP calibration model mismatch")
            self.kernels=[]
            for digit in range(2):
                entries=[]
                for term in range(2):
                    training=np.c_[f["centers"][digit],f["coeff"][digit,term]].tolist()
                    entries.append((float(f["ell"][digit,term]),training))
                self.kernels.append(entries)

    def fk(self,q):
        data=self.data
        data.qpos[self.h.q[SOURCE_JOINTS]]=q
        mujoco.mj_kinematics(self.h.model,data)
        orientation=data.xmat[self.bodies].reshape(4,3,3)
        tips=1000*(data.xpos[self.bodies]+np.einsum("fij,fj->fi",orientation,self.center))
        return data.xanchor[self.joints]*1000,tips,orientation

    def objective(self,x):
        q=x[15:31]
        dq=q-self.natural
        joint=np.dot(dq**2,[1.1,1.5,1.2,1.3]+[1.5,1.1,1.2,1.3]*3)
        slack=np.dot(x[31:]**2,np.repeat([1.,2.,2.,2.],3)*4/7)
        quality=0.
        for f in range(4):
            a,b,c,d=map(float,q[4*f:4*f+4])
            for ell,training in self.kernels[0 if f==0 else 1]:
                prediction=0.
                for aa,bb,cc,dd,coef in training:
                    distance=(a-aa)**2+(b-bb)**2+(c-cc)**2+(d-dd)**2
                    prediction+=coef*exp(-distance/(2*ell**2))
                quality+=1./prediction
        return 2.5*joint+10.*slack+quality

    def contact_positions(self,x):
        anchors,tips,frames=self.fk(x[15:31])
        R=rotation(x[3:7])
        points=[]
        for i in range(4):
            phi=x[11+i]
            arc=self.radius[i]*(self.radial[i]*np.cos(phi)+self.binormal[i]*np.sin(phi))
            local=anchors[i,3]+x[7+i]*(tips[i]-anchors[i,3])+frames[i]@arc
            points.append(x[:3]+R@local)
        return np.array(points)

    def equalities(self,x,target):
        return np.r_[x[3:7]@x[3:7]-1,(self.contact_positions(x)-target).ravel()+x[31:]]

    def inequalities(self,x,old,roi):
        # MATLAB c <= 0. Only the SciPy adapter reverses this sign.
        anchors,tips,_=self.fk(x[15:31])
        R=rotation(x[3:7])
        result=[]
        for finger in range(4):
            delta=x[:3]+R@anchors[finger,0]-roi
            result.append(-np.dot(delta,delta))
        facing=-R[:,2]
        to_roi=roi-x[:3]
        result.append(.883-(facing@to_roi)**2/((facing@facing)*(to_roi@to_roi)))
        real=old@x[3:7]
        imag=old[0]*x[4:7]-x[3]*old[1:]-np.cross(old[1:],x[4:7])
        result.extend([np.dot(imag,imag)/real**2-.5774**2,.5-abs(x[3])])
        for finger in range(3):
            for link in range(2):
                a=anchors[finger,3-link]
                b=tips[finger] if link==0 else anchors[finger,3]
                y1=anchors[finger+1,3-link]
                y2=tips[finger+1] if link==0 else anchors[finger+1,3]
                minimum=1.5*(self.link_radius[finger,link]+self.link_radius[finger+1,link])
                for i in range(3):
                    y=y1+(y2-y1)*i/2
                    cross=np.cross(y-a,y-b)
                    result.append(minimum**2-(cross@cross)/np.dot(b-a,b-a))
        return np.asarray(result)


def rotation(q):
    w,x,y,z=q
    return np.array([[2*(w*w+x*x)-1,2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),2*(w*w+y*y)-1,2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),2*(w*w+z*z)-1]])


def difference(fn,x,lower,upper):
    # FiniteDifferenceStepSize and default TypicalX, in physical coordinates.
    # Each call computes a single point. Fixed bounds have a zero column.
    columns=[]
    shape=None
    for j in range(len(x)):
        if lower[j]==upper[j]:
            columns.append(None)
            continue
        h=.01*max(1.,abs(x[j]))
        plus=x.copy()
        minus=x.copy()
        if x[j]-h>=lower[j] and x[j]+h<=upper[j]:
            plus[j]+=h
            minus[j]-=h
        elif x[j]+h<=upper[j]:
            plus[j]+=h
        else:
            minus[j]=max(lower[j],x[j]-h)
        col=(fn(plus)-fn(minus))/(plus[j]-minus[j])
        columns.append(col)
        shape=np.shape(col)
    return np.asarray([np.zeros(shape) if c is None else c for c in columns]).T


class EvaluationBudget(Exception):
    pass


def solve(hand,cloud,pose,joints,alpha,phi,target):
    old=pose[3:7]/np.linalg.norm(pose[3:7])
    if old[0]<0:
        old=-old
    x0=np.r_[pose[:3],old,alpha,phi,joints,np.zeros(12)]
    lower=np.r_[cloud.low,np.full(4,-np.inf),np.ones(4),np.full(4,-np.pi/4),
                hand.limits[:,0],np.full(12,-np.inf)]
    upper=np.r_[cloud.high,np.full(4,np.inf),np.ones(4),np.full(4,np.pi/4),
                hand.limits[:,1],np.full(12,np.inf)]
    counts=dict(objective=0,ceq=0,c=0)
    last=x0.copy()
    iterations=0
    def objective(x):
        if counts["objective"]>=10000:
            raise EvaluationBudget
        counts["objective"]+=1
        return hand.objective(x)
    def equality(x):
        counts["ceq"]+=1
        return hand.equalities(x,target)
    def inequality(x):
        counts["c"]+=1
        return -hand.inequalities(x,old,cloud.center)
    def record(x):
        nonlocal last,iterations
        last=x.copy()
        iterations+=1
    def jac(fn):
        return lambda x:difference(fn,x,lower,upper)
    start=perf_counter()
    try:
        result=minimize(objective,x0,method="SLSQP",bounds=list(zip(lower,upper)),jac=jac(objective),
                        constraints=[dict(type="eq",fun=equality,jac=jac(equality)),
                                     dict(type="ineq",fun=inequality,jac=jac(inequality))],
                        callback=record,options=dict(ftol=.01,maxiter=10000))
        x=result.x
        status,message,iterations=int(result.status),str(result.message),int(result.nit)
        exitflag=1 if result.success else (0 if status==9 else -2)
    except EvaluationBudget:
        x=last
        status,message,exitflag=9,"MaxFunctionEvaluations=10000",0
    elapsed=(perf_counter()-start)*1000
    pts=hand.contact_positions(x)
    distances=[float(cdist(p[None],cloud.truth).min()) for p in pts]
    feasible_eq=float(max(abs(hand.equalities(x,target))))
    feasible_ineq=float(max(0.,max(hand.inequalities(x,old,cloud.center))))
    return x,dict(status=status,exitflag=exitflag,message=message,iterations=iterations,
        evaluations=counts.copy(),solve_ms=elapsed,objective=float(hand.objective(x)),equality_max=feasible_eq,
        inequality_violation=feasible_ineq,cloud_distance_mm=distances,target_mm=target.tolist(),
        success=exitflag>0,publish=exitflag>0 and max(distances)<=100)
