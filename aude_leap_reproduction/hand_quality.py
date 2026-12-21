"""LEAP version of sampleManipulabilityMap.m and trainMetricModelsOfSamples.m."""
from io import BytesIO
import json
import subprocess

import mujoco
import numpy as np
from scipy.io import loadmat
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

from .fixtures import DIGITS, FIXTURES, OUTPUT, ROOT, SOURCE_JOINTS, UPSTREAM, digest, head_centers, load_trial


FILE = OUTPUT/"inputs/leap-quality.npz"


def archived_mat(filename, names):
    data = subprocess.check_output(["git","-C",str(ROOT/".tmp/acitive-02-aude-upstream"),
                                   "show",f"{UPSTREAM}:database/hand_model/{filename}"])
    return loadmat(BytesIO(data),variable_names=names,simplify_cells=True)


def sample(hand,finger,author):
    old=archived_mat(f"F{finger+1}L5_FeatureModel.mat",["jointAngles"])["jointAngles"]
    order=SOURCE_JOINTS.reshape(4,4)[finger]
    limits=hand.limits[order]
    axes=[]
    for j in range(4):
        saved=old[(10**j)*np.arange(10),j]
        noise=saved-np.linspace(author["lb"][j],author["ub"][j],10)
        axes.append(np.linspace(*limits[j],10)+noise)
    grid=np.column_stack([g.ravel(order="F") for g in np.meshgrid(*axes,indexing="ij")])
    data=mujoco.MjData(hand.model)
    data.qpos[:7]=[0,0,0,1,0,0,0]
    center=head_centers(hand)[0][DIGITS[finger]]
    body=hand.tip_bodies[DIGITS[finger]]
    xyz=np.empty((len(grid),3))
    omega=np.empty(len(grid))
    jac=np.empty((3,hand.model.nv))
    for i,angles in enumerate(grid):
        data.qpos[hand.q[order]]=angles
        mujoco.mj_forward(hand.model,data)
        p=data.xpos[body]+data.xmat[body].reshape(3,3)@center
        xyz[i]=p*1000
        mujoco.mj_jac(hand.model,data,jac,None,p,body)
        J=1000*jac[:,hand.dof[order]]
        omega[i]=np.sqrt(np.linalg.det(J@J.T))
    boundary=xyz[ConvexHull(xyz).vertices]
    iso=np.empty(len(grid))
    for i,p in enumerate(xyz):
        distances=cdist(p[None],boundary)[0]
        iso[i]=distances.min()/distances.max()
    return grid,iso,omega


def fit(X,values):
    y=values/values.max()
    sigma_y=y.std(ddof=1)
    floor=.01*sigma_y
    start=sigma_y/np.sqrt(2.)
    initial=np.log([X.std(axis=0,ddof=1).mean(),start,start-floor])
    def likelihood(z):
        ell,sf,excess=np.exp(z)
        noise=floor+excess
        distances=cdist(X,X,metric="sqeuclidean")
        kernel=sf**2*np.exp(-distances/(2*ell**2))
        factor=cho_factor(kernel+noise**2*np.eye(len(X)),lower=True)
        alpha=cho_solve(factor,y)
        diff=cho_solve(factor,np.eye(len(X)))-np.outer(alpha,alpha)
        value=.5*(y@alpha)+np.log(np.diag(factor[0])).sum()+.5*len(X)*np.log(2*np.pi)
        gradient=np.array([.5*np.sum(diff*kernel*distances)/ell**2,
                           np.sum(diff*kernel),noise*excess*np.trace(diff)])
        return value,gradient
    # fitrgp's documented default for the exact model is quasi-Newton. SciPy's
    # BFGS has its own line search and termination; retain the exit message.
    fit=minimize(likelihood,initial,jac=True,method="BFGS")
    if not np.isfinite(fit.fun) or (not fit.success and np.max(abs(fit.jac))>.01):
        raise RuntimeError(f"Hand calibration did not converge: {fit.message}, gradient {fit.jac}")
    ell,sf,excess=np.exp(fit.x)
    noise=floor+excess
    K=sf**2*np.exp(-cdist(X,X,metric="sqeuclidean")/(2*ell**2))
    coefficients=np.linalg.solve(K+noise**2*np.eye(len(X)),y)
    return ell,sf**2*coefficients,dict(fit_exit=str(fit.message),noise=float(noise),
        length=float(ell),signal=float(sf),gradient_norm=float(np.max(abs(fit.jac))))


def main():
    _,(_,_,hand,_,_,_,_),_,_=load_trial(FIXTURES,"pear")
    original=archived_mat("AllegroHandLeft_model.mat",["hand"])["hand"]
    indices=np.floor(np.random.RandomState(5489).random_sample(1000)*10000).astype(int)
    centers,coeff,scales=[],[],[]
    checks={}
    for i,label in enumerate(("thumb","long_finger")):
        grid,iso,omega=sample(hand,i,original["F"][i])
        X=grid[indices]
        centers.append(X)
        l,c=[],[]
        for term,y in (("isotropy",iso),("manipulability",omega)):
            ell,weights,receipt=fit(X,y[indices])
            l.append(ell)
            c.append(weights)
            checks[f"{label}_{term}"]=receipt
        scales.append(l)
        coeff.append(c)
    # As in the source, the three kinematically identical long fingers share
    # the same model. Rigid changes in finger base do not affect either index.
    long_limits=hand.limits[SOURCE_JOINTS[4:]].reshape(3,4,2)
    np.testing.assert_array_equal(long_limits,np.broadcast_to(long_limits[0],long_limits.shape))
    FILE.parent.mkdir(parents=True,exist_ok=True)
    np.savez(FILE,centers=centers,coeff=coeff,ell=scales,indices=indices,robot_sha=digest(FIXTURES/"hand.mjb"))
    (FILE.parent/"calibration.json").write_text(json.dumps(dict(terms=checks,training_rows=1000,
        unique_rows=len(np.unique(indices)),source_training_jitter="Allegro archive per joint and sample",
        fit_backend="SciPy BFGS in place of fitrgp",file_sha256=digest(FILE)),indent=2),encoding="utf-8")
    print("Calibrated the thumb and shared long-finger GP models.",flush=True)


if __name__=="__main__":
    main()
