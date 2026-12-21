"""Export only the LEAP kinematic chain and the five registered PARK starting states."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import subprocess

import mujoco
import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial.transform import Rotation
import trimesh

from Module.palmreach6.__main__ import FIXTURES
from Module.acitive_02.route_free_inputs import OBJECTS, load_trial
from Module.wrist_active.aude_hand_metrics import head_centers
from PARK.core.common import digest


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/"outputs/aude-leap-reproduction"
UPSTREAM = "d89a6941fec699768e64fb6acc07439ab822e59f"
DIGITS = np.array([3,0,1,2])   # thumb, index, middle, ring
SOURCE_JOINTS = np.array([13,12,14,15,1,0,2,3,5,4,6,7,9,8,10,11])


def object_cloud(vertices, rotate_bunny=False):
    """plyFiles2PointCloud.m: 2 mm grid averages, MATLAB cell order, then its origin shift."""
    points = np.asarray(vertices,dtype=np.float64)
    low, high = points.min(0),points.max(0)
    bins = np.floor((points-low)/.002).astype(np.int64)
    cells = {}
    for key,p in zip(bins,points):
        cells.setdefault(tuple(key),[]).append(p)
    ordered = sorted(cells,key=lambda k:(k[2],k[1],k[0]))
    cloud = np.asarray([np.mean(cells[k],axis=0) for k in ordered],dtype=np.float32)
    if rotate_bunny:
        cloud = cloud[:,[0,2,1]] * np.array([1,-1,1],dtype=np.float32)
    offset = np.r_[(low[:2]+high[:2])*.5,low[2]].astype(np.float32)
    return cloud-offset, offset


def check_object_archives():
    upstream=ROOT/".tmp/acitive-02-aude-upstream"
    def read_source(name):
        data=subprocess.check_output(["git","-C",str(upstream),"show",
            f"{UPSTREAM}:database/experimental_objects/{name}"])
        return BytesIO(data)
    result={}
    for name in ("finger_tip","bunny"):
        vertices=trimesh.load(read_source(name+".ply"),file_type="ply",process=False).vertices
        expected=loadmat(read_source(name+".mat"),variable_names=["pointCloud"])["pointCloud"]
        actual,_=object_cloud(vertices,rotate_bunny=name=="bunny")
        np.testing.assert_allclose(actual,expected,rtol=0,atol=4e-8)
        result[name]=dict(vertices=len(actual),max_abs_coordinate_m=float(np.max(abs(actual-expected))))
    return result


def kinematic_parameters(hand):
    model = hand.model
    data = mujoco.MjData(model)
    data.qpos[:7] = [0.,0.,0.,1.,0.,0.,0.]
    if np.any(model.qpos0[hand.q]):
        raise ValueError("Expected LEAP's zero home angle convention")
    mujoco.mj_forward(model,data)
    joints = model.dof_jntid[hand.dof].reshape(4,4)[DIGITS]
    bodies = hand.tip_bodies[DIGITS]
    centers, radii = head_centers(hand)
    axis_local = hand.head_axes[DIGITS]
    radial_local = np.cross(model.jnt_axis[joints[:,3]],axis_local)
    radial_local /= np.linalg.norm(radial_local,axis=1,keepdims=True)
    orientation = data.xmat[bodies].reshape(4,3,3)
    apply = lambda v: np.einsum("fij,fj->fi",orientation,v)
    middle_radii = []
    for parent in model.body_parentid[bodies]:
        ids = np.flatnonzero((model.geom_bodyid==parent)&(model.geom_contype>0))
        middle_radii.append(min(model.geom_aabb[ids[0],3:]))
    return dict(hinge_axis_home=data.xaxis[joints].copy(),hinge_origin_home_mm=1000*data.xanchor[joints],
                tip_center_home_mm=1000*(data.xpos[bodies]+apply(centers[DIGITS])),
                tip_length_axis_home=apply(axis_local),tip_radial_home=apply(radial_local),
                pad_radius_mm=1000*radii[DIGITS],middle_radius_mm=1000*np.array(middle_radii),
                limits_source_rad=hand.limits[SOURCE_JOINTS].copy(),
                chain_to_source_index1=(np.argsort(SOURCE_JOINTS)[np.arange(16).reshape(4,4)[DIGITS]]+1))


def check_chain(hand,fields):
    """Independently apply serial hinge transforms to the exported model."""
    data = mujoco.MjData(hand.model)
    data.qpos[:7]=[0.,0.,0.,1.,0.,0.,0.]
    centers,_ = head_centers(hand)
    largest = 0.
    rng=np.random.default_rng(163)
    for _ in range(8):
        data.qpos[hand.q]=rng.uniform(*hand.limits.T)
        mujoco.mj_forward(hand.model,data)
        angles=data.qpos[hand.q][SOURCE_JOINTS]
        for i,finger in enumerate(DIGITS):
            R=np.eye(3)
            t=np.zeros(3)
            for origin,axis,idx in zip(fields["hinge_origin_home_mm"][i],fields["hinge_axis_home"][i],
                                        fields["chain_to_source_index1"][i]-1):
                turn=Rotation.from_rotvec(axis*angles[idx]).as_matrix()
                t+=R@(origin-turn@origin)
                R=R@turn
            point=R@fields["tip_center_home_mm"][i]+t
            body=hand.tip_bodies[finger]
            reference=1000*(data.xpos[body]+data.xmat[body].reshape(3,3)@centers[finger])
            largest=max(largest,float(np.linalg.norm(point-reference)))
    if largest>1e-7:
        raise ValueError(f"LEAP serial hinge FK differs from MuJoCo by {largest} mm")
    return largest


def main():
    folder = OUTPUT/"inputs"
    folder.mkdir(parents=True,exist_ok=True)
    manifest = dict(upstream=UPSTREAM,hand_sha256=digest(FIXTURES/"hand.mjb"),
                    object_cloud_archive_checks=check_object_archives(),objects={})
    for obj in OBJECTS:
        spec,(_,data,hand,_,touch,state,_),case,mesh = load_trial(FIXTURES,obj)
        assert digest(mesh)==spec["surface.obj"] and digest(case/"model.mjb")==spec["model.mjb"]
        assert sha256(state.tobytes()).hexdigest()==spec["integration_state"]
        for budget in (240,600):
            native=ROOT/f"outputs/PARK/trials/{budget}s"/obj/f"seed-{spec['seed']}"/"native"
            original=json.loads((native/"run.json").read_bytes())
            assert (original["model_sha256"],original["initial_sha256"],original["offline_mesh_sha256"]) == (
                spec["model.mjb"],spec["integration_state"],spec["surface.obj"])
            assert original["robot_sha256"]==manifest["hand_sha256"]
        if not manifest["objects"]:
            fields=kinematic_parameters(hand)
            manifest["kinematics_check_max_tip_mm"]=check_chain(hand,fields)
            savemat(folder/"leap.mat",fields,oned_as="column")
        surface=trimesh.load_mesh(mesh,process=False)
        point_cloud,offset=object_cloud(surface.vertices)
        savemat(folder/f"{obj}.mat",dict(vertices_world_m=surface.vertices,vertex_normals_world=surface.vertex_normals,
            author_point_cloud_m=point_cloud,author_frame_origin_world_m=offset,
            wrist_xyz_m=data.qpos[:3].copy(),wrist_quat_wxyz=data.qpos[3:7].copy(),
            joints_source_rad=data.qpos[hand.q][SOURCE_JOINTS],matched_integration_state=state,
            initial_points_world_m=touch.points[DIGITS],initial_normals_world=touch.normals[DIGITS]),
            oned_as="column",do_compression=True)
        manifest["objects"][obj]=dict(seed=spec["seed"],scene_sha256=spec["model.mjb"],
            mesh_sha256=spec["surface.obj"],initial_state_sha256=spec["integration_state"],
            vertices=len(surface.vertices),grid_average_points=len(point_cloud),
            four_initial_contacts=bool(touch.measured_heads.all()))
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
