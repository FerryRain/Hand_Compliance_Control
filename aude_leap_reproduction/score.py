"""Paired causal scoring of native traces with the published PARK evaluation code."""
import json

import numpy as np

from PARK.evaluation import metrics
from Module.wrist_active import evaluate
from .fixtures import ROOT


FIELDS = ("qpos","points_m","normals_outward","pad_valid","pad_force_n","region_load_n")
PARK_TRIALS = ROOT / "outputs/PARK/trials"


def read(path):
    return json.loads(path.read_bytes())


def park_directory(obj, seconds, seed):
    return PARK_TRIALS/f"{seconds}s"/obj/f"seed-{seed}"


def score_trace(path, start, checkpoints, ref, destination):
    with np.load(path,allow_pickle=False) as trace:
        q, points, normals, raw, force, loads = (trace[k] for k in FIELDS)
    for key,a in zip(FIELDS,(q,points,normals,raw,force,loads)):
        np.testing.assert_array_equal(a[0],start[key],err_msg=f"Different initial {key} in {path}")
    if not np.isfinite(q).all():
        raise ValueError(f"Nonfinite physical state in {path}")
    if max(checkpoints) > len(q)-1:
        raise ValueError(f"Requested checkpoint beyond observed physical trajectory {path}")
    np.testing.assert_array_equal(raw,(force>=.2)&(np.linalg.norm(normals,axis=2)>.99))
    valid = raw & (loads.max(1)<8.)[:,None]
    t, f = np.nonzero(valid)
    xyz, outward = points[t,f], normals[t,f]
    curves, _ = ref.area(xyz,outward,t,len(q)-1)
    destination.mkdir(exist_ok=True,parents=True)
    values = {}
    for tick in sorted(set(checkpoints)):
        count = int(t.searchsorted(tick,"right"))
        info = metrics.reconstruct(xyz[:count],outward[:count],ref,destination/f"signed-tick-{tick}.ply",
                                   "signed",signed_device="cuda")
        if info["status"] != "ok" and info["fscore"] != 0:
            raise ValueError("Unexpected nonzero score for missing reconstruction")
        values[tick] = dict(c25=float(curves[1,tick]),c10=float(curves[0,tick]),f5=info["fscore"],
                            precision5=info["precision"],recall5=info["recall"],
                            valid_samples=int(valid[1:tick+1].sum()), raw_contact_fraction=float(raw[1:tick+1].mean()) if tick else None,
                            qualified_finger_fraction=float(valid[1:tick+1].mean()) if tick else None,
                            mean_error_mm=info["mean_error_mm"],reconstruction=info["status"],
                            reconstruction_contacts=info["points"])
    return values



NAMES = {"pear":"梨","mustard":"芥末瓶","cracker":"饼干盒","bleach":"漂白剂瓶","coffee":"咖啡罐"}


def distribution(values):
    a = np.asarray(values,dtype=float)
    if not len(a):
        return dict(n=0,p50_ms=None,p95_ms=None,max_ms=None,total_s=0.)
    return dict(n=len(a),p50_ms=float(np.median(a)),p95_ms=float(np.percentile(a,95)),
                max_ms=float(a.max()),total_s=float(a.sum()/1000))
