"""Measure physical and qualified contact and endpoint reconstruction for the paired PARK runs."""
import argparse
from pathlib import Path

import numpy as np
import torch
import trimesh

from Module.acitive_02.route_free_inputs import load_trial
from Module.palmreach6.__main__ import FIXTURES
from Module.wrist_active.evaluate import Reference, mesh_accuracy
from aude_leap_reproduction.contact_rates import geometry
from PARK.acquisition import trial_dir
from PARK.core.common import OUTPUT, digest, read, table
from PARK.evaluation import metrics
from PARK.identity import verify_files
from PARK.passive_mcc import ARM, DEST, RELEASE, check_pair
from PARK.publication_assets import precision_recall


def measure(folder, obj, seconds, seed, method, plant, data, reference):
    native, scored = folder / "native", folder / "score/metrics.json"
    run, score = read(native / "run.json"), read(scored)
    signature = score["signature"]
    final = score["final"]
    if (tuple(score["meta"][k] for k in ("object", "seconds", "seed", "method")) != (obj, seconds, seed, method)
            or signature["trace"] != run["trace_sha256"] or digest(native / "trace.npz") != signature["trace"]
            or signature["metrics"] != digest(Path(metrics.__file__))
            or signature["gpis"] != digest(OUTPUT / "models/evaluator/gpis.pt")):
        raise ValueError(f"Mismatched score for {folder}")
    mesh = scored.with_name(f"signed-{seconds}s.ply")
    accuracy = mesh_accuracy(trimesh.load_mesh(mesh, process=False), reference.truth)
    np.testing.assert_allclose(accuracy["chamfer_mm2"], final["chamfer_mm2"], rtol=1e-12)
    at5, _ = precision_recall(accuracy["at_mm"]["5"], final["f5"], native, reference, mesh, DEST)
    with np.load(native / "trace.npz", allow_pickle=False) as trace:
        forces, raw = trace["pad_force_n"], trace["pad_valid"]
        np.testing.assert_array_equal(raw, (forces >= .2) & (np.linalg.norm(trace["normals_outward"], axis=2) > .99))
        (_, pad, head), _, _ = geometry(plant, data, trace["qpos"], trace["palm_command"], forces, trace["points_m"])
        if np.any(raw & ~head) or not pad[0].all() or raw.shape != (seconds * 100 + 1, 4):
            raise ValueError("Inconsistent contact masks or frame count")
        qualified = raw & (trace["region_load_n"].max(axis=1) < 8.)[:, None]
    np.testing.assert_allclose([raw[1:].mean(), qualified[1:].mean()], [final["contact_ratio"], final["qualified_ratio"]],
                               rtol=0, atol=1e-14)
    rates = {}
    for name, mask in (("physical_pad", pad), ("force_normal", raw), ("qualified", qualified)):
        counts = mask[1:].sum(axis=1)
        rates[name + "_per_finger_pct"] = 100 * float(mask[1:].mean())
        for k in range(1, 5):
            rates[f"{name}_ge{k}_pct"] = 100 * float((counts >= k).mean())
    return dict(object=obj, seconds=seconds, seed=seed, method=method, frames=seconds * 100, **rates,
                c25_pct=100 * final["c25"], f5_pct=100 * final["f5"], precision5_pct=100 * at5["precision"],
                recall5_pct=100 * at5["recall"], surface_error_mm=final["surface_error_mm"],
                chamfer_mm2=final["chamfer_mm2"], trace_sha256=signature["trace"], mesh_sha256=digest(mesh),
                score_sha256=digest(scored))


def summarize(seconds):
    rows = []
    for obj, seed in RELEASE["seeds"].items():
        original, passive = (trial_dir(root, seconds, obj, 0) for root in (OUTPUT, DEST))
        published = next(r for r in RELEASE["published_runs"] if (r["object"], r["seconds"]) == (obj, seconds))
        verify_files(original, published["files"])
        check_pair(passive / "native", original / "native", obj, seconds, seed)
        _, (plant, data, *_), _, surface = load_trial(FIXTURES, obj)
        reference = Reference(surface)
        for folder, method in ((passive, ARM), (original, "PARK")):
            row = measure(folder, obj, seconds, seed, method, plant, data, reference)
            rows.append(row)
            print(f"{obj} {seconds}s {method} physical>=2={row['physical_pad_ge2_pct']:.2f}% "
                  f"qualified>=2={row['qualified_ge2_pct']:.2f}% F@5={row['f5_pct']:.2f}%", flush=True)
    table(DEST / f"trials-{seconds}s.csv", rows)
    fields = [key for key in rows[0] if key.endswith(("_pct", "_mm", "_mm2"))]
    means = []
    for method in (ARM, "PARK"):
        group = [r for r in rows if r["method"] == method]
        means.append(dict(seconds=seconds, method=method, objects=len(group),
                          **{key: float(np.mean([r[key] for r in group])) for key in fields}))
    table(DEST / f"means-{seconds}s.csv", means)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seconds", type=int, nargs="+", choices=RELEASE["budgets_s"], default=[240])
    torch.set_num_threads(1)
    for budget in cli.parse_args().seconds:
        summarize(budget)
