"""Verify and summarize the three main-seed 240 s reachability arms from actual touches."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from Module.palmreach6.__main__ import FIXTURES
from Module.i04_geometric_traversal.fingertip_surface_report import mesh_accuracy
from Module.wrist_active.evaluate import Reference, reconstruct
from PARK.core.common import HERE, OUTPUT, ROOT, digest, read, table
from PARK.information_assets import measured_information
from ..audit_uncertainty import coverage


OUT = OUTPUT / "q4/no-reachability"
METHODS = ("no-reachability", "fk", "kde")
METRICS = ("c25_pct", "c10_pct", "f5_pct", "new_info_nat", "nat_per_s")


def trial_paths(obj, seed):
    trial = Path("trials/240s") / obj / f"seed-{seed}"
    return {"no-reachability": OUT / trial, "fk": OUTPUT / "q4/fk" / trial, "kde": OUTPUT / trial}


def paired(path, method):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        selected = [r for r in csv.DictReader(stream) if r["seconds"] == "240" and r["method"] == method]
    by_object = {row["object"]: row for row in selected}
    assert len(selected) == len(by_object) == 5
    return by_object


def verify_disabled(native, trace_sha):
    receipt = read(native / "q4.json")
    assert receipt["signature"]["method"] == "Q4-no-reachability"
    assert receipt["signature"]["sources"]["no_reachability.py"] == digest(HERE / "q4/table_i_240/no_reachability.py")
    assert receipt["trace_sha256"] == trace_sha and receipt["global_plans_sha256"] == digest(native / "global-plans.jsonl")
    with (native / "global-plans.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    ranked = [row for row in events if "marginal_info" in row]
    assert ranked and any(row["reason"] == "new_target" for row in ranked)
    assert all(row.get("reachability") == "none" and row["gain_span"] == 0 and row["kde_ms"] == 0 for row in ranked)
    return len(ranked)


def verify_f5(folder, ref, trace, final):
    signed = folder / "score/signed-240s.ply"
    mesh = trimesh.load_mesh(signed, process=False)
    quality = mesh_accuracy(mesh, ref.truth)
    np.testing.assert_allclose(quality["chamfer_mm2"], final["chamfer_mm2"], rtol=0, atol=1e-8)
    score = quality["at_mm"]["5"]
    if not np.isclose(score["fscore"], final["f5"], rtol=0, atol=1e-13):
        # The published score uses vertices before PLY's float32 serialization.
        valid = trace["pad_valid"] & (trace["region_load_n"].max(axis=1) < 8)[:, None]
        with TemporaryDirectory() as tmp:
            rebuilt = Path(tmp) / "signed-240s.ply"
            score = reconstruct(trace["points_m"][valid], trace["normals_outward"][valid], ref,
                                rebuilt, "signed", signed_device="cuda")
            assert score["status"] == "ok" and digest(rebuilt) == digest(signed)
    precision, recall = score["precision"], score["recall"]
    harmonic = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    np.testing.assert_allclose([harmonic, score["fscore"]], final["f5"], rtol=0, atol=1e-13)
    return 100 * score["fscore"], 100 * precision, 100 * recall


def verify_object(obj, seed, site, info, table_iii, fk):
    locations = trial_paths(obj, seed)
    primary = locations["kde"] / "native"
    main = read(primary / "run.json")
    ref = Reference(FIXTURES / obj / "surface.obj")
    assert info["trace_sha256"] == table_iii["trace_sha256"] == main["trace_sha256"]
    assert all(int(row["seed"]) == seed for row in (site, info, table_iii, fk))
    result = []
    for method in METHODS:
        folder = locations[method]
        native = folder / "native"
        run, score = read(native / "run.json"), read(folder / "score/metrics.json")
        tag = "PARK" if method == "kde" else "Q4-" + method
        assert run["steps"] == 24000 and run["seed"] == seed and run["signature"]["start"] == "start-02"
        assert (score["meta"]["method"], score["meta"]["seed"], score["meta"]["seconds"], score["meta"]["object"]) == (tag, seed, 240, obj)
        for key in ("initial_sha256", "initial_file_sha256", "robot_sha256", "model_sha256", "offline_mesh_sha256"):
            assert run[key] == main[key], (obj, method, key)
        assert read(native / "active-parameters.json") == read(primary / "active-parameters.json")
        policy = read(HERE / "contract.json")["finger_policy"]
        assert all(run["policy"][k] == main["policy"][k] == v for k, v in policy.items())
        trace_file = native / "trace.npz"
        trace_sha = digest(trace_file)
        assert trace_sha == run["trace_sha256"] == score["meta"]["trace_sha256"] == score["signature"]["trace"]
        c10, c25, measured_count, _ = coverage(ref.graph.mesh, native)
        final = score["final"]
        np.testing.assert_allclose([c25, c10], [100 * final["c25"], 100 * final["c10"]], rtol=0, atol=1e-8)
        with np.load(trace_file, allow_pickle=False) as tr:
            information, contacts = measured_information(tr, 240)
            f5, precision5, recall5 = verify_f5(folder, ref, tr, final)
        assert contacts["new_cells"] == final["new_voxels"] and measured_count == final["valid_samples"]
        gain = float(information[-1])
        checked_decisions = ""
        if method == "no-reachability":
            checked_decisions = verify_disabled(native, trace_sha)
        elif method == "fk":
            assert trace_sha == fk["trace_sha256"]
            np.testing.assert_allclose([c25, f5, gain/240], [float(fk[k]) for k in ("c25_pct", "f5_pct", "nat_per_s")], rtol=0, atol=1e-8)
        else:
            np.testing.assert_allclose([c25, f5, gain/240], [float(site["c25_pct"]), float(site["f5_pct"]), float(info["nat_per_s"])], rtol=0, atol=1e-8)
            np.testing.assert_allclose([c25, f5], [float(table_iii[k]) for k in ("c25_pct", "f5_pct")], rtol=0, atol=1e-8)
            np.testing.assert_allclose([precision5, recall5], [float(site[k]) for k in ("precision5_pct", "recall5_pct")], rtol=0, atol=1e-8)
        result.append(dict(object=obj, seed=seed, method=method, seconds=240, source="new" if method == "no-reachability" else "archived",
                           c25_pct=100 * final["c25"], c10_pct=100 * final["c10"], f5_pct=f5,
                           precision5_pct=precision5, recall5_pct=recall5,
                           new_info_nat=gain, nat_per_s=gain / 240, valid_observations=measured_count,
                           new_voxels=contacts["new_cells"], initial_sha256=run["initial_sha256"], trace_sha256=trace_sha,
                           independent_c25_pct=c25, verified_unweighted_decisions=checked_decisions))
    return result


def mustard_contacts(seed):
    from ..main_seed_controls import archived_trial, coverage as masked_coverage
    from ..mustard_diagnostics import BANDS, Bottle

    bottle = Bottle()
    trials = {key: archived_trial(folder) for key, folder in trial_paths("mustard", seed).items()}
    common = np.logical_and.reduce([tr["valid"] for tr, _, _ in trials.values()])
    min_path = min(tr["path"][-1] for tr, _, _ in trials.values())
    rows = []
    for method, (tr, run, series) in trials.items():
        ticks, fingers = np.nonzero(tr["valid"])
        points = tr["points_m"][ticks, fingers]
        normals = tr["normals_outward"][ticks, fingers]
        bands = bottle.zone(points)
        curves, _ = bottle.coverage(points, normals, ticks, len(common) - 1)
        full = curves.sum(axis=0)
        np.testing.assert_allclose(full[::100], [100 * float(r["c25"]) for r in series], rtol=0, atol=2e-9)
        matched = masked_coverage(bottle.ref, tr, common)[-1]
        assert matched <= full[-1] + 1e-8
        cut = np.searchsorted(tr["path"], min_path, side="right") - 1
        _, first = np.unique(np.floor(points / .0045).astype(np.int64), axis=0, return_index=True)
        new = first[ticks[first] > 0]
        assert len(new) == int(series[-1]["new_voxels"])
        cap = ticks[bands == 2]
        row = dict(method=method, seed=seed, trace_sha256=run["trace_sha256"],
                   c25_pct=full[-1], valid_observations=int(tr["valid"][1:].sum()), new_voxels=len(new),
                   matched_finger_time_observations=int(common[1:].sum()), matched_c25_pct=matched,
                   wrist_path_m=tr["path"][-1], common_path_m=min_path, common_path_c25_pct=full[cut],
                   first_cap_contact_s=cap[0] / 100 if len(cap) else "")
        wrist_bands = bottle.zone(tr["qpos"][1:, :3])
        for i, band in enumerate(BANDS):
            row.update({f"{band}_c25_contribution_pp": curves[i, -1],
                        f"{band}_new_voxels": int((bands[new] == i).sum()),
                        f"{band}_wrist_s": np.count_nonzero(wrist_bands == i) / 100})
        rows.append(row)
    bottle.ref.neighbors.cache_clear()
    return rows


def main():
    site_dir = ROOT / "data/swift/park"
    site = paired(site_dir / "scores.csv", "PARK")
    info = paired(site_dir / "information-summary.csv", "PARK")
    table_iii = paired(ROOT / "data/swift/mcc/trials-240s.csv", "PARK")
    fk = paired(ROOT / "data/swift/reachability/fk-240s.csv", "fk")
    seeds = read(HERE / "release.json")["seeds"]
    assert seeds.keys() == site.keys() == info.keys() == table_iii.keys() == fk.keys()
    trials = []
    for obj, seed in seeds.items():
        trials.extend(verify_object(obj, seed, site[obj], info[obj], table_iii[obj], fk[obj]))
    assert Counter(row["source"] for row in trials) == {"new": 5, "archived": 10}
    assert len({row["trace_sha256"] for row in trials}) == 15
    means = []
    for method in METHODS:
        selected = [row for row in trials if row["method"] == method]
        means.append(dict(method=method, seconds=240, n_objects=len(selected),
                          **{key: mean(row[key] for row in selected) for key in METRICS}))
    table(OUT / "mustard-240s-contacts.csv", mustard_contacts(seeds["mustard"]))
    table(OUT / "main-240s-trials.csv", trials)
    table(OUT / "main-240s-means.csv", means)
    for row in means:
        print(row["method"], "C25 %.4f / F@5 %.4f / %.4f nat/s" % (row["c25_pct"], row["f5_pct"], row["nat_per_s"]))


if __name__ == "__main__":
    main()
