"""Paired PARK rollouts using the published planner and the native DP + MCC executor."""
import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Module.palmreach6.__main__ import FIXTURES, ROOT as NATIVE_ROOT
from Module.wrist_active import palm_progress_recontact, tactile_field
from PARK import acquisition, measured_start
from PARK.core.common import HERE, OUTPUT, ROOT, configuration, digest, planning, read, write
from PARK.core.geometry import anchors
from PARK.core.study import check_run
from PARK.evaluation.native import run_baseline
from PARK.identity import verify_files

from . import fields

DEST = OUTPUT / "q4"
RELEASE = read(HERE / "release.json")
METHODS = ("uncertainty", "fk", "kde")


class Q4Planner(measured_start.MeasuredStartPlanner):
    def __init__(self, original, cfg, method):
        super().__init__(original, cfg)
        self.method = method
        if method == "fk":
            self.base.probe = fields.fixed_field(method)

    def plan(self, tick, splice, path, actual, pads, hull, points, normals, incumbent):
        if self.method == "uncertainty":
            cfg = self.base.cfg
            center = anchors(self.base.plate, pads, cfg.anchor_width_fraction)[0]
            self.base.probe = fields.UncertaintyAperture(center, cfg.uncertainty_aperture_m)
        return super().plan(tick, splice, path, actual, pads, hull, points, normals, incumbent)


class Q4Wrist(measured_start.MeasuredStartWrist):
    def __init__(self, *args, planner_factory, **kwargs):
        super().__init__(*args, **kwargs)
        deployed = self.global_wrist.planner
        self.global_wrist.planner = planner_factory(deployed.base, deployed.cfg)


def folder_for(method, obj, seconds):
    return acquisition.trial_dir(DEST / method, seconds, obj, 0)


def run_native(folder, obj, seconds, label, planner_factory, extra_sources=()):
    """Publish only complete native traces. Label interventions separately from PARK."""
    seed = RELEASE["seeds"][obj]
    cfg = planning(configuration())
    frontier = read(HERE / "config/frontier.json")
    sources = (HERE / "measured_start.py", HERE / "frontier_planner.py", HERE / "planner_adapter.py",
               HERE / "config/frontier.json", HERE / "config/acquisition.json",
               Path(__file__), Path(fields.__file__), *extra_sources)
    signature = dict(method=label, object=obj, seconds=seconds, seed=seed,
                     planner_inputs=RELEASE["planner_inputs"], controller_inputs=RELEASE["controller_inputs"],
                     fk_sha256=digest(acquisition.MODELS / "fk.npz"),
                     sources={p.name: digest(p) for p in sources})
    native = folder / "native"
    if not native.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            acquired = stage / "native"
            raw = tactile_field.run
            with (stage / "global-plans.jsonl").open("w", encoding="utf-8") as events:
                recorder = SimpleNamespace(events=events, nominal=[])

                def integrated(*args, wrist_cls, worker_cls, source_files, release, **kwargs):
                    if (wrist_cls.func is not palm_progress_recontact.ProgressWrist
                            or worker_cls is not palm_progress_recontact.ProgressWorker):
                        raise ValueError("Unexpected native controller")
                    wrist = partial(Q4Wrist, models=acquisition.MODELS, cfg=cfg, variant="D",
                                    frontier=frontier, recorder=recorder, planner_factory=planner_factory)
                    return raw(*args, wrist_cls=wrist, worker_cls=measured_start.MeasuredStartWorker,
                               source_files=(*source_files, *sources), release=label, **kwargs)

                with patch.object(tactile_field, "run", integrated):
                    run_baseline(obj, "palmreach-6", seconds, acquired, seed)
            (stage / "global-plans.jsonl").rename(acquired / "global-plans.jsonl")
            run = check_run(acquired, obj, seconds, seed, "PARK")
            if (read(acquired / "clock.json")["release"] != label + "-cuda"
                    or len(recorder.nominal) != seconds * 100 + 1):
                raise ValueError("Mismatched native acquisition")
            np.savez_compressed(acquired / "nominal.npz", poses=np.stack(recorder.nominal))
            write(acquired / "q4.json", dict(signature=signature, trace_sha256=run["trace_sha256"],
                                              global_plans_sha256=digest(acquired / "global-plans.jsonl")))
            acquired.rename(native)
    receipt = read(native / "q4.json")
    run = check_run(native, obj, seconds, seed, "PARK")
    if (receipt["signature"] != signature or receipt["trace_sha256"] != run["trace_sha256"]
            or receipt["global_plans_sha256"] != digest(native / "global-plans.jsonl")):
        raise ValueError(f"Different inputs or output at {native}")
    return run


def verify_deployment():
    for owner, groups in ((ROOT, ("planner_inputs", "workspace_dependencies")),
                          (NATIVE_ROOT, ("controller_inputs", "runtime_dependencies"))):
        for key in groups:
            verify_files(owner, RELEASE[key])


def trial(method, obj, seconds):
    from PARK.evaluation import metrics

    verify_deployment()
    seed = RELEASE["seeds"][obj]
    folder = folder_for(method, obj, seconds)
    tag = "Q4-" + method
    run = run_native(folder, obj, seconds, tag, partial(Q4Planner, method=method))
    archive = acquisition.trial_dir(OUTPUT, seconds, obj, 0) / "native"
    if read(archive / "active-parameters.json") != read(folder / "native/active-parameters.json"):
        raise ValueError("Local control settings differ from the paired PARK trial")
    for key, value in read(HERE / "contract.json")["finger_policy"].items():
        if run["policy"][key] != value:
            raise ValueError(f"Changed finger-policy setting {key}")
    with (np.load(archive / "trace.npz") as ref, np.load(folder / "native/trace.npz") as actual):
        for key in ("qpos", "points_m", "normals_outward", "pad_valid", "pad_force_n", "region_load_n"):
            np.testing.assert_array_equal(actual[key][0], ref[key][0], err_msg=key)
    meta = dict(method=tag, object=obj, seconds=seconds, seed=seed, source="../native",
                trace_sha256=run["trace_sha256"], initial_sha256=run["initial_sha256"],
                model_sha256=run["model_sha256"])
    out = folder / "score"
    out.mkdir(exist_ok=True)
    score = metrics.score(folder / "native", out, meta, OUTPUT / "models/evaluator")
    print(f"{method} {obj} {seconds}s C25={score['final']['c25']:.6f} F5={score['final']['f5']:.6f}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--object", choices=RELEASE["seeds"], required=True)
    parser.add_argument("--seconds", type=int, choices=RELEASE["budgets_s"], required=True)
    args = parser.parse_args()
    trial(args.method, args.object, args.seconds)
