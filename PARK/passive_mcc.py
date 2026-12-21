"""Run the formal PARK wrist on the native fixed-nominal, force-feedback finger branch."""
import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Module.wrist_active import experiment, informative_run, palm_progress_recontact, sweep_experiment, tactile_field
from PARK.acquisition import CONFIG, MODELS, trial_dir
from PARK.core.common import HERE, OUTPUT, ROOT, configuration, digest, planning, read, write
from PARK.evaluation import metrics
from PARK.evaluation.native import run_baseline
from PARK.measured_start import MeasuredStartWorker, MeasuredStartWrist
from PARK.q4.rollout import RELEASE, verify_deployment


ARM = "PARK-passive-mcc"
DEST = OUTPUT / "passive-mcc"


def acquire(native, obj, seconds, seed):
    cfg = planning(configuration(ROOT / CONFIG["planner"]))
    frontier = read(HERE / "config/frontier.json")
    native.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=native.parent) as temporary:
        stage = Path(temporary)
        acquired = stage / "native"
        with (stage / "global-plans.jsonl").open("w", encoding="utf-8") as events:
            recorder = SimpleNamespace(nominal=[], events=events)

            def passive_run(folder, name, duration, device, *, wrist_cls, worker_cls, source_files, release):
                if (wrist_cls.func is not palm_progress_recontact.ProgressWrist
                        or worker_cls is not palm_progress_recontact.ProgressWorker or device != "cuda"):
                    raise ValueError("Unexpected PARK wrist entry point")
                start = informative_run.OBJECTS[name][2]
                wrist = partial(MeasuredStartWrist, models=MODELS, cfg=cfg, variant=CONFIG["variant"],
                                recorder=recorder, frontier=frontier, device=device, seed=seed)
                code = informative_run.source_hashes()
                code.update({p.name: digest(p) for p in map(Path, source_files)})
                code.update({p.name: digest(p) for p in (Path(__file__), HERE / "release.json")})
                # The native loop selects BufferedFingers only for arms ending in '-dp'.
                # All arms call the same ForceFeedback.command at every physics step.
                with (patch.object(experiment, "scenario", return_value=informative_run.fixture(name)),
                      patch.object(sweep_experiment, "SweepWrist", wrist),
                      patch.object(sweep_experiment, "WristWorker", MeasuredStartWorker),
                      patch.object(sweep_experiment, "hashes", return_value=code)):
                    sweep_experiment.run(folder, name, start, ARM, duration, seed=seed)
                return folder

            with patch.object(tactile_field, "run", passive_run):
                run_baseline(obj, "palmreach-6", seconds, acquired, seed)
        if len(recorder.nominal) != 100 * seconds + 1:
            raise ValueError("Incomplete PARK wrist trajectory")
        (stage / "global-plans.jsonl").rename(acquired / "global-plans.jsonl")
        np.savez_compressed(acquired / "nominal-wrist.npz", poses=np.stack(recorder.nominal))
        acquired.rename(native)


def check_pair(native, original, obj, seconds, seed):
    run, ref = (read(p / "run.json") for p in (native, original))
    sig = run["signature"]
    if (sig["obj"], sig["seconds"], sig["seed"], sig["arm"], sig["paced"]) != (obj, seconds, seed, ARM, False):
        raise ValueError("Different passive-MCC trial at this path")
    if sig["code"][Path(__file__).name] != digest(Path(__file__)) or sig["code"]["release.json"] != digest(HERE / "release.json"):
        raise ValueError("Passive run was acquired with different source or PARK inputs")
    for key in ("initial_sha256", "initial_file_sha256", "robot_sha256", "model_sha256", "offline_mesh_sha256",
                "seed", "steps"):
        if run[key] != ref[key]:
            raise ValueError(f"Unmatched paired trial input {key}")
    if (run["steps"] != 100 * seconds or run["policy"] is not None or run["installs"] != 0
            or read(native / "active-parameters.json") != read(original / "active-parameters.json")):
        raise ValueError("Unexpected finger or wrist controller settings")
    for path in (native, original):
        record = run if path == native else ref
        if digest(path / "trace.npz") != record["trace_sha256"] or digest(path / "plans.jsonl") != record["plan_sha256"]:
            raise ValueError(f"Trace or planner checksum mismatch at {path}")
    with (np.load(native / "trace.npz", allow_pickle=False) as trace,
          np.load(original / "trace.npz", allow_pickle=False) as baseline):
        for key in ("qpos", "points_m", "normals_outward", "pad_force_n", "region_load_n", "pad_valid", "finger_nominal"):
            np.testing.assert_array_equal(trace[key][0], baseline[key][0], err_msg=key)
        nominal = trace["finger_nominal"]
        np.testing.assert_array_equal(nominal, np.broadcast_to(nominal[0], (seconds * 100 + 1, 16)))
    return run


def trial(obj, seconds):
    verify_deployment()
    seed = RELEASE["seeds"][obj]
    folder = trial_dir(DEST, seconds, obj, 0)
    native = folder / "native"
    if not native.exists():
        acquire(native, obj, seconds, seed)
    original = trial_dir(OUTPUT, seconds, obj, 0) / "native"
    run = check_pair(native, original, obj, seconds, seed)
    out = folder / "score"
    out.mkdir(exist_ok=True)
    meta = dict(method=ARM, object=obj, seconds=seconds, seed=seed, source="../native",
                trace_sha256=run["trace_sha256"], initial_sha256=run["initial_sha256"],
                model_sha256=run["model_sha256"])
    result = metrics.score(native, out, meta, OUTPUT / "models/evaluator")
    write(out / "trial.json", meta)
    final = result["final"]
    print(f"{obj} {seconds}s qualified={final['qualified_ratio']:.4%} F@5={final['f5']:.4%}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--object", choices=RELEASE["seeds"], required=True)
    cli.add_argument("--seconds", type=int, choices=RELEASE["budgets_s"], required=True)
    args = cli.parse_args()
    trial(args.object, args.seconds)
