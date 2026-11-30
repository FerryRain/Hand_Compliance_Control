"""Run the single bunny recovery change on the original 600 s fixture and score it."""
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch

from Module.palmreach6 import __main__ as registry
from Module.wrist_active import tactile_field, ycb_fixtures
from PARK import acquisition, comparison, measured_start
from PARK.core import study
from PARK.core.common import digest, read, write
from PARK.evaluation import metrics
from prepare_fixture import CASE, FIXTURES, OBJECT, ROOT, SEED

CODE_ROOT = Path(__file__).resolve().parents[1]
SECONDS = 600
BASE = ROOT / "600s" / f"seed-{SEED}"


def evaluate(control, worker, trial, variant):
    torch.set_num_threads(1)
    trial = ROOT / trial.relative_to(CODE_ROOT)
    native, score = trial / "native", trial / "score"
    base = read(BASE / "native/run.json")
    expected = read(FIXTURES / "fixtures.json")["objects"][OBJECT]
    assert digest(CASE / "initial.npz") == base["initial_file_sha256"] == expected["initial.npz"]
    source_hash = digest(control)
    raw_run = tactile_field.run

    def with_recovery(*args, worker_cls, source_files, **kwargs):
        if worker_cls is not measured_start.MeasuredStartWorker:
            raise ValueError("Unexpected native PARK worker")
        return raw_run(*args, worker_cls=worker, source_files=(*source_files, control), **kwargs)

    if native.exists() and read(native / "run.json")["signature"]["code"].get(control.name) != source_hash:
        raise FileExistsError(f"A different supplemental trial already exists at {native}")
    with ExitStack() as scope:
        for module in (registry, study, comparison, metrics):
            scope.enter_context(patch.object(module, "FIXTURES", FIXTURES))
        scope.enter_context(patch.dict(ycb_fixtures.OBJECTS, {OBJECT: ("bunny", "斯坦福兔", expected["start"])}))
        scope.enter_context(patch.object(tactile_field, "run", with_recovery))
        acquisition.acquire(OBJECT, SECONDS, SEED-expected["seed"], native)
        new = study.check_run(native, OBJECT, SECONDS, SEED, "PARK")
        if new["signature"]["code"] != {**base["signature"]["code"], control.name: source_hash}:
            raise ValueError("An additional controller source or parameter changed")
        for key in ("seed", "steps", "model_sha256", "offline_mesh_sha256", "initial_sha256",
                    "initial_file_sha256", "robot_sha256"):
            if new[key] != base[key]:
                raise ValueError(f"Mismatch in {key}")
        startup_timers = {"worker_setup_s", "process_startup_s"}
        policy_settings = lambda run: {k:v for k,v in run["policy"].items() if k not in startup_timers}
        if policy_settings(base) != policy_settings(new):
            raise ValueError("The deployed finger-policy settings changed")
        assert read(native / "active-parameters.json") == read(BASE / "native/active-parameters.json")
        adapter = read(native / "adapter.json")
        adapter["supplemental_recovery"] = dict(variant=variant, source_sha256=source_hash,
                                               baseline_trace_sha256=base["trace_sha256"])
        write(native / "adapter.json", adapter)
        comparison.verify_adapter(native, OBJECT, SECONDS, SEED, new)
        score.mkdir(exist_ok=True)
        meta = dict(method="PARK", object=OBJECT, seconds=SECONDS, seed=SEED, source="../native",
                    archived=False, repeat=SEED-expected["seed"], supplemental_recovery=variant,
                    recovery_sha256=source_hash, trace_sha256=new["trace_sha256"],
                    initial_sha256=new["initial_sha256"], model_sha256=new["model_sha256"])
        result = metrics.score(native, score, meta, acquisition.ROOT / "outputs/PARK/models/evaluator")
        write(score / "trial.json", meta)
    for row in result["checkpoints"]:
        if row["seconds"] in (240,600):
            print(f"bunny {row['seconds']}s C25={row['c25']:.5%} F@5={row['f5']:.5%}", flush=True)
