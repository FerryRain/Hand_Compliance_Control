"""Run the 600 s bunny experiment with measured-wrist recontact and its paired baseline."""
from contextlib import ExitStack
from runpy import run_path
from unittest.mock import patch

import torch
from Module.palmreach6 import __main__ as registry
from Module.wrist_active import ycb_fixtures
from PARK import acquisition, comparison
from PARK.core import study
from PARK.core.common import read
from PARK.evaluation import metrics
from prepare_fixture import FIXTURES, HERE, OBJECT, ROOT, SEED, prepare

SECONDS = 600
TRIAL = ROOT / "600s" / f"seed-{SEED}"


def run_baseline():
    torch.set_num_threads(1)
    spec = prepare()
    with ExitStack() as scope:
        for module in (registry, study, comparison, metrics):
            scope.enter_context(patch.object(module, "FIXTURES", FIXTURES))
        scope.enter_context(patch.dict(ycb_fixtures.OBJECTS, {OBJECT: ("bunny", "斯坦福兔", spec["start"])}))
        acquisition.acquire(OBJECT, SECONDS, SEED - spec["seed"], TRIAL / "native")
        native = study.check_run(TRIAL / "native", OBJECT, SECONDS, SEED, "PARK")
        comparison.score_trial(TRIAL)
    assert native["policy"]["inference_seed"] == native["signature"]["seed"] == SEED
    score = read(TRIAL / "score/metrics.json")
    assert score["meta"]["trace_sha256"] == native["trace_sha256"]
    for row in score["checkpoints"]:
        if row["seconds"] in (240, 600):
            print(f"{row['seconds']} s C25={row['c25']:.5%} F@5={row['f5']:.5%}", flush=True)


def run():
    run_baseline()
    controller = HERE / "ear-recovery" / "measured-wrist" / "measured_recovery.py"
    run_path(str(controller), run_name="__main__")


if __name__ == "__main__":
    run()
