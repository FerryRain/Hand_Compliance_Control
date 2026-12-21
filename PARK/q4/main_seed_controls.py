"""Read original registered traces and calculate coverage on a common contact mask."""
import csv
import json

import numpy as np

from PARK.core.common import digest


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def archived_trial(path):
    run = json.loads((path / "native/run.json").read_bytes())
    assert digest(path / "native/trace.npz") == run["trace_sha256"]
    with np.load(path / "native/trace.npz", allow_pickle=False) as tr:
        traces = {name: tr[name] for name in ("qpos", "points_m", "normals_outward", "pad_valid", "region_load_n")}
    traces["valid"] = traces["pad_valid"] & (traces["region_load_n"].max(axis=1) < 8)[:, None]
    traces["path"] = np.r_[0., np.cumsum(np.linalg.norm(np.diff(traces["qpos"][:, :3], axis=0), axis=1))]
    series = csv_rows(path / "score/coverage-motion.csv")
    assert len(series) == 241 and len(traces["qpos"]) == 24001
    assert np.isclose(traces["path"][-1], float(series[-1]["path_m"]), rtol=0, atol=1e-10)
    assert traces["valid"][1:].sum() == int(series[-1]["valid_samples"])
    return traces, run, series


def coverage(ref, tr, valid):
    ticks, fingers = np.nonzero(valid)
    curves, _ = ref.area(tr["points_m"][ticks, fingers], tr["normals_outward"][ticks, fingers], ticks, len(valid) - 1)
    return 100 * curves[1]
