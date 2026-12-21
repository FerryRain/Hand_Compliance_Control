"""Matched 240 s ablation of the reachability module, with no substitute spatial field."""

import argparse
import ast
from functools import partial
import inspect
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import numpy as np

from PARK import frontier_planner
from PARK.core import planner
from . import rollout


METHOD = "no-reachability"
SECONDS = 240


def unweighted_terms(fresh_information, overlap, saturation, owners):
    """Evaluate the published score with every surface location weighted by one."""
    # All poses see the same surface set. Fill the identical sum explicitly so
    # per-candidate min-max normalization cannot amplify roundoff differences.
    gain = np.full(len(owners), fresh_information.sum(), dtype=float)
    redundancy = np.full(len(owners), overlap.mean(), dtype=float)
    mean_history = saturation.mean(axis=0)
    history = np.maximum(saturation[owners], mean_history)
    return gain, redundancy, history[:, 0], history[:, 1]


def unweighted_plan():
    """Replace the footprint block in the frozen planner, preserving all other statements."""
    deployed = frontier_planner.FrontierPlanner.plan
    body = ast.parse(dedent(inspect.getsource(deployed)))
    statements = body.body[0].body
    names = [ast.unparse(s.targets[0]) if isinstance(s, ast.Assign) else None for s in statements]
    start, stop = names.index("local"), names.index("failed") + 1
    expected = ["local", "k", "footprint", "row['kde_ms']", "mass", "normalized",
                "gain", "redundancy", "dwell", "failed"]
    if names[start:stop] != expected:
        raise ValueError("The released reachability block has changed")
    replacement = (
        "gain, redundancy, dwell, failed = unweighted_terms(fresh_info, overlap, sat, owners)\n"
        "row.update(reachability='none', gain_span=float(np.ptp(gain)), kde_ms=0.0)"
    )
    statements[start:stop] = ast.parse(replacement).body
    if any(isinstance(node, ast.Attribute) and node.attr == "probe" for node in ast.walk(body)):
        raise ValueError("The no-reachability planner still requests a spatial field")
    scope = dict(deployed.__globals__, unweighted_terms=unweighted_terms)
    exec(compile(ast.fix_missing_locations(body), inspect.getfile(deployed), "exec"), scope)
    return scope[deployed.__name__]


def run(obj):
    native = partial(rollout.run_native, extra_sources=(Path(__file__),))
    # The release constructs its probe eagerly. None also makes any accidental
    # downstream query fail immediately, instead of using a fallback model.
    with (patch.object(planner, "Probe", return_value=None),
          patch.object(frontier_planner.FrontierPlanner, "plan", unweighted_plan()),
          patch.object(rollout, "run_native", native)):
        rollout.trial(METHOD, obj, SECONDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", choices=rollout.RELEASE["seeds"], required=True)
    run(parser.parse_args().object)
