"""Reproduce the frozen FK point cloud with the paired MuJoCo hand and its joint ranges."""
import mujoco
import numpy as np
from scipy.stats import qmc

from Module.i04_geometric_traversal.fingertip_hand import FingertipHand
from Module.palmreach6.__main__ import FIXTURES
from Module.wrist_active.history import read_model
from PARK.acquisition import MODELS
from PARK.core.common import digest, write
from PARK.q4.rollout import DEST


def main():
    model = read_model(FIXTURES / "hand.mjb")
    hand = FingertipHand(model, object_name="fixture", surface_queries=False)
    state = mujoco.MjData(model)
    state.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    source = MODELS / "fk.npz"
    with np.load(source) as data:
        expected, seed = data["points"], int(data["seed"])
        if str(data["hand_sha256"]) != digest(FIXTURES / "hand.mjb"):
            raise ValueError("FK hand identity mismatch")
    sampler = qmc.Sobol(len(hand.q), scramble=True, seed=seed)
    unit = sampler.random_base2(int(np.log2(len(expected))))
    joints = qmc.scale(unit, hand.limits[:, 0], hand.limits[:, 1])
    tip = np.asarray(hand.head_origins) + hand.head_axes * np.asarray(hand.head_spans)[:, None]
    actual = np.empty_like(expected)
    for index, q in enumerate(joints):
        state.qpos[hand.q] = q
        mujoco.mj_kinematics(model, state)
        attitude = state.xmat[hand.tip_bodies].reshape(4, 3, 3)
        actual[index] = state.xpos[hand.tip_bodies] + np.einsum("fij,fj->fi", attitude, tip)
    error = float(np.max(np.abs(actual - expected)))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    write(DEST / "fk-verification.json", dict(fk_sha256=digest(source), hand_sha256=digest(FIXTURES / "hand.mjb"),
          draws=len(joints), joints=len(hand.q), seed=seed, sampler="scrambled Sobol",
          landmark="distal end of native tactile head axis", max_coordinate_error_m=error))
    print(len(joints), error)


if __name__ == "__main__":
    main()
