"""Reconstruct physical digit, pad and scoring-region contact from recorded poses."""
import mujoco
import numpy as np


def geometry(plant, data, qpos, wrist, forces, points):
    """Rebuild the position-dependent collision manifold without advancing dynamics."""
    n = len(qpos)
    finger, pad, head = [np.zeros((n, 4), dtype=bool) for _ in range(3)]
    greatest_error = 0.
    loaded_observations = 0
    for t in range(n):
        data.qpos[:] = qpos[t]
        data.mocap_pos[plant.driver] = wrist[t, :3]
        data.mocap_quat[plant.driver] = wrist[t, 3:]
        mujoco.mj_fwdPosition(plant.model, data)
        candidates = [[], [], [], []]
        for c in data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if c.dist > 0 or (a in plant.objects) == (b in plant.objects):
                continue
            other = b if a in plant.objects else a
            region = plant.load_region[other]
            if region < 4:
                finger[t, region] = True
            digit = plant.pad_index.get(other)
            if digit is None:
                continue
            pad[t, digit] = True
            if plant.min_head_fraction is not None and plant.fraction(data, digit, c.pos) < plant.min_head_fraction:
                continue
            head[t, digit] = True
            candidates[digit].append(c.pos.copy())
        for digit in np.flatnonzero(forces[t] > 0):
            if not candidates[digit]:
                raise ValueError(f"Archived loaded finger {digit} has no physical contact at frame {t}")
            # The measured point is the normal-force-weighted centroid of these candidates.
            # For a singleton this checks its exact physical location.
            xyz = np.asarray(candidates[digit])
            point = points[t, digit]
            error = max((xyz.min(0) - point).max(), (point - xyz.max(0)).max(), 0.)
            greatest_error = max(greatest_error, float(error))
            loaded_observations += 1
    if greatest_error > 1.e-9:
        raise ValueError(f"Archived contact point differs from its collision manifold by {greatest_error:g} m")
    return (finger, pad, head), loaded_observations, greatest_error
