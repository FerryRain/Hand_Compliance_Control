"""LEAP pad centers and radii used for the paired AUDE kinematics."""
import numpy as np


def head_centers(hand):
    """Distal sphere-center approximation in each LEAP terminal-link frame."""
    centers, radii = [], []
    for f, g in enumerate(hand.pads):
        mesh = hand.model.geom_dataid[g]
        begin = hand.model.mesh_vertadr[mesh]
        verts = hand.model.mesh_vert[begin:begin+hand.model.mesh_vertnum[mesh]].astype(float)
        from ..i04_geometric_traversal.physics import rotation
        verts = rotation(hand.model.geom_quat[g]).apply(verts) + hand.model.geom_pos[g]
        axis = hand.head_axes[f]
        zz = verts @ axis
        lateral = verts - zz[:,None]*axis
        # Known rubber morphology, expressed entirely in the terminal-link frame.
        transverse = np.linalg.svd(lateral-lateral.mean(0),full_matrices=False)[2][:2]
        radius = .5 * np.min(np.ptp(lateral@transverse.T,axis=0))
        end = verts[zz >= zz.max()-.0005].mean(0)
        centers.append(end-radius*axis)
        radii.append(radius)
    return np.asarray(centers), np.asarray(radii)
