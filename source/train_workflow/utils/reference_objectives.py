"""Simulator-independent kernels for reference-conditioned dance objectives."""
import numpy as np
import torch

from source.train_workflow.utils.quality_selection import DEFAULT_SWING_CONTACT_SOLE_RANGE_M

REWARD_VERSION = "reference-tracking-v3"


def tracking_score(normalized_squared_error):
    """Bounded precision reward with a non-exponential large-error tail."""
    return 1. / (1. + normalized_squared_error)


def swing_clearance_mask(report):
    """Use the same source-frame swing labels and near-ground exception as acceptance."""
    swing = np.asarray(report["swing_feet"])
    soles = np.asarray(report["reference_sole_heights_m"], dtype=float)
    if (swing.shape != (report["frames"], 2) or soles.shape != swing.shape
            or not np.isfinite(soles).all() or not np.isin(swing, [0, 1]).all()):
        raise ValueError("Expected finite left/right sole heights and binary swing labels")
    low, high = DEFAULT_SWING_CONTACT_SOLE_RANGE_M
    near_ground = ((soles >= low) & (soles <= high)).all(-1, keepdims=True)
    return swing.astype(bool) & (swing.sum(-1, keepdims=True) == 1) & ~near_ground


def sole_clearance(origin_z, quat_xyzw, centers, radii, ground_z):
    """Lowest sphere surface on each foot above the world ground plane, in metres.

    The actual centres are ankle-local and the FK reference centres are pelvis-local.
    Project onto the last row of each local-to-world rotation without building XYZ arrays.
    """
    q = torch.nn.functional.normalize(quat_xyzw, dim=-1)
    x, y, z, w = q.unbind(-1)
    vertical = torch.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), dim=-1)
    offsets = (centers * vertical.unsqueeze(-2)).sum(-1) - radii
    return origin_z - ground_z + offsets.amin(-1)


def swing_clearance_cost(actual, target, swing, protected, *, shortfall_m, overshoot_m):
    """Bounded cost on the reference swing foot only. Never gate on actual contact."""
    active = swing & ~protected[:, None] & (target > DEFAULT_SWING_CONTACT_SOLE_RANGE_M[1])
    delta = target - actual
    error = delta.clamp_min(0.) / shortfall_m + delta.clamp_max(0.) / overshoot_m
    return torch.where(active, 1. - tracking_score(error.square()), 0.).amax(-1)


def swing_gap_error(heights, gaps, expected):
    """Absolute error of the signed swing-minus-opposite ankle height in metres."""
    actual_gap = heights - heights.flip(-1)
    return torch.where(expected, (actual_gap - gaps).abs(), 0.).amax(-1)


def swing_gap_cost(error_m, scale_m):
    """Continuous per-step cost, half strength at the acceptance window limit."""
    return 1. - tracking_score((error_m / scale_m).square())


def contact_evidence(feet_world, fps, valid):
    """Two disjoint confidence channels; unknown contact is not a hard negative.

    Ankle origins are geometric proxies, not measured soles. Distances are in
    metres for this G1 model; all motions use the same tolerances.
    """
    from source.train_workflow.utils.motion.auto_jump import _causal_minimum
    feet = np.asarray(feet_world, float)
    valid = np.asarray(valid, bool)
    if feet.ndim != 3 or feet.shape[1:] != (2, 3) or len(feet) < 3:
        raise ValueError("Expected at least three frames of two foot positions")
    if valid.shape != (len(feet),) or not np.isfinite(feet).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid contact reference")
    floor = _causal_minimum(feet[:, :, 2].min(-1), max(3, round(.9 * fps)))
    clearance = np.maximum(feet[:, :, 2] - floor[:, None], 0.)
    vz = np.gradient(feet[:, :, 2], 1 / fps, axis=0)
    support = np.clip((.035 - clearance) / .025, 0., 1.) * np.clip((.25 - np.abs(vz)) / .15, 0., 1.)
    airborne = np.clip((clearance - .035) / .045, 0., 1.)
    return support * valid[:, None], airborne * valid[:, None]


def contact_score(contacts, support, airborne):
    """Fixed two-foot denominator: uncertain frames earn no contact bonus."""
    contacts = contacts.float()
    return (support * contacts + airborne * (1. - contacts)).mean(-1)


def exploration_strength(progress):
    """Early jump exploration vanishes halfway through the training budget."""
    return max(0., 1. - 2. * float(progress))
