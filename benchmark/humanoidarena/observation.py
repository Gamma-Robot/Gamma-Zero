"""Map the public 64-D Arena state and previous hand commands to the policy input."""

import json
from importlib.resources import files

import numpy as np
import torch

from gamma_zero.proprio import proprio_from_arrays, wrist_features
from gamma_zero.kinematics import G1Kinematics

LEFT = np.asarray([0, 1.0, 1.74, -1.57, -1.74, -1.57, -1.74], np.float32)
CLOSE = np.stack((LEFT, -LEFT))


def tilt(g):
    if len(g) != 3 or not np.isclose(np.linalg.norm(g), 1, atol=1e-3):
        raise ValueError("invalid projected gravity")
    gx, gy, gz = g
    r, p = np.arctan2(-gy, -gz) * 0.5, np.arctan2(gx, np.hypot(gy, gz)) * 0.5
    cr, sr, cp, sp = np.cos(r), np.sin(r), np.cos(p), np.sin(p)
    return torch.tensor([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=torch.float32)


JOINTS = tuple(json.loads((files("gamma_zero") / "assets/joints29.json").read_text()))
assert len(set(JOINTS)) == len(JOINTS) == 29


def body(state):
    s = np.asarray(state, dtype=np.float64)
    if s.shape[-1:] != (64,) or not np.isfinite(s).all():
        raise ValueError("HumanoidArena expects 64 finite state values")
    # Two columns in row-major order. The initial heading correction is a world yaw.
    # It leaves the last row invariant. Gravity in the base frame is -R.T @ e_z.
    mat = s[..., :6].reshape(s.shape[:-1] + (3, 2))
    a, b = mat[..., 0], mat[..., 1]
    if np.abs(np.sum(a * b, axis=-1)).max() > 2e-4 or np.abs(np.sum(mat**2, axis=-2) - 1).max() > 2e-4:
        raise ValueError("Bad 6D rotation")
    gravity = -np.stack([a[..., 2], b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)
    return s[..., 6:35], gravity


class Proprioception:
    def __init__(self):
        self.fk = G1Kinematics().double()
        self.order = [JOINTS.index(n) for n in self.fk.joint_names]

    def __call__(self, state, previous):
        q, gravity = body(state)
        eef = wrist_features(self.fk, q[self.order])
        x = proprio_from_arrays(eef, tilt(gravity), torch.from_numpy(previous))
        if x.shape != (38,) or not torch.isfinite(x).all():
            raise ValueError("Invalid proprioception")
        return x
