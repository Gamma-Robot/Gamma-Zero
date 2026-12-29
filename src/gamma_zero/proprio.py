"""Shared 38-D G1 proprioception from wrist poses, base tilt and hand state."""

import torch

from .geometry import matrix_to_rotation6d, matrix_to_rpy, quat_to_matrix, rpy_to_matrix


def wrist_features(fk, joints):
    positions, rotations = fk(torch.from_numpy(joints))
    return torch.cat((positions, matrix_to_rotation6d(rotations)), -1).flatten().float()


def proprio_from_arrays(
    eef18: torch.Tensor, root_quat_wxyz: torch.Tensor, hand14: torch.Tensor
) -> torch.Tensor:
    eef = torch.as_tensor(eef18, dtype=torch.float32)
    root = torch.as_tensor(root_quat_wxyz, dtype=torch.float32)
    hand = torch.as_tensor(hand14, dtype=torch.float32)
    if (
        eef.shape[-1:] != (18,)
        or root.shape[-1:] != (4,)
        or hand.shape[-1:] != (14,)
        or not (eef.shape[:-1] == root.shape[:-1] == hand.shape[:-1])
    ):
        raise ValueError("Proprio requires aligned local EEF18, root quaternion and hand14")
    rpy = matrix_to_rpy(quat_to_matrix(root))
    tilt = rpy_to_matrix(torch.cat((rpy[..., :2], torch.zeros_like(rpy[..., 2:3])), -1))
    return torch.cat((eef, matrix_to_rotation6d(tilt), hand), -1)
