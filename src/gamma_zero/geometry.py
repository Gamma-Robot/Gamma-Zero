"""Active column-vector rotations. 6D rotations store the first TWO ROWS."""

import torch
import torch.nn.functional as F


def wrap_angle(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def quat_to_matrix(q):
    """Quaternion order wxyz; source quaternion validation lives in the converter."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).unflatten(-1, (3, 3))


def rpy_to_matrix(rpy):
    r, p, y = rpy.unbind(-1)
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    return torch.stack(
        (
            cy * cp,
            cy * sp * sr - sy * cr,
            cy * sp * cr + sy * sr,
            sy * cp,
            sy * sp * sr + cy * cr,
            sy * sp * cr - cy * sr,
            -sp,
            cp * sr,
            cp * cr,
        ),
        -1,
    ).unflatten(-1, (3, 3))


def matrix_to_rpy(m):
    return torch.stack(
        (
            torch.atan2(m[..., 2, 1], m[..., 2, 2]),
            torch.atan2(-m[..., 2, 0], torch.linalg.vector_norm(m[..., :2, 0], dim=-1)),
            torch.atan2(m[..., 1, 0], m[..., 0, 0]),
        ),
        -1,
    )


def yaw_matrix(yaw):
    z = torch.zeros_like(yaw)
    return rpy_to_matrix(torch.stack((z, z, yaw), -1))


def matrix_to_rotation6d(m):
    return m[..., :2, :].flatten(-2)


def rotation6d_to_matrix(d):
    a, b = d[..., :3], d[..., 3:]
    a = F.normalize(a, dim=-1, eps=1e-6)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1, eps=1e-6)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), -2)


def apply_rotation(r, p):
    return (r @ p.unsqueeze(-1)).squeeze(-1)
