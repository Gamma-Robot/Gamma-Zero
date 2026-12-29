"""Differentiable G1 FK, no simulator or external project at runtime."""

import json
from pathlib import Path

import torch
from torch import nn

from .geometry import apply_rotation, quat_to_matrix

SONIC_ASSET = Path(__file__).parent / "assets/g1_sonic_kinematics.json"
ASSET = SONIC_ASSET


class G1Kinematics(nn.Module):
    def __init__(self, path=ASSET):
        super().__init__()
        spec = json.loads(Path(path).read_text())
        self.joint_names = spec["joint_names"]
        self.bodies = spec["bodies"]
        self.wrists = spec["wrists"]
        self.register_buffer(
            "offsets", torch.tensor([b["pos"] for b in self.bodies], dtype=torch.float64)
        )
        self.register_buffer(
            "rotations",
            quat_to_matrix(torch.tensor([b["quat_wxyz"] for b in self.bodies], dtype=torch.float64)),
        )
        self.register_buffer(
            "anchors", torch.tensor([b["joint_pos"] for b in self.bodies], dtype=torch.float64)
        )
        axes = torch.tensor([b["axis"] for b in self.bodies], dtype=torch.float64)
        x, y, z = axes.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
        self.register_buffer("skew", skew)
        self.register_buffer("skew2", skew @ skew)
        self.needed = set()
        for wrist in self.wrists:
            while wrist >= 0:
                self.needed.add(wrist)
                wrist = self.bodies[wrist]["parent"]

    def _frames(self, q, needed):
        if q.shape[-1] != len(self.joint_names):
            raise ValueError("Expected the canonical 29 G1 joint positions")
        pos, rot = {}, {}
        eye = torch.eye(3, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 3, 3)
        zero = torch.zeros_like(q[..., :3])
        for i, b in enumerate(self.bodies):
            if needed is not None and i not in needed:
                continue
            if b["parent"] < 0:
                pos[i], rot[i] = zero, eye
                continue
            j = b["joint_index"]
            base_r, base_p = self.rotations[i].to(q), self.offsets[i].to(q)
            if j >= 0:
                angle = q[..., j, None, None]
                rj = eye + angle.sin() * self.skew[i].to(q) + (1 - angle.cos()) * self.skew2[i].to(q)
                anchor = self.anchors[i].to(q)
                local_p = base_p + apply_rotation(base_r, anchor - apply_rotation(rj, anchor))
                local_r = base_r @ rj
            else:
                local_r, local_p = base_r, base_p
            parent = b["parent"]
            pos[i] = pos[parent] + apply_rotation(rot[parent], local_p)
            rot[i] = rot[parent] @ local_r
        return pos, rot

    def forward(self, q):
        pos, rot = self._frames(q, self.needed)
        return torch.stack([pos[i] for i in self.wrists], -2), torch.stack(
            [rot[i] for i in self.wrists], -3
        )

    def forward_all(self, q):
        """All 38 body frames in root coordinates, including both legs and fixed bodies."""
        pos, rot = self._frames(q, None)
        return torch.stack([pos[i] for i in range(len(self.bodies))], -2), torch.stack(
            [rot[i] for i in range(len(self.bodies))], -3
        )
