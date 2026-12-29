"""Map a LocoManiLab observation to proprio38, prompt text and RGB pixels."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from gamma_zero.proprio import proprio_from_arrays, wrist_features
from gamma_zero.kinematics import G1Kinematics

GROUPS = (
    ("left_leg", 6),
    ("right_leg", 6),
    ("waist", 3),
    ("left_arm", 7),
    ("left_hand", 7),
    ("right_arm", 7),
    ("right_hand", 7),
)
BODY = list(range(22)) + list(range(29, 36))
HANDS = list(range(22, 29)) + list(range(36, 43))
PROMPT_KEY = "annotation.human.task_description"


def latest(value: Any, width: int, name: str) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] != width or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite [..., {width}], got {a.shape}")
    rows = a.reshape(-1, width)
    if rows.shape[0] == 0:
        raise ValueError(f"{name}: no observations")
    return rows[-1]


class Proprioception:
    def __init__(self) -> None:
        self.fk = G1Kinematics().double()

    def __call__(self, obs: dict[str, Any]) -> torch.Tensor:
        state = obs["state"]
        q43 = np.concatenate([latest(state[k], w, f"state.{k}") for k, w in GROUPS])
        quat = latest(state["root_orientation"], 4, "state.root_orientation (wxyz)")
        n = np.linalg.norm(quat)
        if not 0.95 <= n <= 1.05:
            raise ValueError(f"root quaternion is not unit: {quat}")
        eef = wrist_features(self.fk, q43[BODY])
        proprio = proprio_from_arrays(
            eef,
            torch.from_numpy(quat / n).float(),
            torch.from_numpy(q43[HANDS]).float(),
        )
        if proprio.shape != (38,) or not bool(torch.isfinite(proprio).all()):
            raise ValueError(f"invalid proprioception: {tuple(proprio.shape)}")
        return proprio[None]


def extract_prompt(obs: dict[str, Any], fallback: str | None = None) -> str:
    language = obs.get("language")
    value = language.get(PROMPT_KEY, fallback) if isinstance(language, dict) else fallback
    while isinstance(value, (list, tuple)) or (
        isinstance(value, np.ndarray) and value.ndim > 0
    ):
        if len(value) == 0:
            break
        value = value[-1]
    if not isinstance(value, str) or not value.strip() or value.strip().lower() == "test":
        raise ValueError(f"no task prompt in the observation: {value!r}")
    return value


def extract_rgb(obs: dict[str, Any]) -> np.ndarray:
    rgb = np.asarray(obs["video"]["ego_view"])
    if rgb.dtype != np.uint8 or rgb.ndim < 3 or rgb.shape[-1] != 3:
        raise ValueError("expected uint8 [..., H, W, 3] ego_view")
    frames = rgb.reshape(-1, *rgb.shape[-3:])
    if frames.shape[0] == 0:
        raise ValueError("expected at least one ego_view frame")
    frame = frames[-1]
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError("empty ego_view frame")
    return np.ascontiguousarray(frame)
