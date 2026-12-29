"""Joint flow matching with a pinned current-image latent."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

HORIZON = 48
# 48 control steps at video stride 4 give 13 frames and 4 Wan video latents.
VIDEO_LATENTS = 4


def image_tensor(rgb: np.ndarray, image_size: Sequence[int]) -> torch.Tensor:
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
    ):
        raise ValueError("rgb must be HWC RGB uint8")
    if len(image_size) != 2:
        raise ValueError("image_size must be (height, width)")
    height, width = int(image_size[0]), int(image_size[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_size must be positive")
    image = ImageOps.fit(Image.fromarray(rgb), (width, height), method=Image.Resampling.BICUBIC)
    return (
        torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None, :, None].float()
        / 127.5
        - 1
    )


@torch.no_grad()
def sample_joint(
    model: Any,
    current_latent: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    proprio: torch.Tensor,
    *,
    steps: int,
    generators: torch.Generator | Sequence[torch.Generator],
    velocities_fn: Callable[..., dict[str, torch.Tensor]] | None = None,
    pad_to: int | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if current_latent.ndim != 5 or current_latent.shape[2] != 1:
        raise ValueError("Inference observes exactly one current image latent")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if isinstance(generators, torch.Generator):
        gens = [generators]
    else:
        gens = list(generators)
    batch = current_latent.shape[0]
    if batch <= 0:
        raise ValueError("empty batch")
    if len(gens) != batch:
        raise ValueError(f"expected {batch} generators, got {len(gens)}")
    if any(not isinstance(g, torch.Generator) for g in gens):
        raise ValueError("generators must be torch.Generator instances")
    target_b = batch
    if pad_to is not None:
        target_b = int(pad_to)
        if target_b < batch:
            raise ValueError(f"pad_to ({target_b}) must be >= batch size ({batch})")
    device = current_latent.device
    velocity = velocities_fn if velocities_fn is not None else model.velocities

    def pad_rows(tensor: torch.Tensor, name: str) -> torch.Tensor:
        if tensor.shape[0] != batch:
            raise ValueError(f"{name} batch size {tensor.shape[0]} != {batch}")
        if target_b == batch:
            return tensor
        extra = target_b - batch
        return torch.cat((tensor, tensor[:1].expand(extra, *tensor.shape[1:])), dim=0)

    current = pad_rows(current_latent.float(), "current_latent")
    context = pad_rows(context, "context")
    context_mask = pad_rows(context_mask, "context_mask")
    proprio = pad_rows(proprio, "proprio")
    _, channels, _, height, width = current.shape

    # Draw all three tensors for a request before advancing to the next one.
    # Some clients share a generator across requests. Padding must never advance it.
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")

    def noise(generator, *shape: int) -> torch.Tensor:
        values = torch.randn((1, *shape), device=device, dtype=torch.float32, generator=generator)
        return values if temperature == 1.0 else values * temperature

    def draw(generator):
        return (
            noise(generator, HORIZON, model.action_dim),
            noise(generator, HORIZON, model.motion_dim),
            noise(generator, channels, VIDEO_LATENTS, height, width),
        )

    if batch == target_b == 1:
        action, motion, video = draw(gens[0])
    else:
        rows = [draw(g) for g in gens]
        rows.extend([rows[0]] * (target_b - batch))
        action, motion, video = (torch.cat(parts, dim=0) for parts in zip(*rows, strict=True))
    video[:, :, :1] = current.float()

    proprio_n = model.normalizer.encode("proprio", proprio.float())
    action_ts, action_ds = model.action_schedule.build_inference_schedule(
        steps, device, torch.float32
    )
    video_ts, video_ds = model.video_schedule.build_inference_schedule(
        steps, device, torch.float32
    )
    for at, ad, vt, vd in zip(action_ts, action_ds, video_ts, video_ds, strict=True):
        pred = velocity(
            video,
            action,
            motion,
            vt.expand(target_b),
            at.expand(target_b),
            context,
            context_mask,
            proprio_n,
        )
        action = model.action_schedule.step(pred["action"].float(), ad, action)
        motion = model.action_schedule.step(pred["motion"].float(), ad, motion)
        video = model.video_schedule.step(pred["video"].float(), vd, video)
        video[:, :, :1] = current.float()
    action = model.normalizer.decode("action", action[:batch])
    motion = model.normalizer.decode("motion", motion[:batch])
    return action, motion


class Replay:
    """Capture the velocity field only. Noise and controller state stay outside the graph."""

    def __init__(self, eager):
        self.eager = eager
        self.cache = {}

    def __call__(self, *args):
        signature = tuple((tuple(t.shape), t.dtype, t.device) for t in args)
        if signature not in self.cache:
            if len(self.cache) >= 7:
                raise RuntimeError("Unexpected input shape")
            inputs = [t.clone() for t in args]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.eager(*inputs)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                result = self.eager(*inputs)
            self.cache[signature] = (g, inputs, result)
        g, inputs, result = self.cache[signature]
        for target, source in zip(inputs, args, strict=True):
            target.copy_(source)
        g.replay()
        return result
