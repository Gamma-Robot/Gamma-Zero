"""Load the shared video encoder and a policy with its own normalization statistics."""

import torch
from safetensors.torch import load_file

from .artifacts import require
from .model import GammaZero
from .vendor.wan.wan_video_dit import precompute_freqs_cis, precompute_freqs_cis_3d
from .vendor.wan.wan_video_vae import WanVideoVAE38


def load_policy(architecture, weights, stats, device, *, parameter_dtype=None):
    with torch.device("meta"):
        model = GammaZero(architecture["model"], stats)
    state = load_file(str(weights), device="cpu")
    for key, buf in model.normalizer.named_buffers():
        name = f"normalizer.{key}"
        require(name in state, f"Missing {name} in {weights}")
        require(torch.equal(state[name], buf), f"Normalization mismatch for {key}")
    model.load_state_dict(state, strict=True, assign=True)
    del state
    # Rotary tables are runtime tensors and are not part of the checkpoint.
    for name, expert in model.mot.mixtures.items():
        builder = precompute_freqs_cis_3d if name == "video" else precompute_freqs_cis
        freq = builder(architecture["model"][name]["attn_head_dim"])
        expert.freqs = (
            tuple(x.to(device) for x in freq) if isinstance(freq, (tuple, list)) else freq.to(device)
        )
    if parameter_dtype is not None:
        # Only the experts are cast. Statistics retain their stored precision.
        for parameter in model.parameters():
            parameter.data = parameter.data.to(dtype=parameter_dtype)
    if (model.action_dim, model.motion_dim, model.proprio_dim) != (32, 64, 38):
        raise ValueError("expected action32, motion64 and proprio38")
    return model.to(device).eval().requires_grad_(False)


def load_vae(path, device, *, batch_size=1):
    vae = WanVideoVAE38()
    vae.encode_batch_size = batch_size
    vae.load_state_dict(load_file(str(path)), strict=True, assign=True)
    return vae.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
