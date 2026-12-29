"""Motion expert: noisy body tokens + timestep only. Conditions arrive through MoT."""

import torch
from torch import nn

from .vendor.wan.wan_video_dit import (
    GateModule,
    SelfAttention,
    precompute_freqs_cis,
    sinusoidal_embedding_1d,
)


class MotionBlock(nn.Module):
    def __init__(self, hidden_dim, attn_head_dim, num_heads, ffn_dim, eps):
        super().__init__()
        self.hidden_dim, self.attn_head_dim = hidden_dim, attn_head_dim
        self.num_heads, self.ffn_dim = num_heads, ffn_dim
        self.self_attn = SelfAttention(hidden_dim, attn_head_dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, hidden_dim) / hidden_dim**0.5)
        self.gate = GateModule()
        # Deliberately no text embedding, cross-attention, proprio encoder or image encoder.


class MotionDiT(nn.Module):
    def __init__(
        self,
        hidden_dim,
        ffn_dim,
        num_layers,
        num_heads,
        attn_head_dim,
        freq_dim=256,
        eps=1e-6,
        motion_dim=38,
        use_gradient_checkpointing=False,
    ):
        super().__init__()
        self.hidden_dim, self.freq_dim, self.motion_dim = hidden_dim, freq_dim, motion_dim
        self.num_heads, self.attn_head_dim = num_heads, attn_head_dim
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.motion_encoder = nn.Linear(motion_dim, hidden_dim)
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6))
        self.blocks = nn.ModuleList(
            [MotionBlock(hidden_dim, attn_head_dim, num_heads, ffn_dim, eps) for _ in range(num_layers)]
        )
        self.head = nn.Linear(hidden_dim, motion_dim)
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1024)

    def pre_dit(self, noisy_motion, timestep):
        b, length, width = noisy_motion.shape
        if width != self.motion_dim or length > len(self.freqs) or timestep.shape != (b,):
            raise ValueError("Invalid motion shape, horizon, or batch timesteps")
        time = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        return dict(
            tokens=self.motion_encoder(noisy_motion),
            freqs=self.freqs[:length, None].to(noisy_motion.device),
            t_mod=self.time_projection(time).unflatten(1, (6, self.hidden_dim)),
            context=None,
            context_mask=None,
        )
