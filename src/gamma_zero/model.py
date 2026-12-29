"""Video, end-effector and whole-body motion experts for gamma-zero."""

import torch
from torch import nn

from .kinematics import G1Kinematics
from .motion_dit import MotionDiT
from .vendor.wan.action_dit import ActionDiT
from .vendor.wan.mot import MoT
from .vendor.wan.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .vendor.wan.wan_video_dit import WanVideoDiT


class Normalizer(nn.Module):
    def __init__(self, stats):
        super().__init__()
        for name, width in zip(("action", "motion", "proprio"), (32, 64, 38), strict=True):
            for field in ("mean", "scale"):
                value = torch.tensor(stats[name][field], dtype=torch.float32, device="cpu")
                if (
                    value.shape != (width,)
                    or not torch.isfinite(value).all()
                    or (field == "scale" and (value <= 0).any())
                ):
                    raise ValueError("Invalid normalization statistics")
                self.register_buffer(f"{name}_{field}", value)

    def encode(self, name, x):
        return (x - getattr(self, f"{name}_mean")) / getattr(self, f"{name}_scale")

    def decode(self, name, x):
        return x * getattr(self, f"{name}_scale") + getattr(self, f"{name}_mean")


def build_attention_mask(video_length, first_frame_length, action_length, motion_length, device):
    """Return the released mask with queries on rows and keys on columns."""
    v, v0, a, m = video_length, first_frame_length, action_length, motion_length
    mask = torch.zeros(v + a + m, v + a + m, dtype=torch.bool, device=device)
    mask[:v0, :v0] = True  # The observed frame is isolated.
    mask[v0 : v + a, : v + a] = True  # Future video and action attend to one another.
    mask[v + a :, v:] = True  # Body motion reads action and motion tokens.
    return mask


class GammaZero(nn.Module):
    def __init__(self, config, stats):
        super().__init__()
        if config["wam_attention_mode"] != "mutual" or config["motion_attend_v0"] is not False:
            raise ValueError("Incompatible attention settings")
        vc, ac, mc = config["video"], config["action"], config["motion"]
        self.action_dim, self.motion_dim, self.proprio_dim = 32, 64, 38
        if ac["action_dim"] != self.action_dim or mc["motion_dim"] != self.motion_dim:
            raise ValueError("Expected 32 action and 64 motion channels")
        if vc["text_dim"] != ac["text_dim"]:
            raise ValueError("Video and action must use the same text/proprio context width")
        if (
            vc.get("action_conditioned", False)
            or vc.get("video_attention_mask_mode") != "first_frame_causal"
        ):
            raise ValueError(
                "MoT requires action_conditioned=False and first_frame_causal video attention"
            )
        if tuple(vc["patch_size"])[0] != 1 or not vc["seperated_timestep"]:
            raise ValueError(
                "Clean first-frame conditioning requires temporal patch=1 and separate timesteps"
            )
        self.mot = MoT(
            {"video": WanVideoDiT(**vc), "action": ActionDiT(**ac), "motion": MotionDiT(**mc)},
            mot_checkpoint_mixed_attn=False,
        )
        self.proprio_encoder = nn.Linear(self.proprio_dim, vc["text_dim"])

        self.normalizer = Normalizer(stats)
        self.fk = G1Kinematics().float()
        with torch.device("cpu"):
            self.action_schedule = WanContinuousFlowMatchScheduler(
                shift=config.get("action_shift", 5.0)
            )
            self.video_schedule = WanContinuousFlowMatchScheduler(shift=config.get("video_shift", 5.0))

    def velocities(
        self,
        video,
        action,
        motion,
        video_t,
        action_t,
        context,
        context_mask,
        proprio,
    ):
        if video.ndim != 5 or video.shape[2] < 2:
            raise ValueError("mutual attention requires current and future video latents")
        experts = self.mot.mixtures
        prop = self.proprio_encoder(proprio).unsqueeze(1)
        context = torch.cat((context, prop), 1)
        proprio_mask = torch.ones_like(context_mask[:, :1], dtype=torch.bool)
        context_mask = torch.cat((context_mask.bool(), proprio_mask), 1)
        v = experts["video"].pre_dit(
            video, video_t, context, context_mask, fuse_vae_embedding_in_latents=True
        )
        a = experts["action"].pre_dit(action, action_t, context, context_mask)
        m = experts["motion"].pre_dit(
            motion, action_t
        )  # No direct context / proprio / image arguments.
        pre = dict(video=v, action=a, motion=m)
        mask = build_attention_mask(
            v["tokens"].shape[1],
            v["meta"]["tokens_per_frame"],
            action.shape[1],
            motion.shape[1],
            video.device,
        )
        states = self.mot(
            embeds_all={k: s["tokens"] for k, s in pre.items()},
            attention_mask=mask,
            freqs_all={k: s["freqs"] for k, s in pre.items()},
            context_all={
                "video": {"context": v["context"], "mask": v["context_mask"]},
                "action": {"context": a["context"], "mask": a["context_mask"]},
                "motion": None,
            },
            t_mod_all={k: s["t_mod"] for k, s in pre.items()},
        )
        return dict(
            video=experts["video"].post_dit(states["video"], v),
            action=experts["action"].head(states["action"]),
            motion=experts["motion"].head(states["motion"]),
        )
