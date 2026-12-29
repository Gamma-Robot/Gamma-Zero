"""One causal stream of gamma-zero predictions, using only native Arena observations."""

import base64
import gc
import hashlib
import time

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from .catalog import PROTOCOL, ROOT, TASKS, asset, read, require, settings
from gamma_zero.artifacts import check_file
from gamma_zero.loading import load_policy, load_vae
from .observation import CLOSE, Proprioception
from gamma_zero.sampling import Replay, image_tensor, sample_joint


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def example(task):
    """Return a deterministic example based on the first recorded frame."""
    folder = ROOT / "examples" / "humanoidarena"
    info = read(folder / f"{task}.json")
    require(info["task"] == TASKS[task]["environment"], "Example task mismatch")
    with Image.open(folder / f"{task}.png") as im:
        pixels = im.convert("RGB").tobytes()
    require(hashlib.sha256(pixels).hexdigest() == info["rgb_sha256"], "Example image mismatch")
    im = dict(shape=[480, 640, 3], dtype="uint8", data_b64=base64.b64encode(pixels).decode("ascii"))
    return info["episode_seed"], dict(
        task=info["task"], observation=dict(images={"front": im}, state=info["state"])
    )


def unpack(payload, task):
    require(payload["task"] == TASKS[task]["environment"], "This policy is serving a different task")
    obs = payload["observation"]
    require("measured_robot_state" not in obs, "Use the standard Arena observation interface")
    front = obs["images"]["front"]
    require(
        front["shape"] == [480, 640, 3] and front["dtype"] == "uint8",
        "Expected one 640 x 480 RGB frame",
    )
    rgb = np.frombuffer(base64.b64decode(front["data_b64"], validate=True), dtype=np.uint8).reshape(
        front["shape"]
    )
    require(np.ptp(rgb) > 0, "Blank front camera")
    state = np.asarray(obs["state"], dtype=np.float32)
    require(state.shape == (64,) and np.isfinite(state).all(), "Expected 64 finite state values")
    return rgb, state


def load_model(mode, cfg, architecture, device, eager):
    weights = check_file(ROOT / mode / cfg["checkpoint"], cfg)
    norm_path = weights.with_name("normalization.json").relative_to(ROOT)
    stats = read(asset(norm_path.as_posix()))
    model = load_policy(architecture, weights, stats, device)
    if not eager:
        model.velocities = Replay(model.velocities)
    return model


class Policy:
    """A single simulation owns this state. Use one server per concurrent simulation."""

    def __init__(self, mode, *, eager=False):
        self.mode = mode
        self.configs = settings(mode)
        self.eager = eager
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A CUDA GPU with bfloat16 support is required for inference")
        self.device = torch.device("cuda:0")
        self.architecture = read(asset("assets/architecture.json"))
        self.contexts = load_file(str(asset("assets/prompts.safetensors")), device="cpu")
        for task in TASKS:
            require(
                tuple(self.contexts[task + ".context"].shape) == (128, 4096),
                f"Invalid prompt for {task}",
            )
            require(tuple(self.contexts[task + ".mask"].shape) == (128,), f"Invalid mask for {task}")
        self.vae = load_vae(asset("assets/vae.safetensors"), self.device)
        self.to_proprio = Proprioception()
        self.generator = torch.Generator(device=self.device)
        self.model = None
        self.task = None
        self.reset(20261013)

    def prepare(self, task):
        """Load the next task. Keep a shared policy resident across task boundaries."""
        cfg = self.configs[task]
        if self.model is None or self.cfg["sha256"] != cfg["sha256"]:
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()
            self.model = load_model(self.mode, cfg, self.architecture, self.device, self.eager)
        self.task = task
        self.cfg = cfg
        self.context = self.contexts[task + ".context"].unsqueeze(0).to(self.device).float()
        self.mask = self.contexts[task + ".mask"].unsqueeze(0).to(self.device)
        self.reset(20261013)
        return self.info()

    def info(self):
        return dict(
            project="gamma-zero",
            mode=self.mode,
            task=self.task,
            environment=TASKS[self.task]["environment"],
            gpu=torch.cuda.get_device_name(0),
            graph=not self.eager,
            **self.cfg,
        )

    def reset(self, seed=None):
        # Arena sends a seeded reset followed by an unseeded reset at episode start.
        if seed is not None:
            self.seed = int(seed)
        self.generator.manual_seed(self.seed)
        self.previous = np.zeros(14, np.float32)
        self.call = 0

    @torch.inference_mode()
    def step(self, payload):
        if self.model is None:
            raise RuntimeError("Call prepare(task) before inference")
        start = time.monotonic()
        rgb, state = unpack(payload, self.task)
        proprio = self.to_proprio(state, self.previous)
        pixels = image_tensor(rgb, self.architecture["image_size"]).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latent = self.vae.encode(pixels.to(torch.bfloat16), device=self.device)
            action, motion = sample_joint(
                self.model,
                latent,
                self.context,
                self.mask,
                proprio[None].to(self.device),
                steps=self.cfg["denoise_steps"],
                temperature=self.cfg["temperature"],
                generators=self.generator,
            )
        motion = motion[0].float().cpu().numpy()
        action = action[0].float().cpu().numpy()
        require(
            motion.shape == (48, 64)
            and action.shape == (48, 32)
            and np.isfinite(motion).all()
            and np.isfinite(action).all(),
            "Invalid policy output",
        )
        length = self.cfg["execute_steps"]
        fingers = action[:length, 18:].reshape(-1, 2, 7)
        grip = ((fingers * CLOSE).sum(-1) / (CLOSE**2).sum(-1)).clip(0, 1)
        closed = grip >= PROTOCOL["hand_threshold"]
        chunk = np.column_stack((motion[:length], closed)).astype(np.float32)
        # Retain the command at the end of the transmitted prefix.
        next_hand = (closed[-1].astype(np.float32)[:, None] * CLOSE).reshape(-1)
        event = dict(
            event="infer",
            task=self.task,
            call=self.call,
            episode_seed=self.seed,
            wall_s=round(time.monotonic() - start, 5),
            rgb_sha256=digest(rgb),
            state_hash=digest(state),
            previous_hand=self.previous.tolist(),
            next_hand=next_hand.tolist(),
            grip=grip.tolist(),
            closed_count=closed.sum(0).tolist(),
            last_closed=closed[-1].tolist(),
            shape=list(chunk.shape),
            rms=float(np.sqrt(np.mean(chunk[:, :64] ** 2))),
            action_hash=digest(chunk),
            first_hash=digest(chunk[0]),
            observation_state=state.tolist(),
            first_action=chunk[0].tolist(),
        )
        self.previous = next_hand.copy()
        self.call += 1
        return {"latent64_chunk": chunk.tolist()}, event

    def infer(self, payload):
        return self.step(payload)[0]


def run_example(policy, task, *, check_reset=True):
    seed, obs = example(task)
    policy.prepare(task)
    policy.reset(seed)
    policy.reset()
    result = np.array([policy.infer(obs)["latent64_chunk"] for _ in range(2)], dtype="<f4")
    if check_reset:
        policy.reset(seed)
        replay = np.array(policy.infer(obs)["latent64_chunk"], dtype="<f4")
        require(np.array_equal(result[0], replay), "Seeded reset did not reproduce the first chunk")
    return result
