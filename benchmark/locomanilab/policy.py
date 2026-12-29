"""LocoManiLab policy for gamma-zero: observations in, 48-step motion chunks out."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from .catalog import (
    MODES,
    ROOT,
    asset,
    checksums,
    read,
    require,
    settings,
    verify_sonic_controller,
)
from gamma_zero.artifacts import check_file
from gamma_zero.loading import load_policy, load_vae
from .observation import GROUPS, PROMPT_KEY, Proprioception, extract_prompt, extract_rgb
from gamma_zero.sampling import HORIZON, image_tensor, sample_joint


class LocoManiLabPolicy:
    def __init__(
        self,
        mode: str,
        *,
        checkpoint: str | Path | None = None,
        sonic_policy: str | Path | None = None,
        steps: int = 10,
        seed: int = 20261013,
        initial_prompt: str | None = None,
        verify: bool = True,
        compile_model: bool = False,
        max_batch_size: int = 1,
    ) -> None:
        require(mode in MODES, f"Unknown mode {mode!r}; expected one of {MODES}")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A CUDA GPU with bfloat16 support is required for inference")
        if int(steps) <= 0:
            raise ValueError("steps must be positive")
        self.mode = mode
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.manifest = settings(mode)
        self.steps = int(steps)
        self.seed = int(seed)
        self.initial_prompt = initial_prompt
        self.max_batch_size = max(1, int(max_batch_size))
        self.compile_model = bool(compile_model)

        architecture = read(asset("assets/architecture.json", verify=verify))
        require(isinstance(architecture, dict), "Invalid architecture.json")
        require(
            int(architecture.get("horizon", 0)) == HORIZON,
            f"architecture horizon must be {HORIZON}",
        )
        require(
            int(architecture.get("proprio_dim", 0)) == 38,
            "architecture proprio_dim must be 38",
        )
        image_size = architecture.get("image_size")
        require(
            isinstance(image_size, (list, tuple))
            and len(image_size) == 2
            and all(isinstance(value, int) and value > 0 for value in image_size),
            f"Invalid architecture image_size: {image_size!r}",
        )
        require(isinstance(architecture.get("model"), dict), "Missing model config")
        require(
            self.manifest["horizon"] == int(architecture["horizon"]),
            "Inference manifest and architecture disagree on horizon",
        )
        self.architecture = architecture
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.horizon = int(architecture["horizon"])

        default_weights = (ROOT / mode / self.manifest["checkpoint"]).resolve()
        if checkpoint is None:
            weights = default_weights
        else:
            raw = Path(checkpoint).expanduser()
            if raw.is_dir():
                raw = raw / "model.safetensors"
            weights = raw.resolve()
        if verify and weights == default_weights:
            check_file(weights, self.manifest)
        else:
            require(weights.is_file(), f"Missing checkpoint {weights}")
        self.checkpoint = weights

        norm_rel = Path(self.manifest["normalization"])
        norm_candidates = (
            [weights.with_name("normalization.json"), ROOT / mode / norm_rel, ROOT / norm_rel]
            if checkpoint is not None
            else [ROOT / mode / norm_rel, weights.with_name("normalization.json"), ROOT / norm_rel]
        )
        norm_path = next((path for path in norm_candidates if path.is_file()), None)
        require(norm_path is not None, f"Missing normalization.json for {weights}")
        if verify:
            table = checksums()
            keys = [
                norm_path.relative_to(ROOT).as_posix() if norm_path.is_relative_to(ROOT) else None,
                (Path(mode) / norm_rel).as_posix(),
                norm_rel.as_posix(),
            ]
            for key in keys:
                if key is not None and key in table:
                    check_file(norm_path, table[key])
                    break
        self.normalization_path = norm_path

        prompts_path = asset(self.manifest["prompts"], verify=verify)
        prompts_index_path = asset(self.manifest["prompts_index"], verify=verify)
        index = read(prompts_index_path)
        require(isinstance(index, dict), f"Invalid prompt index {prompts_index_path}")
        require(index.get("mode") == mode, f"Prompt index mode mismatch in {prompts_index_path}")
        max_length = index.get("max_length")
        text_dim = index.get("text_dim")
        require(
            isinstance(max_length, int) and max_length > 0,
            f"Invalid max_length in {prompts_index_path}",
        )
        require(
            isinstance(text_dim, int) and text_dim > 0,
            f"Invalid text_dim in {prompts_index_path}",
        )
        prompt_entries = index.get("prompts")
        require(
            isinstance(prompt_entries, dict) and bool(prompt_entries),
            f"No prompts in {prompts_index_path}",
        )
        self.contexts = load_file(str(prompts_path), device="cpu")
        self.prompts: dict[str, str] = {}
        for prompt, key in prompt_entries.items():
            require(
                isinstance(prompt, str) and bool(prompt.strip()),
                f"Invalid prompt text in {prompts_index_path}",
            )
            require(
                isinstance(key, str) and bool(key),
                f"Invalid prompt key for {prompt!r} in {prompts_index_path}",
            )
            context_key, mask_key = f"{key}.context", f"{key}.mask"
            require(
                context_key in self.contexts and mask_key in self.contexts,
                f"Missing prompt tensors for {key} in {prompts_path}",
            )
            context = self.contexts[context_key]
            mask = self.contexts[mask_key]
            require(
                tuple(context.shape) == (max_length, text_dim),
                f"Invalid context shape for {key}: {tuple(context.shape)}",
            )
            require(
                tuple(mask.shape) == (max_length,),
                f"Invalid mask shape for {key}: {tuple(mask.shape)}",
            )
            require(mask.dtype == torch.bool, f"Invalid mask dtype for {key}: {mask.dtype}")
            self.prompts[prompt] = key
        self.prompts_path = prompts_path
        self.prompts_index_path = prompts_index_path

        self.sonic_policy = (
            verify_sonic_controller(sonic_policy) if sonic_policy is not None else None
        )

        self.model = load_policy(
            architecture, weights, read(norm_path), self.device, parameter_dtype=torch.bfloat16
        )
        self.vae = load_vae(
            asset("assets/vae.safetensors", verify=verify),
            self.device,
            batch_size=self.max_batch_size,
        )

        self.proprioception = Proprioception()
        self.generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self._generators: dict[str, torch.Generator] = {}
        self.calls = 0
        self._velocities_fn = (
            torch.compile(self.model.velocities, mode="default")
            if self.compile_model
            else self.model.velocities
        )

    def info(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "checkpoint": str(self.checkpoint),
            "normalization": str(self.normalization_path),
            "prompts": str(self.prompts_path),
            "horizon": self.horizon,
            "image_size": list(self.image_size),
            "steps": self.steps,
            "seed": self.seed,
            "device": str(self.device),
            "compile": self.compile_model,
            "max_batch_size": self.max_batch_size,
            "sonic_policy": str(self.sonic_policy) if self.sonic_policy is not None else None,
        }

    # ---------------------------------------------------------------- inputs
    def context(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt not in self.prompts:
            raise ValueError(f"prompt has no UMT5 context in {self.prompts_path}: {prompt!r}")
        key = self.prompts[prompt]
        return (
            self.contexts[f"{key}.context"][None].float().to(self.device),
            self.contexts[f"{key}.mask"][None].to(self.device),
        )

    def prompt_of(self, obs: dict[str, Any]) -> str:
        return extract_prompt(obs, self.initial_prompt)

    def _generator_for(self, options: dict[str, Any] | None = None) -> torch.Generator:
        sid = (options or {}).get("session_id")
        if not sid:
            return self.generator
        sid = str(sid)
        generator = self._generators.get(sid)
        if generator is None:
            generator = torch.Generator(device=self.device).manual_seed(self.seed)
            self._generators[sid] = generator
        return generator

    # ---------------------------------------------------------------- inference
    @torch.inference_mode()
    def predict(
        self, obs: dict[str, Any], generator: torch.Generator | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        context, mask = self.context(self.prompt_of(obs))
        proprio = self.proprioception(obs).to(self.device)
        pixels = image_tensor(extract_rgb(obs), self.image_size).to(self.device)
        gen = generator if generator is not None else self.generator
        with torch.autocast("cuda", dtype=torch.bfloat16):
            current = self.vae.encode(pixels, device=self.device)
            action, motion = sample_joint(
                self.model,
                current,
                context,
                mask,
                proprio,
                steps=self.steps,
                generators=[gen],
                velocities_fn=self._velocities_fn,
            )
        action = action[0].float().cpu().numpy()
        motion = motion[0].float().cpu().numpy()
        if action.shape != (self.horizon, 32) or motion.shape != (self.horizon, 64):
            raise ValueError(f"unexpected output shapes {action.shape} {motion.shape}")
        if not (np.isfinite(action).all() and np.isfinite(motion).all()):
            raise FloatingPointError("nonfinite model output")
        return action, motion

    @torch.inference_mode()
    def predict_batch(
        self,
        observations: list[dict[str, Any]],
        generators: list[torch.Generator] | torch.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        batch = len(observations)
        if batch <= 0:
            raise ValueError("empty batch")
        if isinstance(generators, torch.Generator):
            gens = [generators]
        else:
            gens = list(generators)
        if len(gens) != batch:
            raise ValueError(f"expected {batch} generators, got {len(gens)}")
        if batch == 1:
            action, motion = self.predict(observations[0], generator=gens[0])
            return action[None], motion[None]

        target_b = (
            self.max_batch_size if (self.compile_model and batch < self.max_batch_size) else batch
        )
        contexts, masks, props, pixel_list = [], [], [], []
        for obs in observations:
            context, mask = self.context(self.prompt_of(obs))
            contexts.append(context)
            masks.append(mask)
            props.append(self.proprioception(obs))
            pixel_list.append(image_tensor(extract_rgb(obs), self.image_size))
        context = torch.cat(contexts, dim=0)
        mask = torch.cat(masks, dim=0)
        proprio = torch.cat(props, dim=0).to(self.device)
        pixels = torch.cat(pixel_list, dim=0).to(self.device)
        if target_b > batch:
            extra = target_b - batch
            pixels = torch.cat((pixels, pixels[:1].expand(extra, *pixels.shape[1:])), dim=0)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            current = self.vae.encode(pixels, device=self.device)
            action, motion = sample_joint(
                self.model,
                current[:batch],
                context,
                mask,
                proprio,
                steps=self.steps,
                generators=gens,
                velocities_fn=self._velocities_fn,
                pad_to=target_b,
            )
        action_np = action.float().cpu().numpy()
        motion_np = motion.float().cpu().numpy()
        if action_np.shape != (batch, self.horizon, 32) or motion_np.shape != (
            batch,
            self.horizon,
            64,
        ):
            raise ValueError(
                f"unexpected output shapes {action_np.shape} {motion_np.shape}"
            )
        if not (np.isfinite(action_np).all() and np.isfinite(motion_np).all()):
            raise FloatingPointError("nonfinite batched model output")
        return action_np, motion_np

    # ---------------------------------------------------------------- endpoints
    def ping(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "message": "gamma-zero locomanilab policy server",
            "mode": self.mode,
            "checkpoint": str(self.checkpoint),
        }

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        options = options if isinstance(options, dict) else {}
        reset_requested = bool(options.get("reset_generator")) or options.get("seed") is not None
        if not reset_requested:
            return {"status": "reset"}
        seed = self.seed if options.get("seed") is None else int(options["seed"])
        sid = options.get("session_id")
        if sid:
            key = str(sid)
            generator = self._generators.get(key)
            if generator is None:
                generator = torch.Generator(device=self.device)
                self._generators[key] = generator
            generator.manual_seed(seed)
        else:
            self.generator.manual_seed(seed)
        return {"status": "reset"}

    def get_modality_config(self) -> dict[str, Any]:
        return {}

    def end_session(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        sid = (options or {}).get("session_id")
        if sid:
            self._generators.pop(str(sid), None)
        return {"status": "ok"}

    def get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        t0 = time.monotonic()
        action, motion = self.predict(observation, generator=self._generator_for(options))
        self.calls += 1
        info = {"inference_time_s": time.monotonic() - t0, "chunk_horizon": self.horizon}
        if self.calls <= 3 or self.calls % 200 == 0:
            print(
                json.dumps({"event": "gamma_zero_inference", "call": self.calls, **info}),
                flush=True,
            )
        return {
            "action.motion_token": np.ascontiguousarray(motion, np.float32),
            "action.left_hand_joints": np.ascontiguousarray(action[:, 18:25], np.float32),
            "action.right_hand_joints": np.ascontiguousarray(action[:, 25:32], np.float32),
        }, info

    def get_actions_batch(
        self, items: list[tuple[dict[str, Any], dict[str, Any] | None]]
    ) -> list[tuple[dict[str, np.ndarray], dict[str, Any]]]:
        if not items:
            return []
        t0 = time.monotonic()
        observations = [obs for obs, _ in items]
        generators = [self._generator_for(opts) for _, opts in items]
        actions, motions = self.predict_batch(observations, generators)
        dt = time.monotonic() - t0
        batch = len(items)
        out: list[tuple[dict[str, np.ndarray], dict[str, Any]]] = []
        for i in range(batch):
            self.calls += 1
            info = {"inference_time_s": dt, "batch_size": batch, "chunk_horizon": self.horizon}
            if self.calls <= 3 or self.calls % 200 == 0:
                print(
                    json.dumps({"event": "gamma_zero_inference", "call": self.calls, **info}),
                    flush=True,
                )
            out.append(
                (
                    {
                        "action.motion_token": np.ascontiguousarray(motions[i], np.float32),
                        "action.left_hand_joints": np.ascontiguousarray(
                            actions[i, :, 18:25], np.float32
                        ),
                        "action.right_hand_joints": np.ascontiguousarray(
                            actions[i, :, 25:32], np.float32
                        ),
                    },
                    info,
                )
            )
        return out

    def warmup(self) -> None:
        prompt = self.initial_prompt if self.initial_prompt in self.prompts else next(iter(self.prompts))
        state = {key: np.zeros((1, 1, width), np.float32) for key, width in GROUPS}
        state["root_orientation"] = np.array([[[1, 0, 0, 0]]], np.float32)
        obs = {
            "video": {"ego_view": np.zeros((1, 1, 240, 320, 3), np.uint8)},
            "state": state,
            "language": {PROMPT_KEY: [[prompt]]},
        }
        self.predict(obs)
        if self.max_batch_size > 1:
            dummy_generators = [
                torch.Generator(device=self.device).manual_seed(self.seed)
                for _ in range(self.max_batch_size)
            ]
            self.predict_batch([obs] * self.max_batch_size, dummy_generators)
        # The warm-up must not shift the sampling stream of the real episodes.
        self.generator = torch.Generator(device=self.device).manual_seed(self.seed)

    def smoke_test(self, example_dir: str | Path | None = None) -> dict[str, Any]:
        folder = Path(example_dir) if example_dir is not None else ROOT / "examples" / "locomanilab"
        info_path = folder / f"{self.mode}.json"
        image_path = folder / f"{self.mode}.png"
        require(info_path.is_file(), f"Missing example metadata {info_path}")
        require(image_path.is_file(), f"Missing example image {image_path}")
        example = read(info_path)
        require(isinstance(example, dict), f"Invalid example metadata {info_path}")
        require(example.get("mode") == self.mode, f"Example mode mismatch in {info_path}")
        prompt = example.get("prompt")
        require(
            isinstance(prompt, str) and prompt in self.prompts,
            f"Example prompt has no context: {prompt!r}",
        )
        state_info = example.get("state")
        require(isinstance(state_info, dict), f"Missing example state in {info_path}")
        state = {name: np.asarray(values, dtype=np.float32) for name, values in state_info.items()}
        for key, _ in GROUPS:
            require(key in state, f"Example state missing {key!r}")
        require("root_orientation" in state, "Example state missing 'root_orientation'")
        with Image.open(image_path) as image:
            rgb = np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
        expected = example.get("rgb_sha256")
        require(isinstance(expected, str) and bool(expected), f"Missing rgb_sha256 in {info_path}")
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        require(digest == expected, f"Example image digest mismatch in {image_path}")
        seed = int(example.get("seed", self.seed))
        obs = {
            "video": {"ego_view": rgb},
            "state": state,
            "language": {PROMPT_KEY: [[prompt]]},
        }
        generator = torch.Generator(device=self.device).manual_seed(seed)
        action, motion = self.predict(obs, generator=generator)
        return {
            "event": "gamma_zero_smoke",
            "ok": True,
            "mode": self.mode,
            "task": example.get("task"),
            "prompt": prompt,
            "seed": seed,
            "steps": self.steps,
            "horizon": self.horizon,
            "rgb_sha256": digest,
            "action_shape": list(action.shape),
            "motion_shape": list(motion.shape),
            "action_sha256": hashlib.sha256(
                np.ascontiguousarray(action, dtype="<f4").tobytes()
            ).hexdigest(),
            "motion_sha256": hashlib.sha256(
                np.ascontiguousarray(motion, dtype="<f4").tobytes()
            ).hexdigest(),
            "action_rms": float(np.sqrt(np.mean(action.astype(np.float64) ** 2))),
            "motion_rms": float(np.sqrt(np.mean(motion.astype(np.float64) ** 2))),
        }


Policy = LocoManiLabPolicy
