from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from openpi.policies import piper_liftcube_policy, policy_config
from openpi.shared import normalize
from openpi.training import config as training_config

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info

_POLICY_DIR = Path(__file__).resolve().parent
_EXPECTED_CONFIG = "pi05_piper_liftanything_e500"
_EXPECTED_PARAMS_SHA256 = "b54a1a71b090b3734e89422a16a86c8369479cef7276035897de8765d5449f7b"
_EXPECTED_NORM_SHA256 = "dd31ac6cdd38e948d545bcdd2eb5897d7dbe384be99ea26362049e22dd4e6018"
_ASSET_ID = "tianwenqing/pi05_piper_liftanything"
_ACTION_HORIZON = 16
_NORM_HASH_PATH_AWARE = "path-aware"
_NORM_HASH_FILE_CONTENT = "file-content"


def _sha256_path(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(path)
    files = [path] if path.is_file() else sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    if not files:
        raise ValueError(f"Cannot hash empty path: {path}")
    digest = hashlib.sha256()
    for file_path in files:
        if file_path.is_symlink():
            raise ValueError(f"Refusing to hash symlink: {file_path}")
        relative = file_path.name if path.is_file() else file_path.relative_to(path).as_posix()
        digest.update(relative.encode())
        digest.update(b"\0")
        with file_path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _sha256_file_content(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.is_symlink():
        raise ValueError(f"Refusing to hash symlink: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_norm_stats(path: Path, *, mode: str) -> str:
    if mode == _NORM_HASH_PATH_AWARE:
        return _sha256_path(path)
    if mode == _NORM_HASH_FILE_CONTENT:
        return _sha256_file_content(path)
    raise ValueError(f"Unsupported norm hash mode: {mode}")


def _finite_vector(value: object, *, name: str, size: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must be numeric, got {array.dtype}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array.astype(np.float32, copy=False)


def _image(observation: dict[str, Any], camera: str) -> np.ndarray:
    vision = observation.get("vision")
    if not isinstance(vision, dict) or camera not in vision:
        raise KeyError(f"RoboDojo observation is missing vision.{camera}")
    camera_data = vision[camera]
    if not isinstance(camera_data, dict) or "color" not in camera_data:
        raise KeyError(f"RoboDojo observation is missing vision.{camera}.color")
    image = np.asarray(camera_data["color"])
    if image.shape != (224, 224, 3) or image.dtype != np.uint8:
        raise ValueError(f"{camera} must be HWC uint8 RGB with shape (224, 224, 3), got {image.dtype} {image.shape}")
    return np.ascontiguousarray(image)


def _resolve_action_dims(env_cfg_type: str) -> tuple[int, int]:
    action_dims = get_robot_action_dim_info(env_cfg_type)
    arm_dims = action_dims.get("arm_dim")
    ee_dims = action_dims.get("ee_dim")
    if not isinstance(arm_dims, list) or len(arm_dims) != 1:
        raise ValueError(f"PIPER policy requires one arm dimension, got {arm_dims}")
    if not isinstance(ee_dims, list) or len(ee_dims) != 1:
        raise ValueError(f"PIPER policy requires one gripper dimension, got {ee_dims}")

    arm_dim = int(arm_dims[0])
    ee_dim = int(ee_dims[0])
    expected_arm_dim = int(np.asarray(piper_liftcube_policy.ARM_LOWER).shape[0])
    if arm_dim != expected_arm_dim or ee_dim != 1:
        raise ValueError(
            f"PIPER action dimensions must be arm={expected_arm_dim}, gripper=1; got arm={arm_dim}, gripper={ee_dim}"
        )
    return arm_dim, ee_dim


def _encode_observation(observation: dict[str, Any], *, arm_dim: int, ee_dim: int) -> dict[str, Any]:
    state = observation.get("state")
    if not isinstance(state, dict):
        raise KeyError("RoboDojo observation is missing state")
    if "arm_joint_state" not in state or "ee_joint_state" not in state:
        raise KeyError("RoboDojo single-arm state requires arm_joint_state and ee_joint_state")
    arm = _finite_vector(state["arm_joint_state"], name="PIPER arm state", size=arm_dim)
    if np.any(arm < piper_liftcube_policy.ARM_LOWER) or np.any(arm > piper_liftcube_policy.ARM_UPPER):
        raise ValueError("PIPER arm state is outside joint limits")
    gripper = _finite_vector(state["ee_joint_state"], name="PIPER gripper state", size=ee_dim)
    if gripper[0] < 0.0 or gripper[0] > 1.0:
        raise ValueError(f"PIPER gripper state must be normalized to [0, 1], got {float(gripper[0])}")

    prompt = observation.get("instruction")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("RoboDojo instruction must be a non-empty string")

    return {
        "observation/images/front": _image(observation, "cam_head"),
        "observation/images/wrist": _image(observation, "cam_wrist"),
        "observation/images/side": _image(observation, "cam_side"),
        "observation/state": np.concatenate([arm, gripper * piper_liftcube_policy.GRIPPER_STATE_MAX]).astype(
            np.float32
        ),
        "prompt": prompt,
    }


def _decode_actions(value: object, *, arm_dim: int, ee_dim: int) -> list[dict[str, np.ndarray]]:
    actions = np.asarray(value)
    expected_shape = (_ACTION_HORIZON, arm_dim + ee_dim)
    if actions.shape != expected_shape:
        raise ValueError(f"PIPER action chunk must have shape {expected_shape}, got {actions.shape}")
    if not np.issubdtype(actions.dtype, np.number) or not np.all(np.isfinite(actions)):
        raise ValueError("PIPER action chunk must contain finite numeric values")
    if np.any(actions[:, :arm_dim] < piper_liftcube_policy.ARM_LOWER) or np.any(
        actions[:, :arm_dim] > piper_liftcube_policy.ARM_UPPER
    ):
        raise ValueError("PIPER action chunk exceeds PIPER joint limits")
    if np.any(actions[:, arm_dim:] < -1.0) or np.any(actions[:, arm_dim:] > 1.0):
        raise ValueError("PIPER gripper actions must be in [-1, 1]")

    return [
        {
            # Native PIPER: the six arm targets are passed through unchanged.
            "arm_joint_state": action[:arm_dim].astype(np.float32, copy=True),
            # RoboDojo's single-arm gripper protocol is [0, 1], whereas the
            # OpenPI PIPER output transform emits [-1, 1].
            "ee_joint_state": ((action[arm_dim:] + 1.0) / 2.0).astype(np.float32, copy=True),
        }
        for action in actions
    ]


class Model(ModelTemplate):
    POLICY_DIR = _POLICY_DIR
    EXPECTED_CONFIG = _EXPECTED_CONFIG
    EXPECTED_PARAMS_SHA256 = _EXPECTED_PARAMS_SHA256
    EXPECTED_NORM_SHA256 = _EXPECTED_NORM_SHA256
    ASSET_ID = _ASSET_ID
    NORM_HASH_MODE = _NORM_HASH_PATH_AWARE

    def __init__(self, model_cfg: dict[str, Any]):
        if model_cfg.get("task_name") != "general_pickup_single":
            raise ValueError("This policy only supports task_name=general_pickup_single")
        if model_cfg.get("env_cfg_type") != "piper_single":
            raise ValueError("This policy only supports env_cfg_type=piper_single")
        if model_cfg.get("action_type", "joint") != "joint":
            raise ValueError("This policy only supports joint actions")
        if bool(model_cfg.get("eval_batch", False)):
            raise ValueError("This policy is locked to eval_batch=false")

        self._arm_dim, self._ee_dim = _resolve_action_dims(model_cfg["env_cfg_type"])

        checkpoint = resolve_checkpoint_root(
            model_cfg,
            self.POLICY_DIR / "checkpoints",
            policy_dir=self.POLICY_DIR,
        )
        params_path = checkpoint / "params"
        norm_dir = checkpoint / "assets" / self.ASSET_ID
        norm_path = norm_dir / "norm_stats.json"
        params_sha = _sha256_path(params_path)
        norm_sha = _hash_norm_stats(norm_path, mode=self.NORM_HASH_MODE)
        if params_sha != self.EXPECTED_PARAMS_SHA256:
            raise ValueError(f"checkpoint params SHA256 mismatch: {params_sha}")
        if norm_sha != self.EXPECTED_NORM_SHA256:
            raise ValueError(f"norm_stats SHA256 mismatch: {norm_sha}")

        config = training_config.get_config(self.EXPECTED_CONFIG)
        config = dataclasses.replace(
            config,
            data=dataclasses.replace(config.data, expected_prompt=None),
        )
        data_config = config.data.create(config.assets_dirs, config.model)
        adapter = data_config.data_transforms.inputs[0]
        if not isinstance(adapter, piper_liftcube_policy.PiperInputs):
            raise TypeError(f"Expected PiperInputs, got {type(adapter).__name__}")
        if adapter.expected_prompt is not None or adapter.camera_mode != "3cam":
            raise ValueError("OpenPI PIPER input transform must use dynamic prompts and all three cameras")

        self.policy = policy_config.create_trained_policy(
            config,
            checkpoint,
            norm_stats=normalize.load(norm_dir),
        )
        self.model = self.policy
        self.seed = int(model_cfg.get("seed", 0))
        self._rng = np.random.default_rng(self.seed)
        self._observation: dict[str, Any] | None = None
        self._inference_index = 0

    def update_obs(self, obs):
        self._observation = _encode_observation(obs, arm_dim=self._arm_dim, ee_dim=self._ee_dim)

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError(f"This policy only supports one environment, got {len(obs_list)}")
        self.update_obs(obs_list[0])

    def get_action(self, **kwargs):
        if kwargs:
            raise ValueError(f"Unexpected inference kwargs: {sorted(kwargs)}")
        if self._observation is None:
            raise RuntimeError("update_obs must be called before get_action")
        noise = self._rng.standard_normal((_ACTION_HORIZON, 32), dtype=np.float32)
        response = self.policy.infer(self._observation, noise=noise)
        actions = _decode_actions(response["actions"], arm_dim=self._arm_dim, ee_dim=self._ee_dim)
        print(
            json.dumps(
                {
                    "event": "pi05_piper_native_inference",
                    "index": self._inference_index,
                    "prompt": self._observation["prompt"],
                    "policy_infer_ms": response.get("policy_timing", {}).get("infer_ms"),
                    "action_clip": response.get("action_clip"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        self._inference_index += 1
        return actions

    def get_action_batch(self, env_idx_list=None, **kwargs):
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise ValueError("This policy only supports one environment")
        return [self.get_action(**kwargs)]

    def reset(self):
        self._rng = np.random.default_rng(self.seed)
        self._observation = None
        self._inference_index = 0
