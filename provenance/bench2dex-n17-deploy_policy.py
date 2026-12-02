"""Bench2Dex remote session for an archived RGB GR00T N1.7 task checkpoint."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from robots.joint_order_utils import reindex_canonical_to_runtime, reindex_runtime_to_canonical
from utils.seed_policy import seed_everything


class ArchiveSession:
    def __init__(self, contract, policy_context):
        self.profile = contract["profile"]
        self.names = self.profile["joint_names"]
        self.prompt = contract["job"]["prompt"]
        if self.profile["action_semantics"] != "absolute":
            raise ValueError("The Bench2Dex controller requires absolute joint targets")
        if len(set(self.names)) != len(self.names) or len(self.names) != self.profile["action_dim"]:
            raise ValueError("Inconsistent joint_names and action_dim in task_config.json")
        self.context = policy_context
        self.policy = self.context.__enter__()

    def reset(self, instruction=None, *, seed=None):
        if seed is not None:
            seed_everything(int(seed))
        self.policy.reset()

    @torch.inference_mode()
    def get_action_chunk(self, observation, instruction=None):
        if observation["robot_key"] != self.profile["robot_key"]:
            raise ValueError(f"Checkpoint expects {self.profile['robot_key']}, got {observation['robot_key']}")
        actual_prompt = instruction or observation.get("language")
        if actual_prompt and actual_prompt.strip() != self.prompt.strip():
            raise ValueError("Scene instruction differs from the archived task prompt")

        runtime_names = observation["joint_names"]
        if len(runtime_names) != len(self.names) or set(runtime_names) != set(self.names):
            raise ValueError("Simulator active joint names differ from the checkpoint")
        qpos = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        if qpos.shape != (len(runtime_names),) or not np.isfinite(qpos).all():
            raise ValueError("Invalid current joint positions")
        qpos = reindex_runtime_to_canonical(qpos, self.names, runtime_names, context="GR00T N1.7 state")
        video = {}
        for name, camera in self.profile["camera_map"].items():
            rgb = np.asarray(observation["observation"][camera]["rgb"])
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"{camera} must provide uint8 RGB at 640x480, got {rgb.shape} {rgb.dtype}")
            video[name] = rgb[None, None]
        outputs, _ = self.policy.get_action({
            "video": video,
            "state": {"qpos": qpos[None, None]},
            "language": {"annotation.human.action.task_description": [[self.prompt]]},
        })
        actions = np.asarray(outputs["qpos"], dtype=np.float32)
        expected = (1, self.profile["action_horizon"], len(self.names))
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite action chunk {expected}, got {actions.shape}")
        return reindex_canonical_to_runtime(actions[0], self.names, runtime_names, context="GR00T N1.7 actions")

    def update_after_action(self, observation, instruction=None):
        pass  # The RGB archive consumes a single frame per prediction.

    def close(self):
        self.context.__exit__(None, None, None)


def create_remote_session(config):
    checkpoint = Path(config["model_path"]).expanduser().resolve(strict=True)
    with (checkpoint / "archive_info.json").open() as stream:
        if json.load(stream)["variant"] != "gr00t_n17":
            raise ValueError("Select an RGB gr00t_n17 checkpoint")
    with (checkpoint / "task_config.json").open() as stream:
        contract = json.load(stream)
    loader_path = checkpoint.parents[2] / "_n17_runtime" / "loader.py"
    spec = importlib.util.spec_from_file_location("bench2dex_n17_archive_loader", loader_path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    context = loader.load_policy(checkpoint, device=config.get("device", "cuda:0"))
    return ArchiveSession(contract, context)
