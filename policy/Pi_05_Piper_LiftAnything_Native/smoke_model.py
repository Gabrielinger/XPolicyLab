from __future__ import annotations

import argparse
import json

import numpy as np

from XPolicyLab.policy.Pi_05_Piper_LiftAnything_Native.model import Model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    model = Model(
        {
            "task_name": "general_pickup_single",
            "env_cfg_type": "piper_single",
            "action_type": "joint",
            "eval_batch": False,
            "ckpt_name": args.checkpoint,
            "seed": 0,
        }
    )
    black = np.zeros((224, 224, 3), dtype=np.uint8)
    model.update_obs(
        {
            "instruction": "Pick up the scissors by 10 cm.",
            "state": {
                "arm_joint_state": np.array([0.0, 1.57, -1.3485, 0.0, 0.0, 0.0], dtype=np.float32),
                "ee_joint_state": np.ones(1, dtype=np.float32),
            },
            "vision": {
                "cam_head": {"color": black},
                "cam_wrist": {"color": black.copy()},
                "cam_side": {"color": black.copy()},
            },
        }
    )
    actions = model.get_action()
    if len(actions) != 16:
        raise ValueError(f"Expected 16 actions, got {len(actions)}")
    for index, action in enumerate(actions):
        if set(action) != {"arm_joint_state", "ee_joint_state"}:
            raise ValueError(f"Action {index} has unexpected keys: {sorted(action)}")
        if np.asarray(action["arm_joint_state"]).shape != (6,):
            raise ValueError(f"Action {index} arm shape is invalid")
        if np.asarray(action["ee_joint_state"]).shape != (1,):
            raise ValueError(f"Action {index} gripper shape is invalid")

    print(
        json.dumps(
            {
                "status": "pass",
                "action_horizon": len(actions),
                "first_action": {key: np.asarray(value).tolist() for key, value in actions[0].items()},
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
