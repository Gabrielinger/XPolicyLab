import numpy as np
import pytest

from XPolicyLab.policy.Pi_05_Piper_LiftAnything_Native import model

ARM_DIM = 6
EE_DIM = 1


def _observation():
    black = np.zeros((224, 224, 3), dtype=np.uint8)
    return {
        "instruction": "Pick up the object.",
        "state": {
            "arm_joint_state": np.array([0.0, 1.57, -1.3485, 0.0, 0.0, 0.0], dtype=np.float32),
            "ee_joint_state": np.array([1.0], dtype=np.float32),
        },
        "vision": {
            "cam_head": {"color": black},
            "cam_wrist": {"color": black.copy()},
            "cam_side": {"color": black.copy()},
        },
    }


def test_native_observation_uses_three_distinct_cameras_and_physical_gripper_state():
    encoded = model._encode_observation(_observation(), arm_dim=ARM_DIM, ee_dim=EE_DIM)

    assert encoded["observation/images/front"] is not encoded["observation/images/side"]
    assert encoded["observation/images/wrist"] is not encoded["observation/images/side"]
    np.testing.assert_allclose(encoded["observation/state"][:6], _observation()["state"]["arm_joint_state"])
    assert encoded["observation/state"][6] == pytest.approx(0.035)


def test_native_observation_requires_exact_policy_resolution():
    observation = _observation()
    observation["vision"]["cam_side"]["color"] = np.zeros((480, 640, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match=r"\(224, 224, 3\)"):
        model._encode_observation(observation, arm_dim=ARM_DIM, ee_dim=EE_DIM)


def test_native_actions_pass_arm_targets_through_and_convert_only_gripper_protocol():
    chunk = np.repeat(
        np.array([0.1, 1.2, -1.1, 0.2, -0.3, 0.4, -1.0], dtype=np.float32)[None],
        16,
        axis=0,
    )
    chunk[1, 6] = 1.0

    decoded = model._decode_actions(chunk, arm_dim=ARM_DIM, ee_dim=EE_DIM)

    np.testing.assert_array_equal(decoded[0]["arm_joint_state"], chunk[0, :6])
    np.testing.assert_array_equal(decoded[1]["arm_joint_state"], chunk[1, :6])
    np.testing.assert_allclose(decoded[0]["ee_joint_state"], [0.0])
    np.testing.assert_allclose(decoded[1]["ee_joint_state"], [1.0])


def test_native_action_contract_rejects_wrong_horizon():
    with pytest.raises(ValueError, match="shape"):
        model._decode_actions(np.zeros((15, 7), dtype=np.float32), arm_dim=ARM_DIM, ee_dim=EE_DIM)


def test_native_action_dimensions_come_from_the_environment_config(monkeypatch):
    monkeypatch.setattr(model, "get_robot_action_dim_info", lambda _: {"arm_dim": [ARM_DIM], "ee_dim": [EE_DIM]})

    assert model._resolve_action_dims("piper_single") == (ARM_DIM, EE_DIM)


@pytest.mark.parametrize(
    "action_dims",
    [
        {"arm_dim": [ARM_DIM, ARM_DIM], "ee_dim": [EE_DIM, EE_DIM]},
        {"arm_dim": [7], "ee_dim": [EE_DIM]},
        {"arm_dim": [ARM_DIM], "ee_dim": [2]},
    ],
)
def test_native_action_dimensions_reject_incompatible_robot_configs(monkeypatch, action_dims):
    monkeypatch.setattr(model, "get_robot_action_dim_info", lambda _: action_dims)

    with pytest.raises(ValueError, match="PIPER"):
        model._resolve_action_dims("piper_single")
