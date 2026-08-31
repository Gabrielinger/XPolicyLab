from unittest.mock import call

import pytest

from XPolicyLab.policy.Pi_05_Piper_General_Pickup_Native import deploy, model
from XPolicyLab.policy.Pi_05_Piper_LiftAnything_Native.model import (
    Model as LiftAnythingModel,
)
from XPolicyLab.policy.Pi_05_Piper_LiftAnything_Native.model import _hash_norm_stats


def test_general_pickup_policy_pins_its_training_contract() -> None:
    assert issubclass(model.Model, LiftAnythingModel)
    assert model.Model.EXPECTED_CONFIG == "pi05_piper_general_pickup_smoke"
    assert (
        model.Model.EXPECTED_PARAMS_SHA256
        == "f1fe256d6376fea44759668ccdf4ef78a08df8c8760fa773671ee050347a0ea3"
    )
    assert (
        model.Model.EXPECTED_NORM_SHA256
        == "42663f5dac9dd084db021ff5c8cddf5bb770772328eee892bbb78d25ed5431ce"
    )
    assert model.Model.ASSET_ID == "tianwenqing/pi05_piper_general_pickup"
    assert model.Model.NORM_HASH_MODE == "file-content"


def test_general_pickup_norm_hash_matches_artifact_manifest_file_digest(
    tmp_path,
) -> None:
    norm_stats = tmp_path / "norm_stats.json"
    norm_stats.write_bytes(b'{"norm": "general-pickup"}\n')

    assert _hash_norm_stats(norm_stats, mode=model.Model.NORM_HASH_MODE) == (
        "ecb1b9b20b99aa4bb83334664562110db41b374d4b4d4c7a940a250c22b964dd"
    )


def test_norm_hash_rejects_unknown_mode(tmp_path) -> None:
    norm_stats = tmp_path / "norm_stats.json"
    norm_stats.write_text("{}\n")

    with pytest.raises(ValueError, match="Unsupported norm hash mode"):
        _hash_norm_stats(norm_stats, mode="unknown")


@pytest.mark.parametrize("value", [1, 2, 4, 8, 16])
def test_execute_steps_per_chunk_accepts_supported_values(
    monkeypatch, value: int
) -> None:
    monkeypatch.setenv(deploy.EXECUTE_STEPS_PER_CHUNK_ENV, str(value))

    assert deploy.get_execute_steps_per_chunk() == value


@pytest.mark.parametrize("value", ["", "0", "3", "04", "17", "four"])
def test_execute_steps_per_chunk_rejects_unsupported_values(
    monkeypatch, value: str
) -> None:
    monkeypatch.setenv(deploy.EXECUTE_STEPS_PER_CHUNK_ENV, value)

    with pytest.raises(ValueError, match=deploy.EXECUTE_STEPS_PER_CHUNK_ENV):
        deploy.get_execute_steps_per_chunk()


def test_execute_steps_per_chunk_defaults_to_four(monkeypatch) -> None:
    monkeypatch.delenv(deploy.EXECUTE_STEPS_PER_CHUNK_ENV, raising=False)

    assert deploy.get_execute_steps_per_chunk() == 4


class _TwoChunkEnvironment:
    def __init__(self) -> None:
        self.actions = []

    def is_episode_end(self) -> bool:
        return len(self.actions) >= 2

    def get_obs(self):
        return {"step": len(self.actions)}

    def take_action(self, action) -> None:
        self.actions.append(action)


class _ModelClient:
    def __init__(self) -> None:
        self.calls = []

    def call(self, *, func_name, **kwargs):
        self.calls.append(call(func_name=func_name, **kwargs))
        if func_name == "get_action":
            return list(range(16))
        return None


def test_eval_replans_after_configured_number_of_actions(monkeypatch) -> None:
    monkeypatch.setenv(deploy.EXECUTE_STEPS_PER_CHUNK_ENV, "1")
    environment = _TwoChunkEnvironment()
    model_client = _ModelClient()

    deploy.eval_one_episode(environment, model_client)

    assert environment.actions == [0, 0]
    assert [request.kwargs["func_name"] for request in model_client.calls] == [
        "reset",
        "update_obs",
        "get_action",
        "update_obs",
        "get_action",
    ]
