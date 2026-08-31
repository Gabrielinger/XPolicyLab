import os

EXECUTE_STEPS_PER_CHUNK_ENV = "PI05_GENERAL_PICKUP_EXECUTE_STEPS_PER_CHUNK"
DEFAULT_EXECUTE_STEPS_PER_CHUNK = 4
ALLOWED_EXECUTE_STEPS_PER_CHUNK = frozenset({1, 2, 4, 8, 16})


def get_execute_steps_per_chunk() -> int:
    raw_value = os.environ.get(
        EXECUTE_STEPS_PER_CHUNK_ENV,
        str(DEFAULT_EXECUTE_STEPS_PER_CHUNK),
    )
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{EXECUTE_STEPS_PER_CHUNK_ENV} must be one of "
            f"{sorted(ALLOWED_EXECUTE_STEPS_PER_CHUNK)}, got {raw_value!r}"
        ) from exc
    if str(value) != raw_value or value not in ALLOWED_EXECUTE_STEPS_PER_CHUNK:
        raise ValueError(
            f"{EXECUTE_STEPS_PER_CHUNK_ENV} must be one of "
            f"{sorted(ALLOWED_EXECUTE_STEPS_PER_CHUNK)}, got {raw_value!r}"
        )
    return value


def eval_one_episode(TASK_ENV, model_client):
    execute_steps_per_chunk = get_execute_steps_per_chunk()
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        actions = model_client.call(func_name="get_action")
        if len(actions) != 16:
            raise ValueError(
                f"Policy returned {len(actions)} actions; expected exactly 16"
            )
        for action in actions[:execute_steps_per_chunk]:
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end():
                break


def eval_one_episode_batch(TASK_ENV, model_client):
    raise RuntimeError(
        "Pi_05_Piper_General_Pickup_Native does not support batch evaluation"
    )
