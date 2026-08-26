EXECUTE_STEPS_PER_CHUNK = 4


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        actions = model_client.call(func_name="get_action")
        if len(actions) != 16:
            raise ValueError(f"Policy returned {len(actions)} actions; expected exactly 16")
        for action in actions[:EXECUTE_STEPS_PER_CHUNK]:
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end():
                break


def eval_one_episode_batch(TASK_ENV, model_client):
    raise RuntimeError("Pi_05_Piper_LiftAnything_Native does not support batch evaluation")
