# PI-0.5 PIPER LiftAnything → native RoboDojo PIPER

This package evaluates the unchanged `pi05_piper_liftanything_e500`
checkpoint on RoboDojo `general_pickup_single` with `piper_single`.

- `cam_head`, `cam_wrist`, and `cam_side` map one-to-one to the three training inputs.
- The six PIPER joint states and targets pass through without an embodiment map.
- Only the gripper protocol changes: RoboDojo `[0, 1]` ↔ OpenPI `[-1, 1]`, with the input expressed as physical joint7 position `[0, 0.035]` m.
- The task-specific instruction is used without changing model weights.
- Four actions are executed from every strict 16-step chunk before replanning.
- Missing cameras, wrong resolution, malformed state/action, batch evaluation, and checkpoint hash mismatches fail immediately.
