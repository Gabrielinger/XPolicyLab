# PI-0.5 PIPER General Pickup → native RoboDojo PIPER

**Contributor:** Winking | **Paper:** π0.5 | **arXiv:** Not specified | **Original code:** sibling `openpi-pi05-pickcube` checkout

This adapter trains and runs the recovery13 General Pickup fine-tuned
`pi05_piper_general_pickup_smoke` checkpoint on RoboDojo
`general_pickup_single`. It supports `env_cfg_type=piper_single`,
`action_type=joint`, one environment, and native three-camera RGB observations.

Shared conventions are documented in the [XPolicyLab README](../../README.md). Official results belong on the [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard) only after a held-out evaluation; the current checkpoint is an engineering smoke artifact, not a leaderboard result.

## Installation

The adapter reuses the sibling OpenPI uv project and installs XPolicyLab into that environment:

```bash
cd XPolicyLab/policy/Pi_05_Piper_General_Pickup_Native
POLICY_UV_ENV=/tmp/openpi-general-pickup-uv bash install.sh
```

## Data Processing

Set the source collections and destination dataset, then use the standard adapter entry point. Multiple collection directories are comma-separated; partial `expert_data_num` conversion is rejected so a training set cannot be silently truncated.

```bash
cd XPolicyLab/policy/Pi_05_Piper_General_Pickup_Native
GENERAL_PICKUP_COLLECTION_DIRS=/path/to/reset_collection,/path/to/recovery_collection \
GENERAL_PICKUP_DATASET_ROOT=/path/to/HF_LEROBOT_HOME/tianwenqing/pi05_piper_general_pickup \
bash process_data.sh RoboDojo general_pickup piper_single joint
```

The wrapper delegates to the sibling OpenPI checkout. Override its location with `OPENPI_ROOT`; the converter accepts only robustly successful trajectories and preserves the episode-specific target prompt.

## Training

Compute normalization statistics in the sibling OpenPI uv project, then launch training through the standard adapter entry point:

```bash
cd ../../../../openpi-pi05-pickcube
uv run scripts/compute_norm_stats.py --config-name pi05_piper_general_pickup_smoke
cd ../XPolicyLab/policy/Pi_05_Piper_General_Pickup_Native
bash train.sh RoboDojo general_pickup piper_single joint 0 0,1,2,3,4,5,6,7
```

`OPENPI_ROOT` overrides the sibling checkout, `OPENPI_FSDP_DEVICES` overrides the derived FSDP device count, and `OPENPI_LOCAL_CACHE_ROOT` relocates host-local Hugging Face/JAX caches.

The checkpoint passed to evaluation must contain:

```text
<checkpoint>/
├── params/
└── assets/tianwenqing/pi05_piper_general_pickup/norm_stats.json
```

The current checkpoint initializes from the 1,000-step, 133-episode model and
continues for 250 low-learning-rate steps on 133 reset experts plus 13
policy-induced recovery experts (146 episodes / 16,089 frames). The reset
experts span remote, seashell, whisk, USB-C hub, highlighter, owl, and car
targets; the recovery set adds closed-loop corrections from multiple layouts.
It is pinned to
params tree SHA-256
`f1fe256d6376fea44759668ccdf4ef78a08df8c8760fa773671ee050347a0ea3`
and norm-stats file-content SHA-256
`42663f5dac9dd084db021ff5c8cddf5bb770772328eee892bbb78d25ed5431ce`.
The params tree uses OpenPI's deterministic path-aware hashing contract; the
normalization JSON uses its raw file-content digest.

`deploy.yml` records `train_config_name: pi05_piper_general_pickup_smoke` for provenance; `model.py` independently pins the same config and both artifact hashes.

## Evaluation

```bash
cd XPolicyLab/policy/Pi_05_Piper_General_Pickup_Native
bash eval.sh RoboDojo general_pickup_single /path/to/checkpoint \
  piper_single joint 0 0 1 /tmp/openpi-general-pickup-uv /tmp/robodojo-uv
```

The repository-level launcher can provide the same adapter through `--policy-dir` and the checkpoint through `--ckpt`.

For the XPolicyLab debug client, match the native 224×224 camera contract explicitly:

```bash
DEBUG_OBS_HEIGHT=224 DEBUG_OBS_WIDTH=224 \
DEBUG_OBS_INSTRUCTION="Pick up the white toy car by 10 cm." \
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo general_pickup_single /path/to/checkpoint \
  piper_single joint 0 0 1 /tmp/openpi-general-pickup-uv /tmp/robodojo-uv
```

- `cam_head`, `cam_wrist`, and `cam_side` map one-to-one to the three training inputs.
- The six PIPER joint states and targets pass through unchanged.
- The gripper protocol maps RoboDojo `[0, 1]` to OpenPI's physical joint7 state and maps actions back from `[-1, 1]`.
- Each environment instruction is forwarded as the model prompt.
- Four actions are executed from every strict 16-step chunk before replanning by default.
- Set `PI05_GENERAL_PICKUP_EXECUTE_STEPS_PER_CHUNK` to one of `1`, `2`, `4`, `8`, or `16` to run a strict control-timing diagnostic. Unsupported values fail before the episode starts.
- Checkpoint params and normalization statistics are pinned by SHA-256.

## Notes

- This adapter intentionally rejects batch evaluation, non-joint actions, missing cameras, malformed prompts, and checkpoint hash mismatches.
- The current model is still an engineering checkpoint. Its held-out RoboDojo result must be reported separately and is not a leaderboard claim.
