#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 6 ]]; then
    echo "Usage: $0 <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>" >&2
    exit 1
fi

bench_name=$1
ckpt_name=$2
env_cfg_type=$3
action_type=$4
seed=$5
gpu_id=$6

if [[ "${bench_name}" != "RoboDojo" || "${env_cfg_type}" != "piper_single" || "${action_type}" != "joint" ]]; then
    echo "General Pickup training supports only RoboDojo piper_single joint." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "${SCRIPT_DIR}/../../../../openpi-pi05-pickcube" && pwd)}"
train_config_name="pi05_piper_general_pickup_smoke"
checkpoint_tag="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}-${seed}"
checkpoint_dir="${SCRIPT_DIR}/checkpoints/${checkpoint_tag}"
gpu_count=$(awk -F',' '{print NF}' <<< "${gpu_id}")
fsdp_devices="${OPENPI_FSDP_DEVICES:-$(( gpu_count < 2 ? 1 : 2 ))}"

if [[ ! -f "${OPENPI_ROOT}/scripts/train.py" ]]; then
    echo "OpenPI training entry point is missing under OPENPI_ROOT=${OPENPI_ROOT}." >&2
    exit 1
fi

mkdir -p "${checkpoint_dir}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"
local_cache_root="${OPENPI_LOCAL_CACHE_ROOT:-/tmp/openpi-general-pickup-cache-$(hostname)}"
mkdir -p "${local_cache_root}/hf/datasets" "${local_cache_root}/jax"
export HF_DATASETS_CACHE="${local_cache_root}/hf/datasets"
export JAX_COMPILATION_CACHE_DIR="${local_cache_root}/jax"

echo "[Pi_05_Piper_General_Pickup_Native] train_config_name=${train_config_name}"
echo "[Pi_05_Piper_General_Pickup_Native] checkpoint_dir=${checkpoint_dir}"
cd "${OPENPI_ROOT}"
XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}" \
    uv run scripts/train.py "${train_config_name}" \
        --exp-name="${checkpoint_tag}" \
        --fsdp-devices="${fsdp_devices}" \
        --checkpoint-dir-override="${checkpoint_dir}" \
        --seed="${seed}" \
        --overwrite
