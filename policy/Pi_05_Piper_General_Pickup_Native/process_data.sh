#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num]" >&2
    exit 1
fi

bench_name=$1
ckpt_name=$2
env_cfg_type=$3
action_type=$4
expert_data_num=${5:-}

if [[ "${bench_name}" != "RoboDojo" || "${env_cfg_type}" != "piper_single" || "${action_type}" != "joint" ]]; then
    echo "General Pickup data conversion supports only RoboDojo piper_single joint." >&2
    exit 1
fi
if [[ -n "${expert_data_num}" ]]; then
    echo "expert_data_num is unsupported; select complete collection shards explicitly." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPI_ROOT="${OPENPI_ROOT:-$(cd "${SCRIPT_DIR}/../../../../openpi-pi05-pickcube" && pwd)}"
collection_dirs_csv=${GENERAL_PICKUP_COLLECTION_DIRS:-}
dataset_root=${GENERAL_PICKUP_DATASET_ROOT:-}

if [[ -z "${collection_dirs_csv}" || -z "${dataset_root}" ]]; then
    echo "Set GENERAL_PICKUP_COLLECTION_DIRS (comma-separated) and GENERAL_PICKUP_DATASET_ROOT." >&2
    exit 1
fi
if [[ ! -f "${OPENPI_ROOT}/scripts/convert_piper_general_pickup_to_lerobot.py" ]]; then
    echo "General Pickup converter is missing under OPENPI_ROOT=${OPENPI_ROOT}." >&2
    exit 1
fi

IFS=',' read -r -a collection_dirs <<< "${collection_dirs_csv}"
converter_args=()
for collection_dir in "${collection_dirs[@]}"; do
    if [[ ! -d "${collection_dir}" ]]; then
        echo "Collection directory does not exist: ${collection_dir}" >&2
        exit 1
    fi
    converter_args+=("${collection_dir}")
done

echo "[Pi_05_Piper_General_Pickup_Native] ckpt_name=${ckpt_name}"
cd "${OPENPI_ROOT}"
uv run scripts/convert_piper_general_pickup_to_lerobot.py \
    --collection-dirs "${converter_args[@]}" \
    --dataset-root "${dataset_root}"
