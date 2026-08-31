#!/usr/bin/env bash
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_uv_env=${8:-uv}
policy_server_port=$9
policy_server_host=${10:-localhost}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
default_policy_project="$(cd "${SCRIPT_DIR}/../../../../openpi-pi05-pickcube" && pwd)"

if [[ "${policy_uv_env}" == "uv" ]]; then
    policy_project_path="${default_policy_project}"
    policy_uv_env_path="${UV_PROJECT_ENVIRONMENT:-${policy_project_path}/.venv}"
elif [[ -x "${policy_uv_env}/bin/python" ]]; then
    policy_project_path="${default_policy_project}"
    policy_uv_env_path="$(cd "${policy_uv_env}" && pwd)"
else
    policy_project_path="$(cd "${SCRIPT_DIR}" && cd "${policy_uv_env}" && pwd)"
    policy_uv_env_path="${policy_project_path}/.venv"
fi
if [[ ! -x "${policy_uv_env_path}/bin/python" ]]; then
    echo "[SERVER][ERROR] uv environment missing: ${policy_uv_env_path}" >&2
    exit 1
fi

exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="${BENCH_ROOT}:${policy_project_path}/src" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 \
    "${policy_uv_env_path}/bin/python" "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${SCRIPT_DIR}/deploy.yml" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            action_type="${action_type}"
