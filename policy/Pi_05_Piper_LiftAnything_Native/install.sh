#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OPENPI_ROOT="$(cd "${SCRIPT_DIR}/../../../../openpi-pi05-pickcube" && pwd)"
POLICY_UV_ENV="${POLICY_UV_ENV:-${OPENPI_ROOT}/.venv}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache-pi05-piper-native-robodojo}"
export UV_CACHE_DIR UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1
export UV_PROJECT_ENVIRONMENT="${POLICY_UV_ENV}"

command -v uv >/dev/null
uv sync --project "${OPENPI_ROOT}" --frozen --no-dev
uv pip install --python "${POLICY_UV_ENV}/bin/python" -e "${XPL_ROOT}"
"${POLICY_UV_ENV}/bin/python" -c "import openpi, XPolicyLab; print('native PIPER policy environment ready')"
