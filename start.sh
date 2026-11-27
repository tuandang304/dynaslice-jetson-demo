#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Auto-activate Jetson DynaSlice venv & CUDA paths when present
if [[ -f "${HOME}/.cache/dynaslice-venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/.cache/dynaslice-venv/bin/activate"
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.7}"
fi

exec python3 "${SCRIPT_DIR}/web/server.py" \
  --engine-dir "${SCRIPT_DIR}/dynaslice" \
  --weights-dir "${SCRIPT_DIR}/weights" \
  "$@"
