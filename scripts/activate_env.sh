#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PATH="${PROJECT_ROOT}/.venv"

if [[ ! -d "${VENV_PATH}" ]]; then
  echo "Virtual environment not found at ${VENV_PATH}" >&2
  echo "Create it with: TMPDIR=/extra_data/tmp python3.11 -m venv ${VENV_PATH}" >&2
  exit 1
fi

export TMPDIR=/extra_data/tmp
export PROJECT_ROOT
export VIRTUAL_ENV="${VENV_PATH}"
export XDG_CACHE_HOME="/extra_data/.cache"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
export TRANSFORMERS_CACHE="${XDG_CACHE_HOME}/transformers"
export HF_HOME="${XDG_CACHE_HOME}/huggingface"

mkdir -p "${MPLCONFIGDIR}" "${TRANSFORMERS_CACHE}" "${HF_HOME}"

# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"

echo "Activated ${VENV_PATH}"
echo "Python: $(python --version)"
