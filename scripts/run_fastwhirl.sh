#!/usr/bin/env bash
# Portable FastWhirl launcher wrapping scripts/run_newton.sh with Isaac Lab v3.0.0 + Newton 1.6.1 defaults.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

export ISAACLAB_PATH="${ISAACLAB_PATH:-$root/../IsaacLab-v3.0.0}"
export FASTWHIRL_PYTHON="${FASTWHIRL_PYTHON:-$root/.venv-newton/bin/python}"
export UV_BIN="${UV_BIN:-$(command -v uv || true)}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$root/.cache/warp}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$root/.cache/torchinductor}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "$WARP_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"
exec bash "$root/scripts/run_newton.sh" "$@"
