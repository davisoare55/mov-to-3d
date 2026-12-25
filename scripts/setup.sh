#!/bin/bash
# Creates both Python environments from the lock files. Models are a separate, explicit step.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "Track Anything Studio needs a Mac with Apple silicon." >&2; exit 1; }
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
export SAM2_BUILD_CUDA=0
uv sync --locked
UV_PROJECT_ENVIRONMENT="$PWD/.venv-sam31" uv sync --locked --project envs/sam31
echo "Environments ready. Next: read THIRD_PARTY.md, then run:"
echo "  uv run track-anything models --accept-licenses"
