#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
export SETUPTOOLS_USE_DISTUTILS=local
python -m pip install --no-deps --no-build-isolation \
  --extra-index-url https://download.pytorch.org/whl/cu118 \
  -r "$REPO_ROOT/requirements/cluster-py310.lock"
