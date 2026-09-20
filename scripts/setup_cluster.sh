#!/usr/bin/env bash
# Reproduce the course cluster environment without altering student exercises.
set -euo pipefail
trap 'printf "Setup failed at line %s. See the command above.\n" "$LINENO" >&2' ERR
REPO_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$REPO_ROOT"
export SETUPTOOLS_USE_DISTUTILS=local
export PYTHONNOUSERSITE=1
unset PYTHONPATH
for program in python3.10 git curl wget unzip tar gcc g++; do
  command -v "$program" >/dev/null || { echo "Required cluster tool missing: $program" >&2; exit 1; }
done
python3.10 -c 'import sys; assert sys.version_info[:2] == (3, 10)'
CALVIN_REV=fa03f01f19c65920e18cf37398a9ce859274af76
if [ ! -d calvin ]; then
  git clone https://github.com/mees/calvin.git calvin
  git -C calvin checkout "$CALVIN_REV"
  git -C calvin submodule update --init --recursive
else
  test "$(git -C calvin rev-parse HEAD)" = "$CALVIN_REV" || {
    echo 'This CALVIN checkout differs from the tested revision. Use a fresh lab directory.' >&2; exit 1;
  }
  git -C calvin submodule update --init --recursive
fi
VENV="$REPO_ROOT/calvin/calvin_venv"
if [ ! -x "$VENV/bin/python" ]; then
  if ! python3.10 -m venv "$VENV"; then
    # The cluster's Python 3.10 may not include ensurepip.
    PYTHONNOUSERSITE=0 python3 -m pip install --user virtualenv==20.35.4
    PYTHONNOUSERSITE=0 python3 -m virtualenv -p python3.10 "$VENV"
  fi
fi
source "$VENV/bin/activate"
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use a fresh Python 3.10 environment"'
source scripts/prepare_headers.sh
# Legacy setup.py/use_2to3 and editable installs need these build tools.
python -m pip install --no-deps pip==24.0 setuptools==57.5.0 wheel==0.38.4 \
  cmake==3.18.4.post1 setuptools-rust==0.12.1 semantic_version==2.10.0 toml==0.10.2
if [ -f "$HOME/.cargo/env" ]; then source "$HOME/.cargo/env"; fi
if ! command -v rustup >/dev/null; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o "$VENV/rustup-init.sh"
  sh "$VENV/rustup-init.sh" -y --profile minimal --default-toolchain none
  source "$HOME/.cargo/env"
fi
rustup toolchain install 1.98.1 --profile minimal
export RUSTUP_TOOLCHAIN=1.98.1
export RUSTFLAGS="${RUSTFLAGS:-} -A invalid_reference_casting"
bash vla_utils/install.sh
# CALVIN's original installer pins a conflicting Torch version. Install its
# three local packages against the complete, frozen runtime snapshot instead.
python -m pip install --no-deps --no-build-isolation \
  -e calvin/calvin_env/tacto -e calvin/calvin_env -e calvin/calvin_models
# Keep the upstream installer corrected too, for users inspecting it.
python - <<'PY'
from pathlib import Path
import re
p = Path('calvin/install.sh')
p.write_text(re.sub(r'cmake==3\.18\.4(?![\w.])', 'cmake==3.18.4.post1', p.read_text()))
PY
if [ ! -f calvin/dataset/calvin_debug_dataset/validation/.hydra/merged_config.yaml ]; then
  (cd calvin/dataset && bash -e download_data.sh debug)
fi
python - <<'PY'
from pathlib import Path
import re
p = Path('calvin/dataset/calvin_debug_dataset/validation/.hydra/merged_config.yaml')
s, n = re.subn(r'(?m)^(\s*use_egl:)\s*(?:true|false)\b', r'\1 false', p.read_text())
if not n:
    raise RuntimeError(f'No use_egl setting in {p}')
p.write_text(s)
PY
bash scripts/register_kernel.sh
"$VENV/bin/calvin-python" scripts/validate_setup.py
printf '%s\n' 'Setup and validation passed. Select Python (calvin_venv_fixed) in JupyterLab.'
