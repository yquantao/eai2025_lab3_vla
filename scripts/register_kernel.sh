#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
VENV="$REPO_ROOT/calvin/calvin_venv"
source "$VENV/bin/activate"
KERNEL_NAME="${CALVIN_KERNEL_NAME:-calvin_venv_fixed}"
export KERNEL_NAME
NVRTC_DIR="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/nvidia/cuda_nvrtc/lib")')"
test -f "$NVRTC_DIR/libnvrtc.so.11.2" || { echo "Missing NVRTC: reinstall the locked dependencies." >&2; exit 1; }
ln -sfn libnvrtc.so.11.2 "$NVRTC_DIR/libnvrtc.so"

cat > "$VENV/bin/calvin-python" <<'SH'
#!/usr/bin/env bash
set -e
VENV_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd)"
NVRTC_DIR="$VENV_DIR/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib"
export LD_LIBRARY_PATH="$NVRTC_DIR:/usr/local/nvidia/lib:/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SETUPTOOLS_USE_DISTUTILS=local
export PYTHONNOUSERSITE=1
unset PYTHONPATH
exec "$VENV_DIR/bin/python" "$@"
SH
chmod +x "$VENV/bin/calvin-python"

python -m ipykernel install --user --name "$KERNEL_NAME" \
  --display-name "Python ($KERNEL_NAME)"
python - <<'PY'
import json
import os
import sys
from pathlib import Path
from jupyter_client.kernelspec import KernelSpecManager

spec = KernelSpecManager().get_kernel_spec(os.environ["KERNEL_NAME"])
path = Path(spec.resource_dir) / "kernel.json"
data = json.loads(path.read_text())
data["argv"][0] = str(Path(sys.prefix) / "bin" / "calvin-python")
path.write_text(json.dumps(data, indent=2) + "\n")
PY
jupyter kernelspec list
