# VLA lab setup — Level E and Level C

Use a **GPU session on the course Jupyter cluster**. Open a terminal. Python 3.10, Git, curl, wget, unzip, tar, and C/C++ compilers must be available. No sudo is required.

## Install from a fresh checkout

```bash
git clone https://github.com/yquantao/eai2025_lab3_vla.git
cd eai2025_lab3_vla
bash scripts/setup_cluster.sh
```

Until the repository changes are published, extract the supplied updated repository ZIP, enter its `eai2025_lab3_vla` folder, and run the same setup script.

The script creates `calvin/calvin_venv`, installs the pinned CALVIN/VLA environment, downloads the debug dataset, applies the cluster fixes, and validates CUDA and rendering. Wait for **SETUP VALIDATION PASSED**. If a command fails, fix the reported issue and rerun the script; do not upgrade packages to resolve it.

In JupyterLab, select **Python (calvin_venv_fixed)** in both notebooks. Refresh the browser if the kernel is not listed, then restart the notebook kernel. Open the notebooks from the repository root and complete their `TODO` / `YOUR CODE` exercises as instructed: Level E first, then Level C.

## What the setup includes

- **Python 3.10**. If `python3.10 -m venv` lacks `ensurepip`, it installs user-space `virtualenv` and creates the environment with `-p python3.10`.
- **Python headers:** if the cluster omits `Python.h`, the script downloads the matching official CPython source and configures its headers inside the virtual environment; it does not replace the interpreter.
- **Compatible build tools:** pip 24.0, setuptools 57.5.0 (`<58`), wheel 0.38.4, CMake 3.18.4.post1, and the Rust build tools needed by Tokenizers. `pyhash==0.9.3` is installed without build isolation to retain the older setuptools required by `use_2to3`.
- **Pinned runtime:** Torch 2.0.0+cu118, torchvision 0.15.1+cu118, torchaudio 2.0.1+cu118, torchmetrics 0.5.0, Transformers 4.6.0, NumPy 1.26.4 (`<2`), Lightning 1.8.6, ipywidgets and ipykernel. The complete snapshot is in `requirements/cluster-py310.lock`.
- **CALVIN and VLA:** CALVIN and its submodules are checked out at the tested revision; their Python packages are installed locally. `vla_utils/install.sh` installs the locked dependencies. The notebooks load the local `vla_utils` modules.
- **CUDA library lookup:** creates `libnvrtc.so -> libnvrtc.so.11.2` in the environment's `nvidia/cuda_nvrtc/lib` directory. `calvin/calvin_venv/bin/calvin-python` prepends that directory, `/usr/local/nvidia/lib`, and `/usr/local/nvidia/lib64` to `LD_LIBRARY_PATH` before Python starts. The fresh `calvin_venv_fixed` kernelspec launches this wrapper.

The snapshot intentionally reproduces the working lab stack despite older packages' conflicting dependency declarations. Use the setup script rather than a general dependency upgrade or `pip install -r` with a fresh resolver.

## Dataset and Level C fixes

The setup script runs the [CALVIN dataset download](https://github.com/mees/calvin/blob/main/dataset/download_data.sh) when needed:

```bash
cd calvin/dataset
bash download_data.sh debug
cd ../..
```

On this cluster, `calvin/dataset/calvin_debug_dataset/validation/.hydra/merged_config.yaml` must contain `use_egl: false`. The script applies this after download. The repository also comments out `self.set_egl_device(device)` in `vla_utils/evaluation/calvin_env_wrapper_raw.py`.

Level C uses `from moviepy.video.io.ImageSequenceClip import ImageSequenceClip`. Keep any `!pip install --upgrade pytorch_lightning` cell removed. Run the notebook's checkpoint-download cells before loading the model.

The wrapper and Level C imports include the distutils workaround. If needed in another notebook, place this before Transformers or modules that import it, then restart the kernel:

```python
import os
os.environ["SETUPTOOLS_USE_DISTUTILS"] = "local"
import _distutils_hack
_distutils_hack.add_shim()
```

## Verify after installation

From the repository root:

```bash
calvin/calvin_venv/bin/calvin-python scripts/validate_setup.py
```

Expected results include the three pinned Torch versions, **CUDA: True**, **CALVIN imports OK**, **VLA and notebook imports OK**, valid dataset arrays, and rendered static/gripper camera images.

Also run this once in each selected notebook kernel:

```python
import torch, torchvision, torchaudio
print(torch.__version__, torchvision.__version__, torchaudio.__version__)
print("CUDA:", torch.cuda.is_available())
x = torch.randn(1, 3, 224, 224, device="cuda")
m = torch.nn.Conv2d(3, 8, 3).cuda()
print(m(x).shape)  # torch.Size([1, 8, 222, 222])
```

After completing the exercises, Level C evaluation saves GIFs in `vla_utils/eval_results/`. The torchvision antialias warning does not stop evaluation. No temporary `ctypes.CDLL(...)` cell is needed.

## Optional: missing graphics headers/libraries

Only if an error specifically reports missing X11/Mesa headers or libraries:

```bash
mamba create -p "$HOME/x11_env" -c conda-forge \
  xorg-libx11 xorg-xorgproto mesalib -y
```

Keep the Python virtual environment active. If these libraries are needed at runtime, add the following before the `exec` line in `calvin/calvin_venv/bin/calvin-python`, then restart the kernel:

```bash
export CPATH="$HOME/x11_env/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$HOME/x11_env/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$HOME/x11_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Use this user-owned prefix, not the shared system conda environment. Keep `use_egl: false`.
