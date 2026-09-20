"""Check the installation without completing or modifying student exercises."""
import os
os.environ['SETUPTOOLS_USE_DISTUTILS'] = 'local'
import _distutils_hack
_distutils_hack.add_shim()
import sys
from pathlib import Path
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'vla_utils'))
assert sys.version_info[:2] == (3, 10), sys.version
print('Python:', sys.version.split()[0], flush=True)
import torch, torchvision, torchaudio
for name, expected in [('torch', '2.0.0+cu118'), ('torchvision', '0.15.1+cu118'), ('torchaudio', '2.0.1+cu118'), ('torchmetrics', '0.5.0'), ('transformers', '4.6.0'), ('numpy', '1.26.4')]:
    actual = version(name)
    assert actual == expected, (name, actual, expected)
    print(name, actual, flush=True)
assert torch.cuda.is_available(), 'CUDA unavailable: use a GPU cluster session.'
print('CUDA: True', flush=True)
x = torch.randn(1, 3, 224, 224, device='cuda')
m = torch.nn.Conv2d(3, 8, 3).cuda()
assert tuple(m(x).shape) == (1, 8, 222, 222)
torch.cuda.synchronize()
print('CUDA Conv2d: torch.Size([1, 8, 222, 222])', flush=True)
import calvin_env, calvin_agent
from calvin_agent.models.calvin_base_model import CalvinBaseModel
from calvin_agent.evaluation.multistep_sequences import get_sequences
print('CALVIN imports OK', flush=True)
import transformers, torchmetrics, clip, cv2, ipywidgets
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
from evaluation.calvin_evaluation import GR1CalvinEvaluation
print('VLA and notebook imports OK', flush=True)
import numpy as np
validation = ROOT / 'calvin/dataset/calvin_debug_dataset/validation'
frame = next(validation.glob('episode_*.npz'))
with np.load(frame) as data:
    for key in ['rgb_static', 'rgb_gripper', 'depth_static', 'robot_obs']:
        print('Dataset', key, data[key].shape, flush=True)
from evaluation.calvin_env_wrapper_raw import CalvinEnvWrapperRaw
space = {'rgb_obs': ['rgb_static', 'rgb_gripper'], 'depth_obs': [], 'state_obs': ['robot_obs'], 'actions': ['rel_actions'], 'language': ['language']}
env = CalvinEnvWrapperRaw(validation, space, torch.device('cuda', 0))
try:
    env.reset()
    obs = env.get_obs()
    for key in ['rgb_static', 'rgb_gripper']:
        image = obs['rgb_obs'][key]
        assert image.ndim == 3 and image.shape[-1] == 3
        assert image.max() > image.min(), 'Rendered image is blank'
        print('Rendered', key, image.shape, flush=True)
finally:
    env.close()
print('SETUP VALIDATION PASSED', flush=True)
