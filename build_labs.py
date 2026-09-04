#!/usr/bin/env python3
"""Generate student + solution versions of Lab 3 (Level E & C).
Run from repo root. Writes notebooks for whichever MODE is passed: 'student' or 'solution'.
"""
import json, sys, copy

MODE = sys.argv[1] if len(sys.argv) > 1 else "student"
assert MODE in ("student", "solution")

def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": _src(lines)}

def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": _src(lines)}

def _src(lines):
    # accept a single multiline string or list of lines
    if len(lines) == 1 and "\n" in lines[0]:
        text = lines[0]
    else:
        text = "\n".join(lines)
    text = text.rstrip("\n")
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]

def pick(student, solution):
    return solution if MODE == "solution" else student

META = {
 "kernelspec": {"display_name": "calvin_venv", "language": "python", "name": "python3"},
 "language_info": {"codemirror_mode": {"name": "ipython", "version": 3},
   "file_extension": ".py", "mimetype": "text/x-python", "name": "python",
   "nbconvert_exporter": "python", "pygments_lexer": "ipython3", "version": "3.8.10"},
}

def write_nb(path, cells):
    nb = {"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 5}
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", path, f"({len(cells)} cells, mode={MODE})")

# =====================================================================
# LEVEL E
# =====================================================================
E = []
E.append(md(
"# Vision-Language-Action (VLA) Policy \u2013 Level E\n",
"\n",
"A **VLA policy** maps **visual observations** + a **language instruction** to robot **actions**.\n",
"In Level E you will explore the CALVIN data a VLA is trained on, so you understand *exactly*\n",
"what goes in (vision, language, state) and what comes out (actions).\n",
"\n",
"**This notebook has 6 TODOs.** Read each cell's comment before filling it in.",
))
E.append(md("## Part 1: The CALVIN Benchmark data"))
E.append(md(
"### Setup\n",
"CALVIN episodes are stored as `episode_XXXXXXX.npz` files. Each frame holds several\n",
"camera views, a depth map, the robot state, and the action taken. Language annotations\n",
"label *which task* a range of frames corresponds to.",
))
E.append(code(
"from pathlib import Path\n",
"import numpy as np\n",
"import cv2\n",
"import matplotlib.pyplot as plt",
))

# TODO 1 — modalities (now asks for more + a comment)
E.append(code(
'# Set your dataset path here\n',
'data_path = "calvin/dataset/calvin_debug_dataset/validation"\n',
'\n',
'# TODO 1: choose which image/depth modalities to display.\n',
'#   Hint: open one .npz below (TODO 3) to discover the exact key names.\n',
'#   Include at least the two RGB camera views and the static depth map.\n',
pick(
'data_to_visualize =   # YOUR CODE HERE  (a list of key-name strings)',
'data_to_visualize = ["rgb_static", "rgb_gripper", "depth_static"]'),
))

E.append(code(
'data_dir = Path(data_path)\n',
'if not data_dir.is_dir():\n',
'    raise FileNotFoundError(f"Path {data_path} is not a directory, or does not exist.")',
))

# TODO 2 — indices
E.append(code(
'scene = np.load(f"{data_dir}/scene_info.npy", allow_pickle=True).item()\n',
'start_end = next(iter(scene.values()))   # e.g. [start_frame, end_frame]\n',
'\n',
'# TODO 2: build the full list of frame indices for this episode\n',
'#   from the (start, end) pair above (end is inclusive).\n',
pick(
'indices =   # YOUR CODE HERE',
'indices = list(range(start_end[0], start_end[1] + 1))'),
'\n',
'print(f"Number of episode frames: {len(indices)}")',
))

# TODO 3 — NEW: inspect one npz
E.append(md(
"### TODO 3: Inspect one frame\n",
"Before visualising, look at the **raw structure** of a single frame so you know what\n",
"data a VLA actually receives.",
))
E.append(code(
'# TODO 3: load the FIRST frame of the episode and print, for every key,\n',
'#   its shape and dtype. Which keys are images? which is the action? which is state?\n',
pick(
'frame = np.load(f"{data_dir}/episode_{indices[0]:07d}.npz", allow_pickle=True)\n'
'for key in frame.files:\n'
'    pass  # YOUR CODE HERE: print key, shape, dtype',
'frame = np.load(f"{data_dir}/episode_{indices[0]:07d}.npz", allow_pickle=True)\n'
'for key in frame.files:\n'
'    print(f"{key:15s} shape={str(frame[key].shape):20s} dtype={frame[key].dtype}")'),
))

E.append(code(
'annotations = np.load(f"{data_dir}/lang_annotations/auto_lang_ann.npy", allow_pickle=True).item()\n',
'annotations = list(zip(annotations["info"]["indx"], annotations["language"]["ann"]))\n',
'print(f"Number of annotations: {len(annotations)}")',
))

# TODO 4 — show_episode img blank
E.append(code(
'def show_episode(idx, indices, annotations, data_to_visualize, data_dir):\n',
'    """Display selected modalities of one frame + its language annotation."""\n',
'    t = np.load(f"{data_dir}/episode_{indices[idx]:07d}.npz", allow_pickle=True)\n',
'\n',
'    fig, axs = plt.subplots(1, len(data_to_visualize), figsize=(10, 5))\n',
'    if len(data_to_visualize) == 1:\n',
'        axs = [axs]\n',
'\n',
'    for ax, d in zip(axs, data_to_visualize):\n',
'        if d not in t:\n',
'            ax.set_title(f"Data {d} not found"); ax.axis("off"); continue\n',
'        # TODO 4: fetch the image array for modality `d` from the frame `t`\n',
pick(
'        img =   # YOUR CODE HERE\n',
'        img = t[d]\n'),
'        ax.imshow(img)\n',
'        ax.set_title(d); ax.axis("off")\n',
'    plt.show()\n',
'\n',
'    for (low, high), ann in annotations:\n',
'        if low <= indices[idx] <= high:\n',
'            print(f"Annotation: {ann}"); break',
))

E.append(code(
'# Show the first frame\n',
'show_episode(0, indices, annotations, data_to_visualize, data_dir)',
))

# TODO 5 — interact
E.append(code(
'from ipywidgets import interact\n',
'\n',
'# TODO 5: scroll through the episode with a slider by calling show_episode.\n',
'@interact(idx=(0, len(indices) - 1))\n',
'def explore(idx=0):\n',
pick(
'    pass  # YOUR CODE HERE',
'    show_episode(idx, indices, annotations, data_to_visualize, data_dir)'),
))

# TODO 6 — NEW: action analysis
E.append(md(
"### TODO 6: What does the policy have to *output*?\n",
"A VLA predicts an **action** each step. In CALVIN the `rel_actions` vector is 7-dimensional:\n",
"3 for end-effector translation, 3 for rotation, and 1 for the gripper. Let's look at their\n",
"distribution across the episode.",
))
E.append(code(
'# TODO 6: stack the `rel_actions` of every frame into an array of shape\n',
'#   (num_frames, 7), then plot a histogram for each of the 7 action dimensions.\n',
'#   Question to answer in a comment: which dimension is the gripper, and what values\n',
'#   does it take?\n',
pick(
'actions =   # YOUR CODE HERE  (shape: [len(indices), 7])\n'
'\n'
'# YOUR CODE HERE: 7 histograms (e.g. plt.subplots(1, 7))',
'actions = np.stack([\n'
'    np.load(f"{data_dir}/episode_{i:07d}.npz")["rel_actions"] for i in indices\n'
'])\n'
'print("actions shape:", actions.shape)\n'
'fig, axs = plt.subplots(1, 7, figsize=(18, 3))\n'
'names = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]\n'
'for k in range(7):\n'
'    axs[k].hist(actions[:, k], bins=20)\n'
'    axs[k].set_title(names[k])\n'
'plt.show()\n'
'# The gripper is dim 6: it is (near) -1 (open) or +1 (closed).'),
))

write_nb("lab3_E.ipynb", E)

# =====================================================================
# LEVEL C
# =====================================================================
C = []
C.append(md(
"# Vision-Language-Action (VLA) Policy \u2013 Level C\n",
"\n",
"Here you run a **pretrained GR-1 VLA** on CALVIN and, more importantly, you implement the\n",
"**inference step** that turns an observation + instruction into an action.\n",
"\n",
"**This notebook has TODOs in two places:**\n",
"1. This notebook (configuration + the rollout call).\n",
"2. `vla_utils/evaluation/calvin_evaluation.py` \u2014 the `step()` method (the core VLA pipeline).",
))
C.append(md("## Part 2: Evaluating a pretrained VLA model"))
C.append(code(
'!cd vla_utils && mkdir -p mae/checkpoint\n',
'!cd vla_utils/mae/checkpoint && wget -O mae_pretrain_vit_base.pth "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth"',
))
C.append(code(
'!cd vla_utils/logs && wget -O snapshot_ABCD.pt "https://lf-robot-opensource.bytetos.com/obj/lab-robot-public/gr1_code_release/snapshot_ABCD.pt"',
))
C.append(md("### Imports and path setup"))
C.append(code(
'import os, sys, time, copy, json, logging\n',
'from pathlib import Path\n',
'import torch\n',
'import numpy as np\n',
'from tqdm.auto import tqdm\n',
'from termcolor import colored\n',
'from moviepy.video.io.ImageSequenceClip import ImageSequenceClip\n',
'from omegaconf import OmegaConf\n',
'import hydra\n',
'from pytorch_lightning import seed_everything\n',
'\n',
'vla_utils_path = Path.cwd() / "vla_utils"\n',
'if not vla_utils_path.exists():\n',
'    raise FileNotFoundError(f"vla_utils folder not found at {vla_utils_path}")\n',
'sys.path.insert(0, str(vla_utils_path))\n',
'print("Loading local modules from:", sys.path[0])\n',
'\n',
'from calvin_agent.models.calvin_base_model import CalvinBaseModel\n',
'from calvin_agent.evaluation.multistep_sequences import get_sequences\n',
'from calvin_agent.evaluation.utils import count_success, get_env_state_for_initial_condition, get_log_dir\n',
'from evaluation.calvin_evaluation import GR1CalvinEvaluation\n',
'from utils.calvin_utils import print_and_save\n',
'\n',
'logger = logging.getLogger(__name__); logger.setLevel(logging.INFO)\n',
'ch = logging.StreamHandler(); ch.setLevel(logging.INFO)\n',
'ch.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))\n',
'logger.addHandler(ch)',
))
C.append(md("### Configuration"))
C.append(code(
'CALVIN_ROOT = "calvin"\n',
'EP_LEN = 360\n',
'NUM_SEQUENCES = 1000\n',
'dataset_dir = "calvin/dataset/calvin_debug_dataset"\n',
'eval_dir = str(vla_utils_path / "eval_results")\n',
'policy_ckpt_path = str(vla_utils_path / "logs/snapshot_ABCD.pt")\n',
'mae_ckpt_path = str(vla_utils_path / "mae/checkpoint/mae_pretrain_vit_base.pth")\n',
'configs_path = str(vla_utils_path / "logs/configs.json")\n',
'debug = True\n',
'device_id = 0',
))
C.append(md(
"### TODO A \u2014 Implement the VLA inference `step()`\n",
"Open **`vla_utils/evaluation/calvin_evaluation.py`** and complete the three `YOUR CODE HERE`\n",
"blocks inside `step()`:\n",
"1. **Preprocess** the static RGB image (PIL \u2192 tensor \u2192 normalize).\n",
"2. **Maintain the observation buffer** (keep only the last `seq_len` frames).\n",
"3. **Extract the final action** from the model's per-timestep predictions.\n",
"\n",
"This is the heart of a VLA: it decides how raw sensor data becomes model input, and how\n",
"model output becomes a robot command. The asserts in the file will tell you if shapes are right.",
))
C.append(md("### Environment"))
C.append(code(
'def make_env(dataset_path, observation_space, device_id):\n',
'    from evaluation.calvin_env_wrapper_raw import CalvinEnvWrapperRaw\n',
'    val_folder = Path(dataset_path) / "validation"\n',
'    # TODO B: build the torch device for this device_id\n',
pick(
'    device =   # YOUR CODE HERE\n',
'    device = torch.device("cuda", device_id)\n'),
'    env = CalvinEnvWrapperRaw(val_folder, observation_space, device)\n',
'    return env',
))
C.append(md("### Rollout & evaluation functions"))
C.append(code(
'def rollout(env, model, task_oracle, subtask, val_annotations, debug, eval_dir, subtask_i, sequence_i):\n',
'    if debug:\n',
'        print(f"{subtask} ", end=""); time.sleep(0.5)\n',
'    obs = env.get_obs()\n',
'    lang_annotation = val_annotations[subtask][0]\n',
'    model.reset()\n',
'    start_info = env.get_info()\n',
'    if debug:\n',
'        img_list = []\n',
'    for step in range(EP_LEN):\n',
'        # TODO C: query the VLA policy for an action given the current obs + instruction\n',
pick(
'        action =   # YOUR CODE HERE\n',
'        action = model.step(obs, lang_annotation)\n'),
'        obs, _, _, current_info = env.step(action)\n',
'        if debug:\n',
'            img_list.append(copy.deepcopy(obs["rgb_obs"]["rgb_static"]))\n',
'        current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})\n',
'        if len(current_task_info) > 0:\n',
'            if debug:\n',
'                print(colored("success", "green"), end=" ")\n',
'                ImageSequenceClip(img_list, fps=30).write_gif(\n',
'                    os.path.join(eval_dir, f"{sequence_i}-{subtask_i}-{subtask}-succ.gif"), fps=30)\n',
'            return True\n',
'    if debug:\n',
'        print(colored("fail", "red"), end=" ")\n',
'        ImageSequenceClip(img_list, fps=30).write_gif(\n',
'            os.path.join(eval_dir, f"{sequence_i}-{subtask_i}-{subtask}-fail.gif"), fps=30)\n',
'    return False\n',
'\n',
'\n',
'def evaluate_sequence(env, model, task_checker, initial_state, eval_sequence, val_annotations, debug, eval_dir, sequence_i):\n',
'    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)\n',
'    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)\n',
'    success_counter = 0\n',
'    if debug:\n',
'        time.sleep(1); print(); print(f"Evaluating sequence: {\' -> \'.join(eval_sequence)}"); print("Subtask: ", end="")\n',
'    for subtask_i, subtask in enumerate(eval_sequence):\n',
'        if rollout(env, model, task_checker, subtask, val_annotations, debug, eval_dir, subtask_i, sequence_i):\n',
'            success_counter += 1\n',
'        else:\n',
'            return success_counter\n',
'    return success_counter\n',
'\n',
'\n',
'def evaluate_policy(model, env, eval_sr_path, eval_result_path, eval_dir=None, debug=False):\n',
'    conf_dir = Path(f"{CALVIN_ROOT}/calvin_models") / "conf"\n',
'    task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")\n',
'    task_oracle = hydra.utils.instantiate(task_cfg)\n',
'    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")\n',
'    eval_dir = get_log_dir(eval_dir)\n',
'    eval_sequences = get_sequences(NUM_SEQUENCES)\n',
'    results = []\n',
'    if not debug:\n',
'        eval_sequences = tqdm(eval_sequences, position=0, leave=True)\n',
'    sequence_i = 0\n',
'    for initial_state, eval_sequence in eval_sequences:\n',
'        result = evaluate_sequence(env, model, task_oracle, initial_state, eval_sequence, val_annotations, debug, eval_dir, sequence_i)\n',
'        results.append(result)\n',
'        if not debug:\n',
'            success_list = count_success(results)\n',
'            with open(eval_sr_path, "a") as f:\n',
'                line = f"{sequence_i}/{NUM_SEQUENCES}: " + "".join(f"{sr:.3f} | " for sr in success_list) + "\\n"\n',
'                sequence_i += 1; f.write(line)\n',
'            eval_sequences.set_description(" ".join(f"{i+1}/5 : {v*100:.1f}% |" for i, v in enumerate(success_list)) + "|")\n',
'        else:\n',
'            sequence_i += 1\n',
'    print_and_save(results, eval_sequences, eval_result_path, None)\n',
'    return results',
))
C.append(md("### Load model & create environment"))
C.append(code(
'seed_everything(0, workers=True)\n',
'with open(configs_path, "r") as f:\n',
'    variant = json.load(f)\n',
'device = torch.device("cuda", device_id)\n',
'\n',
'# TODO D: pass the two checkpoint paths defined in the Configuration cell.\n',
'model = GR1CalvinEvaluation(\n',
pick(
'    mae_ckpt=   # YOUR CODE HERE\n'
'    policy_ckpt=   # YOUR CODE HERE\n',
'    mae_ckpt=mae_ckpt_path,\n'
'    policy_ckpt=policy_ckpt_path,\n'),
'    variant=variant,\n',
'    device=device,\n',
')\n',
'\n',
'# TODO E: the GR-1 model consumes two camera views and the robot state.\n',
'#   Fill the RGB and state observation keys (see Level E / calvin_evaluation.step()).\n',
'observation_space = {\n',
pick(
'    "rgb_obs":   ,   # YOUR CODE HERE\n'
'    "depth_obs": [],\n'
'    "state_obs":   ,   # YOUR CODE HERE\n',
'    "rgb_obs": ["rgb_static", "rgb_gripper"],\n'
'    "depth_obs": [],\n'
'    "state_obs": ["robot_obs"],\n'),
'    "actions": ["rel_actions"],\n',
'    "language": ["language"],\n',
'}\n',
'\n',
'env = make_env(dataset_dir, observation_space, device_id)\n',
'os.makedirs(eval_dir, exist_ok=True)\n',
'eval_sr_path = os.path.join(eval_dir, "success_rate.txt")\n',
'eval_result_path = os.path.join(eval_dir, "result.txt")',
))
C.append(md(
"### Run evaluation\n",
"With `debug=True` this saves a GIF per rollout in `vla_utils/eval_results/`.\n",
"**After running:** open a few `*-fail.gif` files and write one or two sentences on *why*\n",
"you think the policy failed (perception? language grounding? long-horizon drift?).",
))
C.append(code(
'results = evaluate_policy(model, env, eval_sr_path, eval_result_path, eval_dir, debug=debug)',
))

write_nb("lab3_C.ipynb", C)
