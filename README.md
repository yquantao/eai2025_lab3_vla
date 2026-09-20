# Vision-Language-Action (VLA) Policy for Robot Manipulation


## Overview

This lab introduces **Vision-Language-Action (VLA) policy** for diverse manipulation tasks. VLA is a robot control model that takes **visual observations** (images or videos) and **language instructions** as input, and outputs **actions** for the robot. In this lab you will learn to use multi-modal robot manipulation data and inference with a pre-trained VLA model. 


## Lab Structure

Same as previous two labs, there are three levels of progressive difficulty: Level E → Level C → Level A (solve them in order).

- **Level E** (lab3_E.ipynb): Visualize multi-modal robot manipulation data and explore how a VLA policy encodes vision and language.
- **Level C** (lab3_C.ipynb): Run a pretrained policy on sample tasks.
- **Level A**: Analyze policy performance and discuss advantages and limitations. (See below)


## Get Started — course GPU cluster

Use a GPU JupyterLab session with **Python 3.10** and compiler tools available. The setup script installs the required user-space Rust toolchain.

```bash
git clone https://github.com/yquantao/eai2025_lab3_vla.git
cd eai2025_lab3_vla
bash scripts/setup_cluster.sh
```

The script creates `calvin/calvin_venv`, installs CALVIN and the pinned VLA dependencies, downloads the debug dataset, disables EGL for this cluster, and registers the CUDA-aware **Python (calvin_venv_fixed)** kernel. It uses a user-space `virtualenv` fallback when Python 3.10 venv support is unavailable.

Select that kernel in `lab3_E.ipynb` and `lab3_C.ipynb`, refresh JupyterLab if necessary, and run the validation in [STUDENT_SETUP.md](STUDENT_SETUP.md#verify-after-installation). Complete the exercise TODOs and run Level E, then Level C, from the top. Do not upgrade PyTorch Lightning in a notebook cell.

[Full setup commands and optional troubleshooting](STUDENT_SETUP.md) cover the dependency pins, CUDA wrapper, and cluster-specific rendering settings. No system-wide apt installation is part of this setup.

## Level E
See lab3_E.ipynb


## Level C
See lab3_C.ipynb


## Level A – Discussion Task

For **Level A**, you are required to write a **1–2 page discussion** based on the policy you evaluated in **Level C**.

In **Level C**, the model you used was trained on the dataset **task-ABCD**, which means that the policy had access to *all* the tasks in that dataset during training. For **Level A**, we will instead examine how a policy trained only on the dataset **task-ABC** (excluding task *D*) performs, and compare it with the model trained on **task-ABCD**.

Use the papers linked below as references and inspiration when writing your discussion. Your report must include:

### 1. Performance of the Level C model
- Summarize how the policy trained on **task-ABCD** performed.  
- Identify metrics (e.g., success rate, accuracy, task completion time, or instruction-following consistency) that can be used to evaluate the policy.  
- Discuss how the model performs across different tasks and with different types of language instructions.  

### 2. Comparison with the Level A model
- Consider how the model trained only on **task-ABC** generalizes to unseen tasks (such as task *D*).  
- Compare its performance with the Level C model.  

### 3. Challenges for current VLA (Vision-Language-Action) models
- Reflect on the limitations and open challenges these models face, such as:  
  - Generalization to unseen tasks.  
  - Robustness to ambiguous or complex language instructions.  
  - Data efficiency and scaling.  
- If possible, briefly evaluate the VLA model trained only on **task-ABC** and analyze its strengths and weaknesses.  


## 📚 References
- [CALVIN Benchmark](https://github.com/mees/calvin) – Language-conditioned imitation learning for manipulation.  
- [Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation](https://arxiv.org/pdf/2312.13139)
- [π0: A Vision-Language-Action Flow Model forGeneral Robot Control](https://www.physicalintelligence.company/download/pi0.pdf)