# Vision-Language-Action (VLA) Policy for Robot Manipulation


## Overview

This lab introduces **Vision-Language-Action (VLA) policy** for diverse manipulation tasks. VLA is a robot control model that takes **visual observations** (images or videos) and **language instructions** as input, and outputs **actions** for the robot. In this lab you will learn to use multi-modal robot manipulation data and inference with a pre-trained VLA model. 


## Lab Structure

Same as previous two labs, there are three levels of progressive difficulty: Level E → Level C → Level A (solve them in order).

- **Level E** (lab3_E.ipynb): Visualize multi-modal robot manipulation data and explore how a VLA policy encodes vision and language.
- **Level C** (lab3_C.ipynb): Run a pretrained policy on sample tasks.
- **Level A**: Analyze policy performance and discuss advantages and limitations. (See below)


## Get Started

### Clone the repository 
```bash
git clone https://github.com/yquantao/eai2025_lab3_vla.git
cd eai2025_lab3_vla
```

### Download CALVIN Benchmark and VLA codebase
```bash
git clone --recurse-submodules https://github.com/mees/calvin.git
```


### Create a Python Virtual Environment
```bash
python3.8 -m venv calvin_venv
source calvin_venv/bin/activate
```

### Install Dependencies
```bash
pip install ipywidgets
cd calvin && sh install.sh
cd vla_utils && bash install.sh
```


### Download Dataset
```bash
cd dataset && sh download_data.sh debug
```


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