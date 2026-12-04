<!--
AI use statement: This README was drafted by Claude (Anthropic; Claude Opus 5.5 via claude.ai) in December 2026,
restructured to the ME/EE 5990 Final Open-Source Release rubric. It was written from the previous README (now
docs/USER_GUIDE.md), the code, commit history and saved captures in this repository, and the author's notes.
Claude also wrote docs/tools/plot_grasp_runs.py and docs/tools/make_readme_figures.py and made the results and
comparison figures from the team's saved captures (both output/runs/ folders).
Every place that still needs team input is marked "TODO(team)". The team reviews, completes and tests everything
before the v1.0 release. Full disclosure: see the "AI-use disclosure" section near the end of this file.
-->

<h1 align="center">Gungnir</h1>

<p align="center">
  <b>Human-approved, AI-predicted grasping for FANUC CRX robot arms: point a wrist depth camera at objects it has never seen, and a Jetson-hosted neural network proposes where to grab them.</b>
</p>

<!-- TODO(team): hero GIF, 5-15 s, < 10 MB. Suggested clip: Capture & Run -> grasps appear -> Approve -> arm moves. -->
<p align="center">
  <img src="docs/media/hero.gif" alt="Gungnir picking an object after a human approves the predicted grasp" width="720"/>
  <br/><i>Gungnir end to end: capture, grasp prediction on the Jetson, human approval, and the pick.</i>
</p>

<p align="center">
Developed by <b>Ryan Poliquin</b>, <b>TODO(team): name of crhess01</b>, <b>TODO(team): name of jcsnyds</b>, and <b>TODO(team): fourth member, if any</b> as the final project for<br/>
<b>ME/EE 5990: Edge AI and Robotics</b>, University of Vermont, Fall 2026.<br/>
Instructor: Dr. Alireza Fath.
</p>

### Team & Contributions

<!-- TODO(team): confirm names, roles and links. Roles below are drafted from each person's commits. -->
| Member | Main role | Links |
|---|---|---|
| Ryan Poliquin | System integration, ROS 2 / MoveIt launch and simulation, Jetson and WSL grasp server, gripper, setup script, documentation | TODO(team): GitHub / LinkedIn |
| TODO(team) (`crhess01`) | Motion planning: Cartesian path planner joint-angle and TCP-pose reporting for the approval panel | TODO(team) |
| TODO(team) (`jcsnyds`) | Repository owner, LLM object selection (`LLM.py`), project planning (`TODO.md`) | [GitHub](https://github.com/jcsnyds) |
| Boaz Lovich | Hardware Designer, , Mechanical Tester | [LinkedIn](https://www.linkedin.com/in/boaz-lovich-322773237/) |

---

## Table of contents

1. [Overview & motivation](#overview--motivation)
2. [Demo](#demo)
3. [System architecture](#system-architecture)
4. [Hardware](#hardware)
5. [Software & libraries](#software--libraries)
6. [Installation](#installation)
7. [Usage / how to run](#usage--how-to-run)
8. [Technical approach](#technical-approach)
9. [Results & evaluation](#results--evaluation)
10. [Limitations, ethics & future work](#limitations-ethics--future-work)
11. [Repository structure](#repository-structure)
12. [Acknowledgments & references](#acknowledgments--references)
13. [AI-use disclosure](#ai-use-disclosure)
14. [License](#license)

The complete operating manual (every launch argument, client and server option, ROS interface and troubleshooting
entry) is in **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**.

---

## Overview & motivation

### The problem

Industrial robots are very good at repeating a motion that someone taught them, and very bad at picking up an
object they have never seen. Conventional pick-and-place cells depend on fixtures, a CAD model of every part, or an
engineer teaching each grasp on the pendant. That is fine for a production line that makes one part for years. It
does not work for high-mix, low-volume work, bin picking, warehouse order picking, or lab automation, where the
objects change constantly.

Learned 6-DoF grasp planners such as Contact-GraspNet [1] can predict grasps for unknown objects directly from a
depth image, but they are usually demonstrated on research arms (Franka Panda) with a workstation GPU. Gungnir asks
whether that capability can be brought to a **collaborative industrial arm (FANUC CRX)** with the network running
on a **low-power edge computer (NVIDIA Jetson Orin Nano)**, while keeping a person in charge of every motion.

### What Gungnir does

1. **See.** An Intel RealSense L515 LiDAR depth camera on the robot's wrist captures colour and depth.
2. **Choose the object (optional).** You type what to pick ("the red can"). A small vision-language model
   (Gemma 4) finds it and the image is cropped around it.
3. **Find objects.** FastSAM [2] segments the image into objects on the client computer.
4. **Predict grasps.** The Jetson runs Contact-GraspNet and returns 100–200 scored 6-DoF grasps.
5. **Approve.** A web page shows every grasp in 2D and 3D, highlights the best one, and dry-runs the motion in
   MoveIt so the operator sees the exact tool pose and joint angles. **Nothing moves until a person approves.**
6. **Pick.** The pneumatic gripper opens, MoveIt drives a straight-line approach from 5 cm out, the gripper closes,
   and the arm backs straight out.

### Key features

- Grasps for **unseen objects** with no CAD models, no training on our objects, and no taught positions.
- **Edge inference** on a Jetson Orin Nano over HTTP, with a drop-in alternative of any Linux/WSL2 PC with an
  NVIDIA GPU.
- **Human-in-the-loop safety:** dry-run preview of TCP pose and joint angles, explicit approval, expiring proposals.
- **Three run modes** with the same commands: full Gazebo simulation, mock robot with the real camera, and the
  real robot through the FANUC ROS 2 driver.
- **Pick by name** with an on-device LLM (Gemma 4 via llama.cpp), falling back to the full frame on any failure.
- **One-command setup** (`setup.py`) that detects which computer it is on.
- Supports the **CRX-30iA** (default) and **CRX-5iA**, with a script to add other CRX models.

### Course modules integrated

<!-- TODO(team): replace with the official module names/numbers from the syllabus. Rubric needs at least two. -->
| Module | How Gungnir uses it |
|---|---|
| TODO(team): M? (e.g. computer vision / deep learning) | FastSAM segmentation and Contact-GraspNet 6-DoF grasp prediction |
| TODO(team): M? (e.g. edge AI deployment on Jetson) | GPU TensorFlow with custom CUDA operators on the Jetson Orin Nano, served over HTTP |
| TODO(team): M? (e.g. ROS 2 / robot motion) | ROS 2 Humble, MoveIt 2 Cartesian planning, ros2_control, FANUC driver, Gazebo |
| M3: ethics, privacy and safety | Human approval of every motion, dry-run preview, safety limits ([see below](#limitations-ethics--future-work)) |
| TODO(team): M? (e.g. generative AI / LLMs) | Gemma 4 object localisation for pick-by-name |

---

## Demo

<!-- TODO(team): two or more GIFs (5-15 s each), saved in docs/media/. Suggestions in the alt text. -->
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/demo_web_ui.gif" alt="Web UI: Capture and Run, grasps appear, approval panel with TCP pose and joint angles" width="100%"/>
      <br/><i>Web UI: live view, Capture & Run, predicted grasps, and the approval panel with the dry-run pose.</i>
    </td>
    <td align="center" width="50%">
      <img src="docs/media/demo_robot_pick.gif" alt="FANUC CRX approaching, grasping and retreating with an object" width="100%"/>
      <br/><i>The robot executes the approved grasp: approach 5 cm out, straight in, close, back out.</i>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/demo_simulation.gif" alt="Gazebo and RViz simulation of the arm picking from a random table scene" width="100%"/>
      <br/><i>Full simulation (<code>mode:=sim camera:=sim</code>): a random table scene, no hardware needed.</i>
    </td>
    <td align="center" width="50%">
      <img src="docs/media/demo_pick_by_name.gif" alt="Typing 'the red can' into the prompt box and the crop box appearing around it" width="100%"/>
      <br/><i>Pick by name: Gemma 4 finds "the red can" and only that region goes to the grasp model.</i>
    </td>
  </tr>
</table>

**Full demo video:** TODO(team): [YouTube (unlisted) link](https://youtube.com/)

### Sample captures

<p align="center">
  <img src="docs/media/gallery_sim_and_real.jpg" alt="Predicted grasps on a simulated table, a real household scene and a real classroom table" width="100%"/>
  <br/><i>The same pipeline on simulated and real L515 depth. Magenta = best grasp, gold = top 10 %, green = top 30 %, grey = the rest. In the household scene the best grasp is on a shelf item in the background, which is why Gungnir asks a person to approve every grasp.</i>
</p>

---

## System architecture

Gungnir is split across two computers. The **GPU computer** (Jetson Orin Nano) only runs the grasp network. The
**client computer** (Ubuntu 22.04 + ROS 2 Humble) owns the camera, segmentation, web page, motion planning and robot.

### Data flow: sensors → AI → decision → actuation

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 260}, "themeVariables": {"fontSize": "15px", "lineColor": "#64748b", "edgeLabelBackground": "#ffffff", "primaryTextColor": "#0f172a"}}}%%
flowchart LR
    subgraph S ["Sensing"]
        L515["📷 <b>Intel RealSense L515</b><br/>RGB 640×480 + LiDAR depth<br/>on the robot wrist"]
    end
    subgraph P ["Processing & AI"]
        LLM["<b>Gemma 4</b> (optional)<br/>find the named object,<br/>crop the image"]
        SAM["<b>FastSAM</b><br/>object segmentation<br/>(client PC)"]
        CGN["🧠 <b>Contact-GraspNet</b><br/>6-DoF grasps + scores<br/>(Jetson Orin Nano)"]
    end
    subgraph D ["Decision"]
        BEST["<b>Best grasp</b><br/>highest score,<br/>converted to the CRX TCP"]
        DRY["<b>MoveIt dry run</b><br/>TCP pose + joint angles"]
        HUMAN["👤 <b>Operator approval</b>"]
    end
    subgraph A ["Actuation"]
        PLAN["<b>Cartesian planner</b><br/>approach → grasp → retreat"]
        ARM["🦾 <b>FANUC CRX</b> +<br/>pneumatic gripper"]
    end

    L515 --> LLM --> SAM --> CGN --> BEST --> DRY --> HUMAN --> PLAN --> ARM

    classDef s fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
    classDef p fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#0f172a
    classDef d fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
    classDef a fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#0f172a
    class L515 s
    class LLM,SAM,CGN p
    class BEST,DRY,HUMAN d
    class PLAN,ARM a
```
*Pipeline from sensor to actuator. Each stage must succeed before the next one runs.*

### What runs where

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 260}, "themeVariables": {"fontSize": "15px", "lineColor": "#64748b", "edgeLabelBackground": "#ffffff", "primaryTextColor": "#0f172a", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8", "titleColor": "#0f172a"}}}%%
flowchart TB
    BROWSER(["👤 <b>Browser</b><br/>http://localhost:8000"])

    subgraph GPU ["🧠 Jetson Orin Nano (or a PC with an NVIDIA GPU)"]
        SERVER["<b>ContactGraspnet_Server.py</b><br/>HTTP, port 8765"]
    end

    subgraph PC ["💻 Client computer: Ubuntu 22.04 + ROS 2 Humble"]
        CAMNODE["<b>l515_node.py</b> (real) /<br/><b>sim_camera_adapter.py</b> (sim)"]
        CLIENT["<b>Gungnir_Client_ROS2.py</b><br/>web page + FastSAM"]
        LLMS["<b>llama-server</b><br/>Gemma 4, port 8080"]
        PLANNER["<b>Cartesian_Path_Planner.py</b>"]
        GRIPNODE["<b>gripper_node.py</b>"]
        MOVEIT["<b>MoveIt 2</b> move_group"]
        CONTROL["<b>ros2_control</b><br/>mock / Gazebo / FANUC driver"]
    end

    subgraph CELL ["🦾 Robot cell"]
        L515["<b>L515</b> on the wrist"]
        ARM["<b>FANUC CRX</b> + gripper"]
    end

    BROWSER <-- "click, view" --> CLIENT
    L515 -- "USB 3" --> CAMNODE
    CAMNODE -- "ROS 2 image topics" --> CLIENT
    CLIENT <-- "prompt / box" --> LLMS
    CLIENT -- "POST /infer (input.npz)" --> SERVER
    SERVER -- "result.npz (grasps, scores)" --> CLIENT
    CLIENT -- "approved pose" --> PLANNER
    CLIENT -- "open / close" --> GRIPNODE
    PLANNER -- "/compute_cartesian_path,<br/>/execute_trajectory" --> MOVEIT
    GRIPNODE -- "/fanuc_gpio_controller/set_bool_io" --> CONTROL
    MOVEIT -- "joint trajectory" --> CONTROL
    CONTROL -- "Ethernet (RMI / stream motion)" --> ARM

    classDef camera fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
    classDef client fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
    classDef motion fill:#ffedd5,stroke:#ea580c,stroke-width:2px,color:#0f172a
    classDef gpu fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#0f172a
    classDef person fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
    classDef robot fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#0f172a
    class CAMNODE,L515 camera
    class CLIENT,LLMS client
    class PLANNER,GRIPNODE,MOVEIT,CONTROL motion
    class SERVER gpu
    class BROWSER person
    class ARM robot
```
*Deployment: processes on each computer and how they talk to each other.*

### ROS 2 nodes, topics and services

| Node / process | Publishes / provides | Subscribes / uses |
|---|---|---|
| `l515_node.py` (real) or `sim_camera_adapter.py` (sim) | `/camera/color/image_raw`, `/camera/depth/image_rect_raw`, `/camera/color/camera_info`, `/camera/depth/camera_info` | L515 over USB, or the Gazebo camera |
| `camera_viz.py` | `/camera/depth/color/points` (PointCloud2), `/camera/depth/image_colorized` | camera topics |
| `Gungnir_Client_ROS2.py` | web page on port 8000 | camera topics; HTTP to the grasp server and the LLM |
| `Cartesian_Path_Planner.py` | `GUNGNIR_POSE` / `GUNGNIR_JOINTS` lines for the approval panel | `/compute_cartesian_path` (service), `/execute_trajectory` (action), TF |
| `move_group` (MoveIt 2) | `/compute_cartesian_path`, `/execute_trajectory` | `/joint_states`, robot description |
| `gripper_node.py` | `/gungnir_gripper/open`, `/gungnir_gripper/close` (`std_srvs/Trigger`), `/gungnir_gripper/state` | `/fanuc_gpio_controller/set_bool_io` |
| `sim_gripper_stub.py` (sim/mock) | `/fanuc_gpio_controller/set_bool_io` (logs only) | n/a |
| `ros2_control` + `joint_trajectory_controller`, `joint_state_broadcaster` | `/joint_states` | trajectories from MoveIt |
| `world_markers.py` (sim) | `/sim_world_markers` | n/a |

All camera topics are in `camera_depth_optical_frame`. Message types and the HTTP protocol are listed in
[docs/USER_GUIDE.md → Interfaces](docs/USER_GUIDE.md#interfaces).

---

## Hardware

<!-- TODO(team): photo of the real cell (robot + gripper + L515 mount + Jetson), landscape, < 1 MB -->
<p align="center">
  <img src="docs/media/hardware_setup.jpg" alt="FANUC CRX arm with the pneumatic gripper and the wrist-mounted L515, Jetson Orin Nano beside it" width="720"/>
  <br/><i>The Gungnir cell: FANUC CRX with the pneumatic gripper and the wrist-mounted L515; the Jetson Orin Nano runs the grasp server.</i>
</p>

### Bill of materials

<!-- TODO(team): confirm quantities, exact models, sources and costs; fill the blanks. -->
| # | Item | Qty | Notes / source |
|---|---|---|---|
| 1 | NVIDIA Jetson Orin Nano Developer Kit (course kit) | 1 | TODO(team): 8 GB? JetPack 7.2; runs `ContactGraspnet_Server.py` |
| 2 | microSD card / NVMe SSD (from the kit) | 1 | TODO(team): size |
| 3 | Jetson power supply (from the kit) | 1 | |
| 4 | Intel RealSense L515 LiDAR depth camera | 1 | USB 3 to the client PC (USB-C cable) |
| 5 | FANUC CRX-30iA (or CRX-5iA) collaborative arm + controller | 1 | ROS 2 driver needs the RMI and stream-motion options |
| 6 | Pneumatic parallel gripper | 1 | CAD in [`CAD/`](CAD/); 24.9 cm max opening, 30 cm flange-to-fingertip |
| 7 | Double-solenoid 24 V air valve | 1 | TODO(team): model; wired to the CRX 8-pin EE connector |
| 8 | M12 8-pin A-coded cable (Phoenix Contact 1424230 mating) | 1 | EE connector → valve coils |
| 9 | L515 camera mount | 1 | TODO(team): 3D-printed? file/link |
| 10 | Client PC (x86-64, Ubuntu 22.04 or Windows + WSL2) | 1 | tested: laptop with NVIDIA RTX A2000 4 GB |
| 11 | Ethernet cables | 2 | client ↔ robot controller; client ↔ Jetson (or shared Wi-Fi) |
| 12 | Compressed air supply + tubing | 1 | TODO(team): pressure |

### CAD and 3D-print files

- Gripper assembly: [`CAD/Pneumatic Gripper.SLDASM`](CAD/) (SolidWorks) and [`CAD/Pneumatic Gripper (1).STEP`](CAD/) (neutral STEP).
- Camera mount / gripper geometry: TODO(team): Onshape link and any STL files (suggest `hardware/`).
- The camera and TCP positions used by the robot model are in
  [`ws_fanuc/src/gungnir/config/gungnir_geometry.urdf.xacro`](ws_fanuc/src/gungnir/config/gungnir_geometry.urdf.xacro)
  (TCP 30 cm along the tool axis; camera 24.6 cm along it and 7.7 cm to the side, from the Onshape model and the
  L515 factory calibration).

### Wiring

| Link | Connection |
|---|---|
| L515 → client PC | USB 3 (on WSL2: shared with `usbipd attach --wsl --busid <BUSID>`) |
| Client PC ↔ Jetson | Ethernet with static addresses (e.g. PC `192.168.137.1`, Jetson `192.168.137.2`) or the same Wi-Fi |
| Client PC ↔ robot controller | Ethernet (FANUC ROS 2 driver, RMI + stream motion) |
| Valve → CRX 8-pin end-effector connector | pin 7 (DO1) = **close** coil → `RO[1]`; pin 6 (DO2) = **open** coil → `RO[2]`; return on pin 8 (GND) or supply from pin 5 (24 V), depending on output type. Pins 6 and 7 must be set to digital output on the controller. |

The complete pin table and first-run checks are in [docs/USER_GUIDE.md → Gripper setup](docs/USER_GUIDE.md#gripper-setup).

---

## Software & libraries

### Platform

| Component | Version | Where |
|---|---|---|
| JetPack (L4T) | 7.2 | Jetson |
| Python | 3.12 (Jetson); TODO(team): 3.10? (client, Ubuntu 22.04 default) | both |
| CUDA | 12.x for TensorFlow (pip `tensorflow[and-cuda]` / Jetson wheel built for cu12); PyTorch from the CUDA 13.2 index on the Jetson | GPU computer |
| Client OS | Ubuntu 22.04 LTS (native or WSL2 on Windows 11) | client |
| ROS 2 | Humble Hawksbill | client |

### Libraries

<!-- TODO(team): fill the "TODO" versions from `pip freeze` / `dpkg -l` (commands in the issue list). -->
| Library / framework | Version | Purpose in this project |
|---|---|---|
| TensorFlow (`tensorflow-jetson-jp7` on the Jetson, `tensorflow[and-cuda]` on a PC) | 2.21.0 | Runs Contact-GraspNet inference on the GPU |
| tf-keras | TODO | Keras 2 API needed by Contact-GraspNet on TensorFlow 2.21 (PC server) |
| Contact-GraspNet (NVlabs) + PointNet++ CUDA ops | checkpoint `scene_test_2048_bs3_hor_sigma_0025` | 6-DoF grasp prediction (custom ops compiled with `compile_tf_ops.sh`) |
| PyTorch | TODO (2.x) | Backend for Ultralytics FastSAM |
| Ultralytics | TODO (8.x) | FastSAM-s segmentation model |
| OpenCV (`opencv-python`) | TODO (4.x) | Image handling, overlays, colourised depth |
| NumPy | <2 on x86-64 Linux, 2.x (<2.6) on Jetson | Arrays, `.npz` exchange format |
| SciPy | ≥1.14 | Rotations and geometry |
| Flask | TODO | Client web page and REST API |
| Plotly | TODO | Interactive 3D grasp view in the browser |
| trimesh, pyrender, pyevtk, timm, pandas, matplotlib | see `requirements.txt` | Contact-GraspNet dependencies, mesh/visualisation helpers |
| openai (Python client) | TODO | Talks to the OpenAI-compatible llama-server |
| huggingface_hub | TODO | Downloads the Gemma 4 model |
| llama.cpp (`llama-server`) | TODO (pinned release in `start_llm_server.py`) | Runs Gemma 4 locally |
| Gemma 4 E2B (GGUF) | E2B (default) / E4B | Locates the named object for cropping |
| pyrealsense2 / Gungnir L515 wrapper | TODO (librealsense 2.54.x is the last with L515 support) | L515 capture ([`IntelRealsense_Driver/`](IntelRealsense_Driver/)) |
| MoveIt 2 | Humble (apt) | Cartesian path planning and execution |
| ros2_control, joint_trajectory_controller | Humble (apt) | Joint control in mock, sim and real |
| Gazebo (gz) + ros_gz_sim, gz_ros2_control | TODO | Simulation |
| FANUC ROS 2 driver (`fanuc_driver`) | vendored in `ws_fanuc/src/fanuc_driver` (Humble) | Real-robot hardware interface, GPIO controller |

**Dependency files** (install everything listed above):
[`requirements.txt`](requirements.txt) and [`constraints.txt`](constraints.txt) (Python, installed by `setup.py`),
[`ws_fanuc/src/gungnir/package.xml`](ws_fanuc/src/gungnir/package.xml) (ROS 2, installed by `rosdep`), and
[`setup.py`](setup.py), which installs both.

---

## Installation

Gungnir has **two parts**: the grasp server on the GPU computer and the client on the client computer. Do steps 1–2
on **both** computers. One x86-64 PC with an NVIDIA GPU can run both parts (see
[Server on a PC](docs/USER_GUIDE.md#server-on-a-pc-wsl2-or-linux)).

**Requirements**

| | GPU computer (server) | Client computer |
|---|---|---|
| Hardware | Jetson Orin Nano (or x86-64 PC with an NVIDIA GPU, ≥4 GB) | x86-64 PC |
| OS | JetPack 7.2 (or Ubuntu 22.04 / WSL2) | Ubuntu 22.04 (or Windows 11 + WSL2) |
| Connected to | the client | the server, the L515 (USB 3), the robot controller (Ethernet) |
| Disk | TODO(team) | TODO(team) (ROS 2, Gazebo, llama.cpp, Gemma ≈3 GB) |

### 1. Clone the repository (both computers)

```bash
cd ~
git clone https://github.com/jcsnyds/Gungnir.git
cd Gungnir
```

Clone into your home folder (`~/Gungnir`); the launch files look there first.

### 2. Run the setup script (both computers)

```bash
# Jetson (no camera attached):
python3 setup.py --skip-realsense

# Client PC:
python3 setup.py
```

`setup.py` detects the machine and:

- creates a Python environment in `.venv/` and installs `requirements.txt` with `constraints.txt`;
- **Jetson:** installs the GPU TensorFlow wheel and CUDA PyTorch, and compiles Contact-GraspNet's PointNet++ CUDA
  operators;
- **client:** installs ROS 2 Humble, the L515 driver, llama.cpp and Gemma 4 E2B, then runs `rosdep install` and
  `colcon build --symlink-install` in `ws_fanuc/`;
- **PC with an NVIDIA GPU:** also prepares it to run the server (`tf-keras`, GPU check, x86-64 operator check).

Setup takes a long time (llama.cpp alone is 10–30 min) and asks for your `sudo` password. All options:
[setup.py options](docs/USER_GUIDE.md#setuppy-options).

### 3. Model weights and data

No separate download is needed for the grasp model:

| Asset | Size | Where it comes from |
|---|---|---|
| Contact-GraspNet checkpoint `scene_test_2048_bs3_hor_sigma_0025` | 109 MB folder (two checkpoints + training log; largest file 27 MB) | committed in [`contact_graspnet/checkpoints/`](contact_graspnet/checkpoints/) (pretrained by NVIDIA, [original download](https://github.com/NVlabs/contact_graspnet#download-models-and-data)) |
| FastSAM-s weights | 23 MB | committed as [`ws_fanuc/src/gungnir/scripts/FastSAM-s.pt`](ws_fanuc/src/gungnir/scripts/) (Ultralytics) |
| Gemma 4 E2B (GGUF) | ≈3 GB | downloaded from Hugging Face by `setup.py` (or `python start_llm_server.py --install-only`) |
| Example captures | small | [`output/runs/`](output/runs/) (RGB, depth, results from real L515 captures) |

No dataset is needed: Gungnir uses the pretrained model and was **not** retrained (see
[Technical approach](#technical-approach)).

### 4. Windows only: share the L515 with WSL2

From an **administrator** PowerShell:

```powershell
usbipd list                           # note the BUSID of the Intel RealSense L515
usbipd bind   --busid <BUSID>         # once
usbipd attach --wsl --busid <BUSID>   # after every replug or reboot
```

### 5. Check the install

```bash
# Client: the ROS package is found
source /opt/ros/humble/setup.bash && source ~/Gungnir/ws_fanuc/install/setup.bash
ros2 pkg prefix gungnir

# GPU computer: TensorFlow sees the GPU
source ~/Gungnir/.venv/bin/activate
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Tip: add the two `source` lines to the end of `~/.bashrc`.

---

## Usage / how to run

### 1. Start the grasp server (GPU computer)

```bash
ssh <user>@<jetson ip>
cd ~/Gungnir && source .venv/bin/activate
python ContactGraspnet_Server.py            # on a 4 GB PC GPU add: --forward-passes 2
```

Expected output (model loading takes a while); note the address it prints:

```text
[server] model ready
```

### 2. Start the client (client computer)

The safest first run is the full simulation (no hardware needed):

```bash
ros2 launch gungnir gungnir.full.launch.py mode:=sim camera:=sim grasp_server:=<jetson ip>
```

| Run mode | Command | Use it to |
|---|---|---|
| Simulation | `mode:=sim camera:=sim` | test everything without hardware |
| Mock robot + real camera | `mode:=mock camera:=real` | real grasps on real objects; only the RViz robot moves |
| Real robot | `mode:=real camera:=real robot_ip:=<robot ip>` | pick real objects (start with `client_args:="--move-speed 0.05"`) |

Add `robot_model:=crx5ia` for a CRX-5iA. RViz opens, and the launch also starts the gripper node and the Gemma 4
server (`[llm_server]` log lines).

### 3. Pick something up

1. Open **http://localhost:8000**. Wait for the server pill to turn green (**ready**).
2. *(Optional)* type the object into the prompt box, e.g. `the red can`.
3. Click **Capture & Run**. The grasps appear in 2D and 3D; the best one is **magenta**.
4. Check the **Proposed robot move** panel: TCP pose (x, y, z, roll, pitch, yaw in `world`) and joint angles for
   the approach and the grasp, from a MoveIt dry run. Red text means the move cannot be planned.
5. Click **Approve & move robot** and confirm.

<!-- TODO(team): screenshot of the web UI after a capture, with the approval panel visible -->
<p align="center">
  <img src="docs/media/web_ui_screenshot.png" alt="Gungnir web page after a capture: live view, grasp overlay, 3D view and approval panel" width="720"/>
  <br/><i>Expected output: the web page after Capture & Run, with the proposed move waiting for approval.</i>
</p>

Every capture is saved in `ws_fanuc/src/gungnir/scripts/output/runs/<date-time>/` (`input.npz`, `result.npz`,
`overlay.jpg`, `scene.json`, `meta.json`).

### 4. Stop safely

1. **Real robot:** keep the teach pendant / emergency stop in reach at all times. If anything looks wrong, press
   E-stop first, ask questions later.
2. Wait until the step pill says **ready** (no pick running). Use **Open gripper** to release a held object.
3. Press `Ctrl+C` in the launch terminal. The launch stops the client, MoveIt, the controllers and (in sim)
   Gazebo, and cleans up leftover Gazebo processes.
4. Press `Ctrl+C` in the server terminal on the Jetson.

### Troubleshooting (most common)

| Problem | Fix |
|---|---|
| Server pill never turns **ready** | `curl http://<server ip>:8765/health` from the client. Check the IP, subnet and that port 8765 is not firewalled. |
| `package 'gungnir' not found` | `source ~/Gungnir/ws_fanuc/install/setup.bash` in this terminal. |
| `setup.py` stops at `rosdep install` (`ros-humble-warehouse-ros-mongo`) | Known issue: `python3 setup.py --skip-rosdep`. |
| Sim: controller spawner fails, or every move fails with `-4` | Leftover Gazebo: `pkill -9 -f gazebo; ros2 daemon stop`, then relaunch. |
| Capture button stays grey ("camera starting...") | Add `camera:=real` (mock mode starts without a camera). |
| No L515 inside WSL | `usbipd attach --wsl --busid <BUSID>` again. |
| GPU out of memory on a PC (`ResourceExhausted`) | Restart the server with `--forward-passes 2` (or 1). |
| Approval panel: "The planner could not plan this move" | The straight-line path is unreachable. Move the arm and capture again. |
| Real robot misses by a constant offset | Camera mount in `gungnir_geometry.urdf.xacro` does not match reality; re-measure `l515_mount_joint`. |
| Jaws open when they should close | Swap `gripper_close_output:=` and `gripper_open_output:=`. |

The full table (25+ entries) is in [docs/USER_GUIDE.md → Troubleshooting](docs/USER_GUIDE.md#troubleshooting).

---

## Technical approach

### Model choice

We needed a grasp planner that (a) works on **objects it has never seen**, (b) outputs **full 6-DoF** grasps (a
wrist camera on a 6-axis arm views scenes from any angle, so top-down planar grasps are too limiting), and (c) runs
on a Jetson.

| Option | Why we did / did not use it |
|---|---|
| **Contact-GraspNet** [1] (chosen) | 6-DoF grasps for unknown objects directly from one depth image of a cluttered scene; pretrained checkpoint and code available; single forward pass, no sampling-and-refining loop. |
| 6-DOF GraspNet [3] | Also 6-DoF, but samples and refines grasps per object with a VAE, which is slower and needs per-object point clouds. |
| Dex-Net 2.0 [4] | Fast and robust, but plans planar (top-down) grasps only. |
| Training our own network | No labelled grasp dataset for our gripper and not enough time or GPU to generate one in a semester. |

For segmentation we chose **FastSAM-s** [2] (a CNN-based, real-time Segment-Anything alternative small enough for
the client CPU/GPU). For pick-by-name we use **Gemma 4 E2B** served by llama.cpp, because it runs offline on the
client PC and returns a bounding box from a text prompt.

### Dataset

We did **not** train or fine-tune any model; all three networks are used with their published weights.

| Model | Training data (by its authors) |
|---|---|
| Contact-GraspNet | Simulated scenes built from the ACRONYM dataset [5]: ≈17.7 M physics-verified grasps on ≈8.9 k ShapeNet objects, for a **Franka Panda** gripper (8 cm opening). Checkpoint `scene_test_2048_bs3_hor_sigma_0025`: 2048 input points, σ = 0.0025 depth noise augmentation, trained 16 epochs (training log in the checkpoint folder). |
| FastSAM-s | SA-1B (≈2 % subset) as used by the FastSAM authors. |
| Gemma 4 | Google's pretraining data. |

Our own data are the **evaluation captures** the client saved during development (Oct 18 – Dec 3, 2026), in
[`output/runs/`](output/runs/) and [`ws_fanuc/src/gungnir/scripts/output/runs/`](ws_fanuc/src/gungnir/scripts/output/runs/).
Each holds the RGB-D input (`input.npz`), the grasps (`result.npz`), an overlay image and `meta.json` (timing, grasp
count, best score, prompt and crop):

| Source | Completed captures | Scenes |
|---|---|---|
| Real L515 | 10 | classroom table (can, Jetson box), household floor (paper-towel roll, shelf), workbench (tape measure, wrench) |
| Simulated L515 (Gazebo) | 18 | generated table with a green and a red cylinder, a white block, a blue sphere and a pink box, with depth noise |
| Incomplete (no inference) | 4 | cancelled or LLM server not yet running |

The simulated scene comes from `make_world.py --seed N` with realistic depth noise (`depth_noise:=true`). These are
development captures, not a balanced benchmark: the scenes, objects and lighting were not controlled.

### Training procedure

None. Contact-GraspNet's training procedure (contact-based grasp representation, per-point success, approach and
width heads, trained on rendered depth with noise) is described in [1]. Our work was in **deployment and
integration**: adapting a model trained for a Panda hand to a different gripper, a different camera and an
industrial arm.

### Edge deployment on the Jetson Orin Nano

- **Runtime:** TensorFlow 2.21 GPU build for JetPack 7.2 (community wheel, CUDA 12), Python 3.12.
- **Custom CUDA operators:** Contact-GraspNet's PointNet++ layers (sampling, grouping, interpolation) are custom
  TensorFlow ops. We compile them **on the device** with `compile_tf_ops.sh` (Jetson build `tf_*_so.so`, x86-64
  build `tf_*_so_x86_64.so`; each loader picks its own).
- **Memory:** GPU memory growth is enabled so TensorFlow does not reserve all of the Jetson's shared CPU/GPU memory at start-up.
- **Speed/quality knob:** `--forward-passes N` runs N batched passes over different point subsamples (more grasps,
  more time and memory). Our captures used 3 (October) and 5 (November on, the default) on the Jetson, and 2 on
  the 4 GB laptop GPU.
- **Serving:** the model is loaded **once** and kept warm in a persistent HTTP server (`/health`, `/infer`,
  `/restart`); the client sends compressed `.npz` arrays (depth, K, RGB). The server rejects pickled uploads,
  supports a bearer token, and restarts itself in place if the model fails.
- **TensorRT / FP16: not used.** The custom PointNet++ ops have no TensorRT plugins, so converting the graph would
  mean rewriting them. Inference runs in FP32. This is the main optimisation left on the table (see Future work).

### Grasp to robot motion

1. **Gripper conversion.** Contact-GraspNet places a grasp at the *base* of the Panda hand. Our TCP (`tcp_frame`)
   is at the fingertip centre, so each grasp is shifted 10.34 cm forward along its approach axis. Both grippers use
   z = approach and x = closing direction, so no rotation is needed.
2. **Selection.** The highest-scoring grasp (optionally above `--min-score`) is proposed.
3. **Frame fixing.** The grasp is expressed in the camera frame, which moves with the arm, so the planner first
   transforms it to `base_link` with TF.
4. **Dry run.** `Cartesian_Path_Planner.py --plan-only` plans both moves without executing and prints the TCP pose
   in `world` and the joint angles; the web page shows them for approval.
5. **Pick sequence.** open gripper → straight-line move to 5 cm behind the grasp → straight-line move to the
   grasp → close → straight 5 cm retreat along −z of the TCP. Each step runs only if the previous succeeded, and
   paths with a joint jump >10° between points are refused.

### Key design decisions and alternatives we tried

| Decision | Alternative we tried first | Why we changed |
|---|---|---|
| Grasp server over **HTTP** on a separate GPU computer | Client and model in one process, then a pipe protocol | Lets the Jetson (or any GPU PC) serve the model; survives model crashes; easy health checks. |
| Camera through **ROS 2 topics** (`l515_node.py`) | Camera read directly inside the client | Real and simulated cameras become interchangeable; RViz can show the point cloud. |
| Segment **only the captured frame** | FastSAM on every live frame | Live segmentation wasted GPU time and slowed the stream. |
| **Grow** the LLM box (pad 50 % per side, ≥128 px) | Reject boxes under 64 px, crop exactly to the box | A 69×56 px sphere box was rejected; exact crops of ~72×80 px gave the model so few points that it returned only 2 grasps. |
| **Human approval** + dry run | Move straight to the best grasp | MoveIt does not know where the objects are, and the model's collision check is for the smaller Panda hand. |
| Objects **not** in the MoveIt planning scene | Add them as obstacles | A grasp requires contact; planning would always fail. |
| Server can also run on **WSL2** | Jetson only | Development without the Jetson; the laptop's RTX A2000 needed `--forward-passes 2`. |

<p align="center">
  <img src="docs/media/crop_padding_cases.jpg" alt="Three LLM crops: a tiny unpadded crop with 2 grasps, a padded crop with the best grasp on the sphere, and a padded crop whose best grasp is on the wrong object" width="100%"/>
  <br/><i>Why the crop is padded, and the problem padding leaves. Left: an exact 72×80 px crop leaves too few points (2 grasps). Middle: the padded crop works. Right: padding also brings in the neighbouring cylinder, and the best grasp lands on it, because the grasp server does not yet use the segmentation map to keep grasps on the named object.</i>
</p>

---

## Results & evaluation

<!-- TODO(team): the rubric requires comparison against the success criteria you set in Milestone 1.
     Copy each criterion and target from your Milestone 1 submission into the table below and fill the measured
     values. Suggested trial protocol: N >= 10 captures per scene in mock mode with the real L515 and, if possible,
     N >= 10 approved picks on the real robot. -->

### Against the Milestone 1 success criteria

| Milestone 1 criterion | Target | Measured | Met? |
|---|---|---|---|
| Grasp inference time on the Jetson | TODO(team) | **3.9 s** median warm (3.6–4.1 s, 8 captures, 5 passes); 11.4–14.0 s on 7 slow captures | TODO |
| Grasp inference time on the PC GPU (RTX A2000) | TODO(team) | **0.7 s** median (0.5–1.4 s, 7 captures, 2 passes) | TODO |
| Grasps returned per full-frame capture | TODO(team) | **90** median at 5 passes (0–200) | TODO |
| Best-grasp score, full frame | TODO(team) | **0.70** median at 5 passes | TODO |
| Best grasp lands on the intended object | TODO(team) | TODO(team): x / N captures | TODO |
| MoveIt dry run plans the best grasp | TODO(team) | TODO(team): x / N captures | TODO |
| Successful picks (object lifted and held) | TODO(team) | TODO(team): x / N trials (sim / real) | TODO |
| Pick-by-name: LLM box on the named object | TODO(team) | **6 / 7** crops (all reported confidence 0.95); ≈12 s per LLM call on CPU | TODO |
| Pick-by-name: best grasp on the named object (padded crops) | TODO(team) | **2 / 4** captures | TODO |
| End-to-end time, Capture → robot at grasp | TODO(team) | TODO(team) | TODO |

### Grasp prediction speed and quality

<!-- TODO(team): confirm which computer served each batch. Assumed from the forward-pass setting and dates:
     3 passes = October (Jetson?), 5 passes = Nov 22 - Dec 3 (Jetson), 2 passes = Dec 2 (WSL2 laptop, RTX A2000 4 GB).
     The October 3-pass captures were faster than the later 5-pass ones (0.9 s vs 3.9 s warm); if they ran on a
     different machine or JetPack/TensorFlow version, say so here. -->

| Forward passes | Server (assumed) | Captures | Inference time, median (min–max) | Grasps, median (min–max) | Best score, median |
|---|---|---|---|---|---|
| 2 | Laptop GPU, RTX A2000 4 GB (WSL2) | 8 | 0.74 s (0.53–6.90) | 61 (2–70) | 0.25 |
| 3 | Jetson Orin Nano (Oct) | 5 | 4.71 s (0.93–7.43) | 114 (105–200) | 0.47 |
| 5 | Jetson Orin Nano (Nov–Dec) | 15 | 4.05 s (3.57–13.97) | 90 (0–200) | 0.70 |

<p align="center">
  <img src="docs/media/results_grasp_runs.png" alt="Dot plot of inference time per capture by forward passes, and a histogram of grasp scores" width="820"/>
  <br/><i>(a) Grasp inference time of all 28 completed captures, as measured by the client, grouped by forward passes. (b) Distribution of all 2,491 grasp scores from the 26 captures whose results could be read. Made with <code>docs/tools/plot_grasp_runs.py</code>.</i>
</p>

**What the numbers show.**

- **Latency is bimodal.** On the Jetson at 5 passes, 8 captures took 3.6–4.1 s but 7 took 11.4–14.0 s. The PC and
  the 3-pass captures show the same pattern (one or two slow captures, the rest fast). Most slow captures were
  the first of a session or followed a pause or a failed capture. We did not profile it; a likely cause is
  one-time GPU/graph initialisation in TensorFlow rather than the scene. A warm-up inference at server
  start would hide it from the operator.
- **More passes, better best grasp.** Full-frame captures at 5 passes had a median best score of 0.70, against
  0.47 at 3 passes. Scores rank grasps; they are not calibrated success probabilities, and most grasps score
  0.2–0.4 (panel b).
- **Cropping cost grasp quality.** In the same simulated scene at 2 passes, the three full-frame captures had best
  scores of 0.64–0.76, while all five cropped captures had best scores of 0.20–0.25, just above the model's
  acceptance thresholds (0.23 and 0.18 in the checkpoint config). Cropping removes most of the point cloud,
  including the table around the object that the network uses as context.

### Pick by name

| Capture | Prompt | Crop | Grasps | Best score | Outcome |
|---|---|---|---|---|---|
| 12-02 23:37 | blue sphere | rejected: box 69×56 px < 64 px minimum | 60 | 0.76 (full frame) | led to the padding change |
| 12-02 23:41 | red cylinder | exact (72×80 px) | 2 | 0.20 | on the object, too few points |
| 12-02 23:44 | red cylinder | exact | 2 | 0.20 | on the object, too few points |
| 12-02 23:47 | Green Cylinder | exact | 66 | 0.25 | on the object |
| 12-02 23:52 | blue sphere | padded | 16 | 0.25 | ✅ best grasp on the sphere |
| 12-03 00:17 | white block | padded | 62 | 0.25 | ❌ best grasp on the neighbouring cylinder |
| 12-03 10:35 | Tape Measure | padded | 0 | n/a | ❌ Gemma boxed the wrench |
| 12-03 10:37 | Red Tape Measure | padded | 92 | 0.42 | ✅ best grasp on the tape measure |

Four earlier completed captures with a prompt (Nov 22, before cropping existed, and Dec 2, before the LLM server was running) used the full frame.

<p align="center">
  <img src="docs/media/pick_by_name_fail_success.jpg" alt="Workbench capture: the prompt Tape Measure boxes the wrench, the prompt Red Tape Measure boxes the tape measure" width="100%"/>
  <br/><i>Pick by name on the real workbench. "Tape Measure" makes Gemma 4 box the wrench (with confidence 0.95) and no grasps are found; "Red Tape Measure" boxes the right object and gives 92 grasps.</i>
</p>

<!-- TODO(team): add a pick-success plot or table (e.g. successes per object type, sim vs real) once trials are done. -->

---

## Limitations, ethics & future work

### Known limitations and failure cases

- **Gripper mismatch.** The model predicts grasps for an 8 cm Panda hand; our jaws open to 24.9 cm and the fingers
  are 30 cm long. Objects wider than 8 cm get no grasps, and its collision check does not cover our longer fingers.
- **No gripper feedback.** There are no jaw sensors: "closed" means the command was sent, not that an object is held.
- **Objects are invisible to MoveIt**, so the operator must check the path in the 3D view.
- **Sensing.** The L515 (LiDAR) struggles with transparent, black/absorbent and very shiny objects, and with bright
  sunlight. Wrong depth → wrong grasps.
- **Background grasps.** Without a prompt, grasps are predicted on everything in range, including furniture
  (in the household capture the best grasp was on a shelf item, not the towel roll).
- **The LLM can pick the wrong object, confidently.** "Tape Measure" boxed a wrench; every box in our captures
  reported confidence 0.95, so the confidence value cannot be used to reject bad boxes.
- **Crops can include neighbours.** The padded crop brings nearby objects in, and the server ignores the
  segmentation map, so the best grasp can land on the wrong object (1 of 4 padded captures). Cropped captures also
  scored lower (best 0.20–0.25 vs 0.64–0.76 full frame).
- **Pick-by-name** on the CPU takes tens of seconds; on a 4 GB GPU the model cannot share memory with the grasp server.
- **Simulated gripper does not move**, so a simulated pick moves the arm but never carries the object.
- **Calibration.** The camera pose is from CAD and factory intrinsics, not a hand-eye calibration. A moved camera
  means every grasp is offset.
- **Validation status.** TODO(team): update. As of 2026-12-03 the full pipeline works in simulation; the gripper
  sequence and real-robot motion were TODO(team): tested / not yet tested on the physical CRX.

### Dataset bias

ACRONYM grasps come from ShapeNet CAD models (household objects, mostly rigid and opaque) evaluated in a physics
simulator with one gripper. Deformable, articulated, transparent or very small objects, and industrial parts
(sheet metal, castings), are under-represented, so the model is less reliable on exactly the parts a factory might
care about. FastSAM and Gemma inherit the biases of their web-scale training data; for example, an object described
with a regional or uncommon name may not be found.

### Privacy (Module 3)

- The wrist camera sees **people and the room**, not just the table, and every capture (RGB + depth) is saved to
  disk. Captures that include people should be deleted or not committed to the repository.
- All AI runs **on premises** (Jetson + local llama.cpp). No images leave the lab.
- The web page has **no login**. Never expose port 8000 to an untrusted network; use
  `ssh -L 8000:localhost:8000` for remote access, and a `--token` on the grasp server on shared networks.

### Safety (Module 3)

- **A person approves every motion**, after seeing the predicted grasp, the 3D scene, and the planned pose and
  joint angles. Proposals expire after 120 s because the camera moves with the arm.
- Test every new scene in simulation first; start real runs at `--move-speed 0.05`; keep people out of the work
  envelope and the E-stop in reach, even though the CRX is a collaborative robot.
- The **gripper is a pinch hazard**: the Open/Close buttons act immediately.
- Straight-line paths with large joint jumps are refused; each pick step runs only if the one before succeeded.
- Automation bias: an operator who approves hundreds of grasps may stop checking them. The dry-run numbers and the
  red "could not plan" warning are there to keep the decision informed.

### Future work

1. **TensorRT / FP16** inference with plugins for the PointNet++ ops, plus a warm-up pass at server start.
2. **Fine-tune Contact-GraspNet for our gripper** (regenerate ACRONYM-style grasps with our finger geometry) so
   wide objects get grasps and collisions are checked correctly.
3. **Use the segmentation map** in the grasp model (`local_regions` / `filter_grasps`) to keep grasps on the chosen
   object (currently the map is saved but not used by the server).
4. **Gripper sensors** (the two free digital inputs on the EE connector) to confirm open/closed and detect a held part.
5. **Hand-eye calibration** of the L515 instead of CAD values.
6. Add scene objects to MoveIt as obstacles (except the target) and **place** the object after the pick.
7. Systematic evaluation: fixed object set, N trials per object, success rate in sim and on the real robot.

---

## Repository structure

```text
Gungnir/
├── README.md                      # this report
├── LICENSE                        # Apache-2.0 (our code)
├── setup.py                       # one-command installer for the Jetson and the client
├── requirements.txt, constraints.txt   # Python dependencies (installed by setup.py)
├── ContactGraspnet_Server.py      # GPU computer: grasp server (HTTP, port 8765)
├── compile_tf_ops.sh              # builds the PointNet++ CUDA operators
├── LLM.py                         # Gemma 4 object localisation (pick by name)
├── start_llm_server.py            # builds/starts llama-server with Gemma 4 on the client
├── contact_graspnet/              # NVIDIA Contact-GraspNet (third party) + checkpoint + operator builds
├── IntelRealsense_Driver/         # L515 Python driver wrapper and installer
├── CAD/                           # pneumatic gripper (SolidWorks + STEP)
├── docs/
│   ├── USER_GUIDE.md              # full manual: every option, interface, troubleshooting
│   ├── media/                     # GIFs, photos and figures used in this README
│   ├── tools/                     # plot_grasp_runs.py (results figure, tables), make_readme_figures.py
│   └── flowcharts/                # TODO(team): flowcharts of AI-assisted code
├── output/runs/, results/, Sample Images/   # October captures and earlier results
├── Archive/                       # pre-ROS 2 versions (Odin.py, first client)
└── ws_fanuc/src/                  # ROS 2 workspace
    ├── fanuc_driver/              # FANUC ROS 2 driver (third party, Apache-2.0)
    └── gungnir/                   # our ROS 2 package
        ├── launch/                # gungnir.launch.py (robot), gungnir.full.launch.py (robot + client + LLM)
        ├── config/                # URDF/xacro (robot + gripper + camera), MoveIt, controllers, joint limits
        ├── worlds/                # Gazebo table scene
        └── scripts/
            ├── Gungnir_Client_ROS2.py     # entry point: web page, FastSAM, approval, pick sequence
            ├── Cartesian_Path_Planner.py  # straight-line MoveIt moves, dry run
            ├── gripper_node.py            # pneumatic gripper open/close service
            ├── l515_node.py               # real L515 → ROS 2 topics
            ├── sim_camera_adapter.py      # Gazebo camera → same topics
            ├── output/runs/               # captures saved by the client since November (evaluation data)
            └── ...                        # simulation, RViz and robot-model helpers
```

**Entry points:** `python ContactGraspnet_Server.py` (GPU computer) and
`ros2 launch gungnir gungnir.full.launch.py` (client), as in [Usage](#usage--how-to-run).

---

## Acknowledgments & references

We built on the following work; thank you to their authors.

- **Contact-GraspNet** (NVIDIA): model, code and pretrained checkpoint, [github.com/NVlabs/contact_graspnet](https://github.com/NVlabs/contact_graspnet) (NVIDIA Source Code License).
- **PointNet++ TensorFlow ops** (included in Contact-GraspNet), [github.com/charlesq34/pointnet2](https://github.com/charlesq34/pointnet2).
- **FastSAM** via **Ultralytics**, [docs.ultralytics.com/models/fast-sam](https://docs.ultralytics.com/models/fast-sam/).
- **FANUC ROS 2 Driver**: hardware interface, GPIO controller and CRX models, [github.com/FANUC-CORPORATION/fanuc_driver](https://github.com/FANUC-CORPORATION/fanuc_driver) ([docs](https://fanuc-corporation.github.io/fanuc_driver_doc/humble/)).
- **ROS 2 Humble**, **MoveIt 2**, **ros2_control** and **Gazebo**: [docs.ros.org/en/humble](https://docs.ros.org/en/humble/), [moveit.ai](https://moveit.ai/).
- **Gemma 4** (Google) and **llama.cpp**: [ai.google.dev/gemma](https://ai.google.dev/gemma), [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
- **Intel RealSense SDK** (librealsense), [github.com/IntelRealSense/librealsense](https://github.com/IntelRealSense/librealsense).
- **TensorFlow for JetPack 7** community wheel, [github.com/RitishKam/tensorflow-jetson-jp7](https://github.com/RitishKam/tensorflow-jetson-jp7).
- **usbipd-win** for USB in WSL2, [github.com/dorssel/usbipd-win](https://github.com/dorssel/usbipd-win).
- **NVIDIA Jetson / Edge AI Teaching Kit** materials used in ME/EE 5990. TODO(team): name the specific modules or labs you reused.
- Dr. Alireza Fath and the ME/EE 5990 course staff. TODO(team): lab space / robot access acknowledgments.

### References

1. M. Sundermeyer, A. Mousavian, R. Triebel, D. Fox, "Contact-GraspNet: Efficient 6-DoF Grasp Generation in Cluttered Scenes," *ICRA*, 2021. [arXiv:2103.14127](https://arxiv.org/abs/2103.14127)
2. X. Zhao et al., "Fast Segment Anything," 2023. [arXiv:2306.12156](https://arxiv.org/abs/2306.12156)
3. A. Mousavian, C. Eppner, D. Fox, "6-DOF GraspNet: Variational Grasp Generation for Object Manipulation," *ICCV*, 2019. [arXiv:1905.10520](https://arxiv.org/abs/1905.10520)
4. J. Mahler et al., "Dex-Net 2.0: Deep Learning to Plan Robust Grasps with Synthetic Point Clouds and Analytic Grasp Metrics," *RSS*, 2017. [arXiv:1703.09312](https://arxiv.org/abs/1703.09312)
5. C. Eppner, A. Mousavian, D. Fox, "ACRONYM: A Large-Scale Grasp Dataset Based on Simulation," *ICRA*, 2021. [arXiv:2011.09584](https://arxiv.org/abs/2011.09584)
6. C. R. Qi, L. Yi, H. Su, L. J. Guibas, "PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space," *NeurIPS*, 2017. [arXiv:1706.02413](https://arxiv.org/abs/1706.02413)
7. A. Kirillov et al., "Segment Anything," *ICCV*, 2023. [arXiv:2304.02643](https://arxiv.org/abs/2304.02643)

### Citing Gungnir

```bibtex
@misc{gungnir2026,
  title        = {Gungnir: Human-Approved 6-DoF Grasping for FANUC CRX Robots with Edge AI},
  author       = {Poliquin, Ryan and TODO(team)},
  year         = {2026},
  howpublished = {ME/EE 5990 Edge AI and Robotics, University of Vermont},
  url          = {https://github.com/jcsnyds/Gungnir}
}
```

---

## AI-use disclosure

Generative AI was used throughout this project to write, debug and document code. The team set the requirements,
designed the system, integrated the code, and tested on the hardware. **Every AI-assisted file has an AI use
statement at its top**, naming the tool, the date, what was generated or changed, and whether it was tested.

**Tools used:** Claude (Anthropic; Claude Sonnet 5.5 and Claude Opus 5.5 via claude.ai), ChatGPT (OpenAI; including
GPT-6), and Gemini (Google).

| Part of the project | How AI was used | Tested on hardware? | Flowchart |
|---|---|---|---|
| `ContactGraspnet_Server.py` | Written by Claude; later converted from a pipe protocol to HTTP; CUDA library path fix for WSL2 | Yes (Jetson and WSL2) | TODO(team) |
| `Gungnir_Client_ROS2.py` | First written by Claude; ChatGPT moved the camera to ROS 2 topics; Claude added best-grasp selection, approval panel, grasp-to-TCP conversion, approach move, pick sequence, dry-run preview, LLM crop padding | TODO(team): update | TODO(team) |
| `Cartesian_Path_Planner.py` | ChatGPT helped write the MoveIt straight-line planner; Claude added options, the approach move and the dry-run report | TODO(team) | TODO(team) |
| `gripper_node.py` | Written by Claude from the team's wiring description | TODO(team) | TODO(team) |
| `l515_node.py` | Generated by Claude | Yes, real L515 in mock mode | TODO(team) |
| `gungnir.launch.py`, `gungnir.full.launch.py` | Launch file written by the team, extended by Claude (safe start-up, arm choice, gripper, LLM server); full launch written by Claude | Partly | TODO(team) |
| `setup.py`, `requirements.txt`, `constraints.txt` | Started by Claude; ChatGPT added venv and ROS 2 installation; Claude added the workspace build and PC GPU-server setup | Partly | TODO(team) |
| `start_llm_server.py` | Written by Claude from the team's requirements | TODO(team) | TODO(team) |
| `compile_tf_ops.sh` | Written by the team; Claude added GPU-architecture detection and per-machine filenames | Yes (WSL2) | n/a |
| `IntelRealsense_Driver/` | ChatGPT and other assistants designed and wrote the L515 wrapper | Yes (Linux) | TODO(team) |
| `gungnir_geometry.urdf.xacro` | Camera mount position calculated with Claude from the Onshape model and datasheet | Yes | n/a |
| `docs/tools/plot_grasp_runs.py`, `docs/tools/make_readme_figures.py` and this README | Written by Claude from the repository and the team's notes; reviewed by the team | n/a | n/a |

The complete, file-by-file record is in [docs/USER_GUIDE.md → AI Use Statement](docs/USER_GUIDE.md#ai-use-statement).
Files not listed there (for example the simulation helpers, `LLM.py`, `make_world.py`) were written without AI.
Third-party code (`contact_graspnet/`, `ws_fanuc/src/fanuc_driver/`) is not covered, except the edits recorded at
the top of the changed files.

**Flowcharts of AI-assisted code** (Milestone 2 requirement): TODO(team): link them here, e.g.
[`docs/flowcharts/`](docs/flowcharts/).

---

## License

Our code is released under the **Apache License 2.0**; see [`LICENSE`](LICENSE).

Third-party components keep their own licenses:

| Component | License |
|---|---|
| `contact_graspnet/` (code and checkpoint) | [NVIDIA Source Code License](contact_graspnet/License.pdf): **non-commercial** research and evaluation use only |
| `ws_fanuc/src/fanuc_driver/` | Apache-2.0 |
| Ultralytics / FastSAM weights | AGPL-3.0 (Ultralytics) |
| Gemma 4 weights | License on the model card (downloaded by `setup.py`, not redistributed) |
| llama.cpp | MIT |

Because of the Contact-GraspNet license, **Gungnir as a whole may be used for non-commercial research and education
only**.
