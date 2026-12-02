# Gungnir

#### In Norse mythology, Gungnir (/ˈɡʌŋ.nɪər/, "the rocker, the swaying one") is the spear of the god Odin. It is known for always hitting the target of the attacker regardless of the attacker's skill.

Gungnir lets a 6-DOF FANUC CRX robot arm pick up objects it has never seen before, with no 3D models and no
hand-taught positions.

1. **See.** An Intel RealSense L515 depth camera on the robot's wrist takes a colour image and a depth image.
2. **Find objects.** The client computer splits the image into separate objects with FastSAM.
3. **Predict grasps.** A GPU computer (Jetson Orin Nano) runs [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet),
   a neural network that turns the depth data into hundreds of possible grasps, each with a quality score.
4. **Approve.** A web page shows every grasp and highlights the best one. Nothing moves until a person clicks
   **Approve & move robot**.
5. **Move.** MoveIt drives the gripper to a point 5 cm in front of the grasp, then straight in.

The end goal is to say which object to pick up (for example "the red can") and have the system find it, choose
how to grab it, and lift it with the physical pneumatic gripper. Picking by name and closing the gripper are not
finished yet; see [Project status](#project-status).

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 260}, "themeVariables": {"fontSize": "16px", "lineColor": "#64748b", "edgeLabelBackground": "#ffffff", "primaryTextColor": "#0f172a"}}}%%
flowchart LR
    CAM["📷 <b>1. See</b><br/>L515 depth camera<br/>on the robot wrist"]
    CLIENT["💻 <b>2. Find objects</b><br/>Client computer<br/>(FastSAM)"]
    GPU["🧠 <b>3. Predict grasps</b><br/>GPU computer<br/>(Contact-GraspNet)"]
    YOU["👤 <b>4. Approve</b><br/>You check the<br/>best grasp"]
    ROBOT["🦾 <b>5. Move</b><br/>FANUC CRX<br/>(MoveIt)"]

    CAM -- "colour + depth" --> CLIENT
    CLIENT -- "image + depth" --> GPU
    GPU -- "grasps + scores" --> YOU
    YOU -- "approved grasp" --> ROBOT

    classDef camera fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
    classDef client fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
    classDef gpu fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#0f172a
    classDef person fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
    classDef robot fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#0f172a
    class CAM camera
    class CLIENT client
    class GPU gpu
    class YOU person
    class ROBOT robot
```

![Contact-GraspNet grasps on a real L515 capture](output/runs/20261023-114913/overlay.jpg)

*A real L515 capture with 144 predicted grasps. Gold = top 10 %, green = top 30 %, grey = the rest. In the live web
page the best grasp (the one offered to the robot) is magenta.*

## Contents

**Getting started**
1. [Requirements](#requirements)
2. [Install](#install)
3. [Start the server (GPU computer)](#start-the-server-gpu-computer)
4. [Start the client (client computer)](#start-the-client-client-computer)
5. [Pick something up](#pick-something-up)
6. [Run modes: simulation, mock robot, real robot](#run-modes)
7. [Troubleshooting](#troubleshooting)
8. [Safety](#safety)

**Technical details**

9. [System architecture](#system-architecture)
10. [Gripper geometry](#gripper-geometry)
11. [Options reference](#options-reference)
12. [Interfaces: HTTP protocol and ROS topics](#interfaces)
13. [Repository layout](#repository-layout)
14. [Project status](#project-status)
15. [Acknowledgements](#acknowledgements)
16. [AI Use Statement](#ai-use-statement)

---

# Getting Started

### Important Notes
- **This code is designed to run on two computers. Both must run Linux**
  - One computer with a GPU runs the Contact-Graspnet Server
  - The other computer (with or without a GPU) runs the Gungnir Client
- **Follow the setup instructions below on** ***Both*** **computers**.

## Requirements

| | Server (GPU computer) | Client computer |
|---|---|---|
| Hardware | NVIDIA Jetson Orin Nano | x86-64 PC |
| Operating system | JetPack 7.2 | Ubuntu 22.04 (ROS 2 Humble). Windows works through WSL2, see [below](#client-on-windows-wsl2) |
| Connected to | the client | the server, the L515 (USB 3) and the robot controller (Ethernet) |

The Contact-GraspNet checkpoint and the FastSAM weights are already in the repository. Nothing else to download.

## Install

### First clone this repository.

```
git clone https://github.com/jcsnyds/Gungnir.git
cd Gungnir
```

Clone into your home folder (`~/Gungnir`); that is where the launch files look first.

### Then run the setup script on both computers

`python setup.py`

Follow any prompts given to install the necessary packages and software. **This setup will likely take a long time**

- Use `python3` if `python` is not found. You will be asked for your `sudo` password.
- On the Jetson, which has no camera, run `python3 setup.py --skip-realsense`.
- The script installs ROS 2, creates a Python environment in `.venv/`, installs the L515 driver and Python
  packages, and builds the ROS 2 workspace `ws_fanuc/`. It detects which computer it is on and skips what is not
  needed there. All options: [setup.py options](#setuppy-options).

### Client on Windows (WSL2)

Only needed if the client runs inside WSL2 on Windows. Share the L515 with WSL using
[usbipd-win](https://github.com/dorssel/usbipd-win), from an **administrator** PowerShell:

```powershell
usbipd list                           # note the BUSID of the Intel RealSense L515
usbipd bind   --busid <BUSID>         # once
usbipd attach --wsl --busid <BUSID>   # after every replug or reboot
```

## Start the server (GPU computer)

The two computers must be able to reach each other. Either works:
- **Ethernet cable:** give both ends fixed addresses on one subnet, e.g. Jetson `192.168.137.2` and PC `192.168.137.1`.
- **Same Wi-Fi or LAN:** use the address the server prints.

### **On the Server computer**
- Connect the Server computer to the Client computer with an Ethernet cable. Then ssh into the Server and run the following command.

`python ContactGraspnet_Server.py`

This will output the Server's IP address to be used in the next step.

Activate the Python environment first, so the full sequence is:

```bash
ssh <user>@<server ip>
cd ~/Gungnir
source .venv/bin/activate
python ContactGraspnet_Server.py
```

Wait for this line (loading the model takes a while):

```text
[server] model ready
```

Leave this terminal open.

## Start the client (client computer)

### **On the Client computer**
- Plug in the Intel Realsense L515 to a USB port then run the following command using the IP Address found from the step above.

```
source /opt/ros/humble/setup.bash
source ~/Gungnir/ws_fanuc/install/setup.bash

ros2 launch gungnir gungnir.full.launch.py mode:=sim camera:=sim grasp_server:=<gpu ip address>
```

This command runs the **full simulation** (simulated robot and camera). It is the best first test. For the real
camera or real robot, change `mode:=` and `camera:=` as shown in [Run modes](#run-modes).

> **Tip:** add the two `source` lines to the end of `~/.bashrc` so every new terminal is ready.

## Pick something up

1. Open **<http://localhost:8000>** in a browser on the client computer.
2. Wait until the server status at the top turns green (**ready**).
3. Click **Capture & Run**. After a few seconds the grasps appear on the image and in a 3D view. The best one is
   magenta, with a **Proposed robot move** panel below.
4. Check that the magenta grasp is on the object and that the gripper's path in is clear.
5. Click **Approve & move robot** and confirm. The robot stops 5 cm short of the grasp, then moves straight in.

A proposal expires after 120 s, because the camera moves with the arm. Each capture is saved in
`ws_fanuc/src/gungnir/scripts/output/runs/<date-time>/`.

## Run modes

Two launch arguments choose the hardware: `mode:=` for the robot, `camera:=` for the camera.

| Mode | Robot | Camera | You need | Use it to |
|---|---|---|---|---|
| **Simulation** | `mode:=sim` (Gazebo) | `camera:=sim` | server only | test everything with no hardware |
| **Mock robot + real camera** | `mode:=mock` (robot without physics) | `camera:=real` | server + L515 | test grasps on real objects, nothing moves |
| **Real robot** | `mode:=real` (FANUC driver) | `camera:=real` | server + L515 + robot | pick up real objects |

### Simulation

```bash
ros2 launch gungnir gungnir.full.launch.py mode:=sim camera:=sim grasp_server:=<gpu ip address>
```

**Example:** RViz opens with the arm looking down at a table holding five objects (a can, a bottle, a box, a block
and a ball). In the browser, click **Capture & Run**, then **Approve & move robot**, and watch the arm move in RViz.

Optional extras:

| Add | Effect |
|---|---|
| `gazebo_gui:=true` | also open the Gazebo window (slow) |
| `depth_noise:=false` | perfect depth images instead of realistic noise |
| `client_delay:=20` | wait 20 s for Gazebo before starting the web page |

New random table: `python3 ws_fanuc/src/gungnir/scripts/make_world.py --seed 7`, then launch again.

<!-- TODO: add a screenshot of the simulation -->

### Mock robot + real camera

```bash
ros2 launch gungnir gungnir.full.launch.py mode:=mock camera:=real grasp_server:=<gpu ip address>
```

Always add `camera:=real`. `mode:=mock` starts without a camera by default, and the Capture button stays grey.

**Example:** point the L515 at objects 0.3–1 m away and click **Capture & Run**. The result looks like the picture
at the top of this page. Approving moves only the robot in RViz.

Optional extras:

| Add | Effect |
|---|---|
| `camera_swap_rb:=true` | fix swapped colours (blue faces, orange sky) |
| `l515_path:=<folder>` | use an L515 driver (`l515.py`) stored somewhere else |
| `fake_camera_dir:=<folder>` | replay a frame saved by `scripts/camera_snapshot.py` instead of using the camera |

### Real robot + real camera

> ⚠️ **This moves a real robot.** Test the same scene in simulation first and keep the emergency stop in reach.

Before the first run:
1. Set up the robot controller for ROS 2 (software options, network, RMI and stream motion) by following the
   [FANUC ROS 2 Driver documentation](https://fanuc-corporation.github.io/fanuc_driver_doc/humble/).
2. Connect the client computer to the controller and check `ping <robot ip>`.
3. Check `robot_model:=` matches your arm (default `crx30ia`).

```bash
ros2 launch gungnir gungnir.full.launch.py mode:=real camera:=real robot_ip:=<robot ip> grasp_server:=<gpu ip address>
```

**Example:** a first slow run that offers only good grasps:

```bash
ros2 launch gungnir gungnir.full.launch.py mode:=real camera:=real \
    robot_ip:=192.168.1.100 grasp_server:=192.168.137.2 \
    client_args:="--move-speed 0.05 --min-score 0.4"
```

Jog the robot so the camera looks at the objects from 0.3–1 m. Do not move the robot between **Capture & Run**
and **Approve**.

## Troubleshooting

| Problem | Fix |
|---|---|
| Server status never turns **ready** | Run `curl http://<server ip>:8765/health` on the client. If it fails, check the IP address, that both computers are on one subnet, and that no firewall blocks port 8765. |
| `setup.py` stops at `rosdep install` (e.g. `ros-humble-warehouse-ros-mongo`) | Known issue. Run `python3 setup.py --skip-rosdep`. |
| `package 'gungnir' not found` | Run `source ~/Gungnir/ws_fanuc/install/setup.bash` in this terminal. |
| Simulation: controller spawner failed, or every move fails with error `-4` | An old Gazebo is still running. Run `pkill -9 -f gazebo; ros2 daemon stop`, then launch again. |
| Arm jumps between two poses in RViz | Same cause and fix as the line above. |
| Capture button stays grey ("camera starting...") | No camera is running. Add `camera:=real` (or `camera:=sim` with `mode:=sim`). |
| Error about the L515 driver at launch | Add `l515_path:=<folder containing l515.py>`, or run `setup.py` again. |
| No L515 inside WSL | Run `usbipd attach --wsl --busid <BUSID>` again. |
| The planner refuses the move | The straight path to the grasp is not reachable. Capture from another arm position. |
| Real robot misses the object by a constant offset | The camera position in the robot model does not match the real mount. See [Gripper geometry](#gripper-geometry). |

## Safety

- Test new scenes in simulation first.
- Keep the emergency stop within reach and people outside the robot's range.
- Start slow (`client_args:="--move-speed 0.05"`) and raise the speed gradually.
- Always check the grasp in the 3D view before approving. MoveIt does not know where the objects are.
- The web page has no login. Never open it to an untrusted network; from another computer, use
  `ssh -L 8000:localhost:8000 <user>@<client computer>`.
- On a shared network, protect the server with a token (see [Server options](#server-options)).

---

# Technical Details

## System architecture

### Division of Labor

- **GPU Enabled Computer (Server)**
  - Get an image, segmentation map, and depth map
  - Returns the best grasp locations
  - Communicates over HTTP to the Gungnir Client

- **Generic Computer (Client)**
  - Runs ROS to Communicate with hardware
  - Captures images from an Intel RealSense L515 depth camera
  - Performs segmentation on captured images
  - Sends data to the Contact-Graspnet Server
  - Chooses best path and performs trajectory planning to move to grasping location.

### What runs where

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 260}, "themeVariables": {"fontSize": "15px", "lineColor": "#64748b", "edgeLabelBackground": "#ffffff", "primaryTextColor": "#0f172a", "clusterBkg": "#f8fafc", "clusterBorder": "#94a3b8", "titleColor": "#0f172a"}}}%%
flowchart TB
    BROWSER(["👤 <b>Your browser</b><br/>http://localhost:8000"])

    subgraph GPU ["🧠 GPU computer: Jetson Orin Nano"]
        SERVER["<b>ContactGraspnet_Server.py</b><br/>Contact-GraspNet model, port 8765"]
    end

    subgraph PC ["💻 Client computer: Ubuntu 22.04 + ROS 2 Humble"]
        CAMNODE["<b>Camera node</b><br/>l515_node.py (real) or<br/>sim_camera_adapter.py (sim)"]
        CLIENT["<b>Gungnir_Client_ROS2.py</b><br/>web page + FastSAM"]
        PLANNER["<b>Cartesian_Path_Planner.py</b><br/>straight-line moves"]
        MOVEIT["<b>MoveIt</b><br/>motion planning"]
        CONTROL["<b>ros2_control</b><br/>mock, Gazebo or FANUC driver"]
    end

    subgraph CELL ["🦾 Robot cell"]
        L515["<b>Intel RealSense L515</b><br/>on the robot wrist"]
        ARM["<b>FANUC CRX</b><br/>+ pneumatic gripper"]
    end

    BROWSER <-- "click, view" --> CLIENT
    L515 -- "USB" --> CAMNODE
    CAMNODE -- "colour + depth" --> CLIENT
    CLIENT -- "image + depth" --> SERVER
    SERVER -- "grasps + scores" --> CLIENT
    CLIENT -- "approved pose" --> PLANNER
    PLANNER -- "path request" --> MOVEIT
    MOVEIT -- "joint trajectory" --> CONTROL
    CONTROL -- "Ethernet" --> ARM

    classDef camera fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
    classDef client fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
    classDef motion fill:#ffedd5,stroke:#ea580c,stroke-width:2px,color:#0f172a
    classDef gpu fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#0f172a
    classDef person fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
    classDef robot fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#0f172a
    class CAMNODE,L515 camera
    class CLIENT client
    class PLANNER,MOVEIT,CONTROL motion
    class SERVER gpu
    class BROWSER person
    class ARM robot
```

Colours: 🔵 camera · 🟢 client and web page · 🟠 motion · 🟣 grasp model · 🟡 you · 🔴 robot.

### One grasp, step by step

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "15px", "actorBkg": "#ffffff", "actorBorder": "#475569", "actorTextColor": "#0f172a", "actorLineColor": "#94a3b8", "signalColor": "#475569", "signalTextColor": "#0f172a", "labelBoxBkgColor": "#ffffff", "labelTextColor": "#0f172a", "noteBkgColor": "#fef9c3", "noteTextColor": "#0f172a", "sequenceNumberColor": "#ffffff"}}}%%
sequenceDiagram
    autonumber
    participant You as 👤 You
    participant Web as Web page (client)
    participant GPU as GPU server
    participant Robot as Planner + MoveIt + robot

    rect rgb(219, 234, 254)
    Note over You,Web: 📷 Capture
    You->>Web: Click "Capture & Run"
    Web->>Web: Freeze frame, find objects (FastSAM)
    end

    rect rgb(243, 232, 255)
    Note over Web,GPU: 🧠 Predict grasps
    Web->>GPU: Send image + depth
    GPU-->>Web: Return grasps + scores
    end

    rect rgb(254, 243, 199)
    Note over You,Web: 👤 Approve
    Web->>You: Show grasps, best one in magenta
    You->>Web: Click "Approve & move robot"
    end

    rect rgb(220, 252, 231)
    Note over Web,Robot: 🦾 Move
    Web->>Robot: Target pose (x y z roll pitch yaw)
    Robot->>Robot: Move to 5 cm in front of the grasp
    Robot->>Robot: Move straight in to the grasp
    Robot-->>Web: Done (or reason it failed)
    end
```

While this runs, the web page asks the server for its state once a second (`starting`, `ready` or `busy`).

### What each run mode starts

| Component | sim | mock | real |
|---|:---:|:---:|:---:|
| Gazebo simulator (no window unless `gazebo_gui:=true`) | ✅ | | |
| `ros2_control_node` with FANUC's controller config | | ✅ | ✅ |
| Joint state broadcaster + joint trajectory controller | ✅ | ✅ | ✅ |
| Gripper I/O (`fanuc_gpio_controller`) | stub | stub | ✅ |
| MoveIt + RViz | ✅ | ✅ | ✅ |
| Simulated camera (`sim_camera_adapter.py`) | ✅ | | |
| Real camera (`l515_node.py`) | | with `camera:=real` | ✅ |
| Point cloud for RViz (`camera_viz.py`) | ✅ | ✅ | ✅ |
| Web page (`gungnir.full.launch.py` only) | ✅ | ✅ | ✅ |

`camera:=auto` (the default) picks `sim` for sim, `real` for real, and **no camera** for mock.
`gungnir.launch.py` starts everything except the web page.

## Gripper geometry

Contact-GraspNet was trained with a **Franka Panda** hand, not Gungnir's gripper, so each predicted grasp is
converted before the robot uses it.

| | Contact-GraspNet (Panda hand) | Gungnir gripper |
|---|---|---|
| Type | electric parallel gripper | pneumatic parallel gripper (`CAD/`) |
| Maximum opening | 8 cm | 24.9 cm (at the fingertips) |
| Mount to fingertip centre | 10.34 cm | 30 cm |
| Size | – | 33 × 30 × 12 cm |
| Opened/closed by | – | robot controller digital output (`fanuc_gpio_controller`) |

### Frames

Both use the same axis convention, which keeps the conversion simple:
- **z** = approach direction (the way the fingers move toward the object)
- **x** = closing direction (the line between the two fingers)

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 260}, "themeVariables": {"fontSize": "15px", "lineColor": "#64748b", "edgeLabelBackground": "#ffffff", "primaryTextColor": "#0f172a"}}}%%
flowchart TD
    BASE["<b>base_link</b><br/>robot base"]
    TOOL0["<b>tool0</b><br/>robot flange<br/>x = tool axis"]
    GRIP["<b>gripper</b><br/>3D model of the gripper"]
    TCP["<b>tcp_frame</b><br/>centre between the fingertips<br/>z = approach<br/>x = closing"]
    CAM["<b>camera_depth_optical_frame</b><br/>L515 colour lens<br/>grasps arrive in this frame"]

    BASE -- "6 robot joints" --> TOOL0
    TOOL0 -- "bolted on" --> GRIP
    TOOL0 -- "30 cm along the tool axis" --> TCP
    TOOL0 -- "24.6 cm along the tool axis<br/>7.7 cm to the side" --> CAM

    classDef robot fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#0f172a
    classDef tool fill:#ffedd5,stroke:#ea580c,stroke-width:2px,color:#0f172a
    classDef camera fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
    class BASE,TOOL0 robot
    class GRIP,TCP tool
    class CAM camera
```

All values are in `ws_fanuc/src/gungnir/config/gungnir_geometry.urdf.xacro`. The camera position comes from the
Onshape model plus this camera's factory calibration. **If the camera is replaced or moved, re-measure it and
update `l515_mount_joint`, or every grasp will be offset.**

### From grasp to robot target

A Contact-GraspNet grasp is placed at the **base** of the Panda hand. Gungnir moves its **fingertip centre**
(`tcp_frame`). The client therefore shifts each grasp 10.34 cm forward along its approach axis
(`TCP_IN_GRASP` in `Gungnir_Client_ROS2.py`):

```text
target = grasp × TCP_IN_GRASP        TCP_IN_GRASP = translate 0.1034 m along z, no rotation
```

The target is sent to `Cartesian_Path_Planner.py` as `x y z roll pitch yaw`. The planner fixes it relative to the
robot base (the camera moves with the arm), then makes two straight moves:

```text
current pose ──► 5 cm in front of the grasp ──► grasp
```

Both moves are planned before anything moves, so an unreachable grasp is refused up front.

### Limitations

- **Width:** grasps are predicted for objects up to 8 cm wide, even though the jaws open to 24.9 cm.
- **Collisions:** the model checks collisions for the smaller Panda hand. Gungnir's longer fingers can still hit the
  table or nearby objects, so check the 3D view before approving.
- **Objects are invisible to MoveIt:** they are not in MoveIt's planning scene, because a grasp needs contact.
- **The gripper does not close yet:** in sim and mock, `sim_gripper_stub.py` only logs gripper commands.

## Options reference

### setup.py options

| Option | Use it when |
|---|---|
| `--skip-realsense` | the computer has no L515 (e.g. the Jetson) |
| `--skip-verify` | you want to skip the final checks |
| `--skip-tf-ops` | re-running on the Jetson after the CUDA operators are already built |
| `--skip-ros-setup` | you install ROS 2 yourself |
| `--skip-ros-build` | you do not want to build `ws_fanuc` |
| `--skip-rosdep` | `rosdep install` fails on a package you do not need |
| `--clean-ros-build` | you want to rebuild `ws_fanuc` from scratch |
| `--force-ros-build` | you want to build `ws_fanuc` on an ARM64 computer anyway |

`setup.py` reuses an active environment, an existing `.venv/` or `venv/`, or creates `.venv/`. On Ubuntu 22.04 it
installs ROS 2 Humble (Jazzy on 24.04). On the Jetson it installs GPU builds of TensorFlow and PyTorch and compiles
Contact-GraspNet's CUDA operators, and skips the ROS 2 workspace. On the client it runs `rosdep install` and
`colcon build --symlink-install` in `ws_fanuc/`.

### Server options

| Option | Default | Meaning |
|---|---|---|
| `--port` | `8765` | TCP port. For another port, use `grasp_server:=<ip>:<port>` on the client |
| `--host` | `0.0.0.0` | address to listen on |
| `--token` | `$GUNGNIR_TOKEN` | password shared with the client. On the client run `export GUNGNIR_TOKEN=<token>` before launching |
| `--forward-passes` | `5` | more passes give more grasps but are slower |
| `--ckpt-dir` | `contact_graspnet/checkpoints/scene_test_2048_bs3_hor_sigma_0025` | model checkpoint |
| `--no-launch-blocking` | off | do not set `CUDA_LAUNCH_BLOCKING=1` |

If the model fails, the server restarts itself in the same terminal and the client reconnects. Because it keeps
the same process ID, it also works as a `systemd` service.

### Client options

Pass these through the launch file, e.g. `client_args:="--min-score 0.3 --move-speed 0.1"`.

| Option | Default | Meaning |
|---|---|---|
| `--min-score` | `0.0` | do not offer grasps scoring below this |
| `--move-speed` | `0.2` | robot speed, 0 to 1 |
| `--approach-distance` | `0.05` | metres to stop in front of the grasp first (0 = straight in) |
| `--approval-timeout` | `120` | seconds before a proposed move expires |
| `--min-depth` / `--max-depth` | `0.1` / `9` | depth range in metres (sent to the model and used for the depth image) |
| `--move-eef` / `--move-group` | `tcp_frame` / `manipulator` | link to move / MoveIt planning group |
| `--move-frame` / `--move-fixed-frame` | `camera_depth_optical_frame` / `base_link` | frame of the grasps / frame fixed to the base |
| `--stream-fps` | `15` | live-view frame rate |
| `--swap-rb` | off | swap red and blue in the live view |
| `--output-dir` | `scripts/output/runs` | where captures are saved |
| `--llm-url` | `$LLM_URL` or `http://localhost:8080` | OpenAI-compatible `llama-server` base URL for object detection |
| `--llm-model` | `$LLM_MODEL` or `gemma-4` | model name sent to the server |
| `--llm-timeout` | `120.0` | seconds to wait for one LLM call |
| `--llm-min-size` | `64` | minimum crop box side in pixels; a smaller box falls back to the full frame |
| `--no-llm` | off | disable LLM-based cropping (capture the full frame; the prompt is still saved) |

A second results window is at `http://localhost:8000/?view=results`.

The prompt box names the object to pick (e.g. "the blue mug"). Before a capture, the client asks Gemma 4 (via `LLM.py`
and your `llama-server`) to draw a bounding box on the current frame, then crops the RGB/depth image to that box,
shifts the camera matrix accordingly and sends only the cropped image to the segmentation stage. If the prompt is
empty, the server is unreachable, or no usable box comes back, the full frame is captured and the reason is recorded
in `meta.json` (`crop.applied`, `crop.reason`). Cropping is an optimization only — it never fails a capture. The
live stream is never cropped (per-frame LLM calls are too slow). Only the capture path is cropped, and grasp poses
are always worked with the cropped camera frame.

### Launch arguments

| Argument | Default | Meaning |
|---|---|---|
| `mode` | `mock` | robot: `mock`, `sim` or `real` |
| `camera` | `auto` | camera: `auto`, `sim`, `real` or `none` |
| `grasp_server` | – | server address, `<ip>` or `<ip>:<port>` |
| `robot_ip` | `192.168.1.100` | robot controller address (real mode) |
| `robot_model` | `crx30ia` | CRX model; add others with `scripts/adopt_robot.py` |
| `launch_rviz` | `true` | start RViz |
| `launch_client` | `true` | start the web page |
| `client_args` | – | extra client options, see above |
| `client_port` | `8000` | web page port |
| `client_delay` | `0.0` | seconds to wait before starting the web page |
| `client_script`, `client_python` | auto | override the client script or its Python (`$GUNGNIR_CLIENT_SCRIPT`, `$GUNGNIR_PYTHON`) |
| `planner_script`, `move_frame` | auto | override the planner script or the grasp frame |
| `camera_viz` | `true` | publish the point cloud for RViz |
| `camera_rate` | `10.0` | real camera frame rate (Hz) |
| `camera_swap_rb` | `false` | swap red and blue on the real camera |
| `l515_path` | auto | folder containing `l515.py` |
| `fake_camera_dir` | – | replay a saved frame instead of the real camera |
| `show_world` | `auto` | show the simulated objects in RViz |
| `gazebo_gui` | `false` | open the Gazebo window |
| `depth_noise` | `true` | add realistic noise to the simulated camera |
| `clean_gazebo` | `true` | stop leftover Gazebo processes when starting (and when stopping, in sim) |

### Moving the robot by hand

With `move_group` running (any mode):

```bash
ros2 run gungnir Cartesian_Path_Planner.py                        # 1 cm along the camera's z axis
ros2 run gungnir Cartesian_Path_Planner.py 0.05 0 0               # 5 cm along x, same orientation
ros2 run gungnir Cartesian_Path_Planner.py x y z roll pitch yaw   # absolute pose (metres, radians)
```

## Interfaces

### HTTP protocol (client ↔ server)

Plain HTTP on port 8765. The client always asks; the server only answers.

| Request | Sends | Gets back |
|---|---|---|
| `GET /health` | – | JSON: `state` (`starting`, `ready`, `busy`), `message`, `boot_id`, `forward_passes`, last 20 log lines |
| `POST /infer` | `input.npz` (`depth`, `K`, `rgb`, `seg_map`) and headers `X-Z-Min`, `X-Z-Max` | `result.npz` (`grasps`, `scores`, `contact_pts`, `pc_full`, `pc_colors`, `gripper_points`, `gripper_segments`). Errors: `400` bad upload, `409` not ready, `500` model error (server restarts) |
| `POST /restart` | – | `200`, then the server reloads the model |

With a token, each request needs `Authorization: Bearer <token>` (otherwise `401`). Uploads containing pickled
Python objects are rejected for safety. Full details are at the top of `ContactGraspnet_Server.py`.

### ROS 2 topics and services

The real and simulated cameras publish the same topics, all in `camera_depth_optical_frame`:

| Name | Type | Purpose |
|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` (rgb8) | colour image |
| `/camera/depth/image_rect_raw` | `sensor_msgs/Image` (32FC1, metres, 0 = no data) | depth image |
| `/camera/color/camera_info`, `/camera/depth/camera_info` | `sensor_msgs/CameraInfo` | camera calibration |
| `/camera/depth/image_clean` | `sensor_msgs/Image` | sim only: depth without noise |
| `/camera/depth/color/points` | `sensor_msgs/PointCloud2` | point cloud for RViz |
| `/camera/depth/image_colorized` | `sensor_msgs/Image` | colour-coded depth for RViz |
| `/sim_world_markers` | `visualization_msgs/MarkerArray` | simulated objects for RViz |
| `/compute_cartesian_path` | service | planner asks MoveIt for a straight path |
| `/execute_trajectory` | action | planner tells MoveIt to run it |
| `/fanuc_gpio_controller/set_bool_io` | service | gripper output (stub in sim and mock) |

## Repository layout

```text
Gungnir/
├── setup.py                     # installer for both computers
├── requirements.txt, constraints.txt
├── ContactGraspnet_Server.py    # GPU computer: grasp server
├── contact_graspnet/            # NVIDIA Contact-GraspNet (code + checkpoint)
├── IntelRealsense_Driver/       # L515 driver (python/l515.py) and its installer
├── LLM.py                       # find objects by name with Gemma 4 (drives capture-time cropping)
├── CAD/                         # gripper CAD files
├── Sample Images/, output/, results/   # example captures and results
├── Archive/                     # older versions from before ROS 2
└── ws_fanuc/src/
    ├── fanuc_driver/            # FANUC ROS 2 driver (Humble)
    └── gungnir/
        ├── launch/              # gungnir.launch.py, gungnir.full.launch.py
        ├── config/              # robot, gripper and camera model; MoveIt and controller settings
        ├── worlds/              # simulated table scene
        └── scripts/
            ├── Gungnir_Client_ROS2.py     # web page, FastSAM, grasp approval
            ├── Cartesian_Path_Planner.py  # straight-line robot moves
            ├── l515_node.py               # real camera → ROS topics
            ├── sim_camera_adapter.py      # simulated camera → same topics
            ├── sim_gripper_stub.py        # fake gripper output for sim and mock
            ├── make_world.py              # makes a new random table scene
            └── ...                        # RViz and calibration helpers
```

## Project status

| Feature | Status |
|---|---|
| Live camera (real and simulated) in the browser | ✅ working |
| Finding objects (FastSAM) | ✅ working |
| Grasp prediction on the Jetson | ✅ working |
| Best grasp, approval, two-step approach move | ✅ working in simulation |
| Moving the real robot | 🚧 not yet verified |
| Closing the gripper after reaching the grasp | 🚧 not yet implemented |
| Picking an object by name (prompt box, `LLM.py`) | 🚧 implemented, not yet verified on hardware |

## Acknowledgements

- [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet) (NVIDIA): grasp prediction model and checkpoint.
- [FANUC ROS 2 Driver](https://github.com/FANUC-CORPORATION/fanuc_driver): robot driver and CRX models (Apache-2.0).
- [FastSAM](https://docs.ultralytics.com/models/fast-sam/) via Ultralytics: object segmentation.
- [MoveIt 2](https://moveit.ai/) and [ROS 2](https://docs.ros.org/en/humble/): motion planning and middleware.

## AI Use Statement

Generative AI was used throughout this project to write, debug and document code. The project author
(Ryan Poliquin) set the requirements, integrated the code and tested on the hardware. Each file records its own
AI use at the top; this section summarizes them.

**Tools used:** Claude (Anthropic; Claude Sonnet 5.5 and Claude Opus 5.5 via claude.ai), ChatGPT (OpenAI; including
GPT-6), and Gemini (Google).

| Part of the project | How AI was used | Tested by the author? |
|---|---|---|
| `ContactGraspnet_Server.py` | Written by Claude (Oct 2026), then converted from a pipe protocol to HTTP so it can run on a separate computer. Claude later updated the start-up message. | Yes, except the latest start-up message |
| `Gungnir_Client_ROS2.py` | First written by Claude (Oct–Nov 2026). ChatGPT switched the camera input to ROS 2 topics. Claude added the best-grasp selection, the approval panel, the grasp-to-robot conversion, the approach move and the cleanup on exit. | Yes up to the ROS 2 camera change; approval and motion features not yet |
| `Cartesian_Path_Planner.py` | ChatGPT helped write the MoveIt straight-line planner and the angle conversion. Claude added command-line options, comments, the rename from `send_test_cmd.py`, and the two-step approach move. | Not yet, after the rename and approach move |
| `l515_node.py` | Generated by Claude (Nov 2026) to publish the real L515 on the same ROS 2 topics as the simulated camera, with a replay mode for saved captures. The exact model version was not recorded. | Yes, with the real L515 in mock mode |
| `gungnir.launch.py` | Written by the author (earlier AI help was not recorded). Claude made start-up safer, finds the L515 driver automatically, and stops leftover Gazebo processes. | Not yet |
| `gungnir.full.launch.py` | Written by Claude (Nov 2026). ChatGPT added a default client path; Claude then fixed how the client, its Python environment and the planner are found. | Yes |
| `setup.py` | Started by Claude as `install.py` (Jetson GPU setup). ChatGPT added the virtual-environment handling and ROS 2 installation. Claude added the ROS 2 workspace build. The TensorFlow operator build was not written by Claude. | Yes, except the workspace build |
| `requirements.txt`, `constraints.txt` | Written by Claude (version limits and platform choices). | Yes |
| `gungnir_geometry.urdf.xacro` | The camera mount position was calculated with Claude from the Onshape model, the L515 datasheet and the camera's factory calibration. | Yes, values verified |
| `gungnir_backends.xacro`, `package.xml`, `CMakeLists.txt` | Generated by the MoveIt Setup Assistant and edited by the author; Claude made small fixes (a missing mock interface, two dependencies, installing the planner). | Not yet |
| `IntelRealsense_Driver/` | ChatGPT and other assistants investigated the Python compatibility problem, designed the native Windows and Linux backends, and wrote the wrapper, setup scripts and documentation. | Syntax checked by the AI; the camera has since worked on Linux (mock mode) |
| `Archive/` | `Gungnir_Client.py` was written by Claude; parts of `Odin.py` were suggested by Claude; for `L515.py`, Gemini provided the intrinsics code and Claude helped debug. | `Gungnir_Client.py` yes; others not recorded |
| `README.md` | Written with Claude (Nov 2026) from the code in this repository, including the diagrams and this summary. Claude checked the diagrams render but did not run the commands. | Not yet |

**All other files** in this repository (for example the simulation helpers in `ws_fanuc/src/gungnir/scripts/`, the tools in `ws_fanuc/src/gungnir/`, `LLM.py`, `Get_Sample_Image.py`, `move_to_pose.py` and `compile_tf_ops.sh`) were written without AI. The files in `legacy/` were generated by the MoveIt Setup Assistant.

Third-party code (`contact_graspnet/`, `ws_fanuc/src/fanuc_driver/`) is not covered by this statement.
