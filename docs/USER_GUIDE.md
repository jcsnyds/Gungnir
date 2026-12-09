<!--
AI use statement (for this move only): Claude (Anthropic; Claude Opus 5.5 via claude.ai), December 2026, moved the
previous README.md here unchanged as the full user guide when the new rubric-based README.md was written. Claude
added only this comment and the note below, and replaced the top image (an October capture whose grasp lines
were drawn incorrectly) with a current pick-by-name figure.
The file's own AI Use Statement section at the bottom still describes how the rest of it was written.
-->

# Gungnir: Full User Guide

> This is the complete operating manual (every option, launch argument, interface and troubleshooting entry).
> It was the project README until December 2026. For the project overview, results and quick start, see the
> [main README](../README.md).

#### In Norse mythology, Gungnir (/ˈɡʌŋ.nɪər/, "the rocker, the swaying one") is the spear of the god Odin. It is known for always hitting the target of the attacker regardless of the attacker's skill.

Gungnir lets a 6-DOF FANUC CRX robot arm pick up objects it has never seen before, with no 3D models and no
hand-taught positions.

1. **See.** An Intel RealSense L515 depth camera on the robot's wrist takes a colour image and a depth image.
2. **Find objects.** The client computer splits the image into separate objects with FastSAM.
3. **Predict grasps.** A GPU computer (a Jetson Orin Nano, or a Linux / WSL2 PC with an NVIDIA GPU) runs [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet),
   a neural network that turns the depth data into hundreds of possible grasps, each with a quality score.
4. **Approve.** A web page shows every grasp and highlights the best one, with the tool's position and the joint
   angles the robot would use. Nothing moves until a person clicks **Approve & move robot**.
5. **Pick.** The pneumatic gripper opens, MoveIt drives it to a point 5 cm in front of the grasp and then straight
   in, the gripper closes, and the robot backs straight out 5 cm with the object.

The end goal is to say which object to pick up (for example "the red can") and have the system find it, choose
how to grab it, and lift it with the physical pneumatic gripper. Picking by name is not finished yet, and the
gripper has not yet been tested on the real robot; see [Project status](#project-status).

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 260}, "themeVariables": {"fontSize": "16px", "lineColor": "#64748b", "edgeLabelBackground": "#ffffff", "primaryTextColor": "#0f172a"}}}%%
flowchart LR
    CAM["📷 <b>1. See</b><br/>L515 depth camera<br/>on the robot wrist"]
    CLIENT["💻 <b>2. Find objects</b><br/>Client computer<br/>(FastSAM)"]
    GPU["🧠 <b>3. Predict grasps</b><br/>GPU computer<br/>(Contact-GraspNet)"]
    YOU["👤 <b>4. Approve</b><br/>You check the<br/>best grasp"]
    ROBOT["🦾 <b>5. Pick</b><br/>FANUC CRX + gripper<br/>(MoveIt)"]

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

![Pick by name: the LLM crop and the best grasp on the blue sphere in simulation and on the red tape measure on a real workbench](media/pick_by_name.jpg)

*Predicted grasps after picking by name, in simulation and on a real L515 capture. Magenta = the best grasp (the one
offered to the robot), gold = top 10 %, green = top 30 %, grey = the rest; cyan = the region the LLM chose.*

## Contents

**Getting started**
1. [Requirements](#requirements)
2. [Install](#install)
3. [Start the server (GPU computer)](#start-the-server-gpu-computer)
4. [Start the client (client computer)](#start-the-client-client-computer)
5. [Pick something up](#pick-something-up)
6. [Run modes: simulation, mock robot, real robot](#run-modes)
7. [Gripper setup](#gripper-setup)
8. [Troubleshooting](#troubleshooting)
9. [Safety](#safety)

**Technical details**

10. [System architecture](#system-architecture)
11. [Gripper geometry](#gripper-geometry)
12. [Options reference](#options-reference)
13. [Interfaces: HTTP protocol and ROS topics](#interfaces)
14. [Repository layout](#repository-layout)
15. [Project status](#project-status)
16. [Acknowledgements](#acknowledgements)
17. [AI Use Statement](#ai-use-statement)

---

# Getting Started

### Important Notes
- **Gungnir has two parts, the Contact-Graspnet Server and the Gungnir Client. Both run on Linux.**
  - A computer with an NVIDIA GPU runs the Contact-Graspnet Server: the Jetson Orin Nano, or a Linux / WSL2 PC.
  - A computer (with or without a GPU) runs the Gungnir Client.
  - **One PC can run both** if it has an NVIDIA GPU, see [Server on a PC](#server-on-a-pc-wsl2-or-linux).
- **Follow the setup instructions below on every computer you use.**

## Requirements

| | Server (GPU computer) | Client computer |
|---|---|---|
| Hardware | NVIDIA Jetson Orin Nano, **or** an x86-64 PC with an NVIDIA GPU (it can be the client PC itself) | x86-64 PC |
| Operating system | JetPack 7.2 on the Jetson; Ubuntu 22.04 or WSL2 on a PC | Ubuntu 22.04 (ROS 2 Humble). Windows works through WSL2, see [below](#client-on-windows-wsl2) |
| Connected to | the client (nothing extra when it is the client PC) | the server, the L515 (USB 3) and the robot controller (Ethernet) |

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
- On a PC with an NVIDIA GPU, `setup.py` also prepares the PC to run the server: it installs `tf-keras`, checks
  that TensorFlow sees the GPU, and checks the Contact-GraspNet operators (rebuilding them if needed). A PC without
  an NVIDIA GPU skips this step and is set up as a client only.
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

### Server on a PC (WSL2 or Linux)

A Linux or WSL2 PC with an NVIDIA GPU can run the server instead of the Jetson, including the same PC that runs the
client. This was tested on a laptop with an NVIDIA RTX A2000 (4 GB) under WSL2, in simulation.

1. **Driver.** On WSL2, install the NVIDIA driver in **Windows** only; never install a Linux GPU driver inside WSL.
   `nvidia-smi` in a WSL terminal must list the GPU.
2. **Setup.** Run `python setup.py` as in [Install](#install). On a PC with an NVIDIA GPU it ends with
   `Grasp-server checks passed`.
3. **Start the server** in its own terminal and wait for `[server] model ready`:

   ```bash
   cd ~/Gungnir
   source .venv/bin/activate
   python ContactGraspnet_Server.py --forward-passes 2    # 2 passes fit a 4 GB GPU; use the default 5 on 8 GB or more
   ```

4. **Start the client** as in [Start the client](#start-the-client-client-computer). When the server runs on the
   same PC, leave out `grasp_server:=`: the client then uses `127.0.0.1`. (The server prints WSL's internal
   `172.x.x.x` address; that works too, but `127.0.0.1` is simpler.)

How it works on a PC:

- **CUDA libraries.** `tensorflow[and-cuda]` installs CUDA 12 from pip. TensorFlow 2.21 cannot find one of them
  (`libcusolver`) by itself and then reports `Cannot dlopen some GPU libraries`. The server fixes this at start-up
  by adding pip's CUDA folders to `LD_LIBRARY_PATH`, so no `export` is needed.
- **Contact-GraspNet operators.** The three PointNet++ operators are compiled code. The repository has a Jetson build
  (`tf_*_so.so`) and an x86-64 build (`tf_*_so_x86_64.so`, TensorFlow 2.21, CUDA 12.9, for compute capability 8.6
  and newer), and each loader picks the one for its machine. If the x86-64 build does not work on your PC (an older
  GPU or a different TensorFlow version), `setup.py` rebuilds it with `compile_tf_ops.sh`. That needs the CUDA
  toolkit with the same CUDA version as TensorFlow (for example `cuda-toolkit-12-9`); `setup.py` prints the install
  commands if it is missing. On WSL install **only** the `cuda-toolkit-*` package.
- **GPU memory.** The server shares the GPU with the display, FastSAM and Gazebo. If it runs out of memory
  (`ResourceExhausted` or `OOM when allocating` in its log), lower `--forward-passes`.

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

### Optional: pick an object by name (LLM cropping)

Type the object into the web page's prompt box (for example "the red can"). At capture, Gemma 4 draws a box
around it and only that part of the image goes on to FastSAM and the grasp model. This uses a Gemma 4
`llama-server` on the client PC, which **`gungnir.full.launch.py` starts automatically** next to the client (its
log lines are marked `[llm_server]`). Loading the model takes 10–60 s; captures before that use the full frame.

- **Install once:** `setup.py` builds llama.cpp (10–30 minutes) and downloads Gemma 4 E2B (about 3 GB), unless it
  was run with `--skip-llm`. To do it by hand: `cd ~/Gungnir && source .venv/bin/activate && python
  start_llm_server.py --install-only`. The launch never builds or downloads; if something is missing it prints
  this command and the client captures the full frame.
- **Turn it off** with `launch_llm:=false`. It is also not started when `client_args` contains `--no-llm`, or when
  `$LLM_URL` points to another computer. A server that is already running on the port (for example one started by
  hand with `python start_llm_server.py`) is reused.
- **GPU or CPU is chosen automatically:** the model goes on the GPU only if enough memory is left after keeping
  2.5 GB free for the grasp server, FastSAM and Gazebo; otherwise it runs on the CPU (slower: expect tens of
  seconds per capture). Force one with `--device gpu` or `--device cpu`. A 4 GB GPU like the RTX A2000 ends up on
  the CPU.
- It listens on `http://localhost:8080` as model `gemma-4`, which are the client's defaults, so nothing else needs
  setting. For another address, `export LLM_URL=http://<host>:<port>` (and `LLM_MODEL=<name>`) before launching.
- Without the server, or with an empty prompt, captures simply use the full frame. The reason is saved in the
  run's `meta.json` (`crop.reason`).
- **Model and device** are chosen with environment variables before launching, for example
  `export GUNGNIR_LLM_MODEL=e4b` (the larger Gemma 4 E4B, about 5 GB; better boxes, slower) or
  `export GUNGNIR_LLM_DEVICE=cpu` (`auto`, `gpu` or `cpu`). Install E4B first with
  `python start_llm_server.py --install-only --model e4b`.

## Pick something up

1. Open **<http://localhost:8000>** in a browser on the client computer.
2. Wait until the server status at the top turns green (**ready**). The **step** pill next to it always says what
   the client is doing: LLM cropping, segmenting, grasp inference, drawing the results, waiting for your approval,
   each planning and robot-motion phase of a pick, gripper commands, or ready. A busy step blinks amber and counts
   its seconds; blue means it is waiting for you.
3. Click **Capture & Run**. After a few seconds the grasps appear on the image and in a 3D view. The best one is
   magenta, with a **Proposed robot move** panel below.
4. Check that the magenta grasp is on the object and that the gripper's path in is clear. About a second later the
   panel also shows, for the **approach point** and the **grasp** (final position):
   - where the tool will be: x, y, z (mm) and roll, pitch, yaw (°) of `tcp_frame` in the robot's `world` frame;
   - the robot's joint angles (°).

   These come from a dry run: the planner plans both moves without moving the robot (see
   [What the approval panel shows](#what-the-approval-panel-shows)). If the dry run fails, the panel says so in
   red: approving would most likely be refused, so capture again from another arm position.
5. Click **Approve & move robot** and confirm. The robot then picks the object:

   ```text
   open gripper ──► 5 cm in front of the grasp ──► grasp ──► close gripper ──► back out 5 cm
   ```

   Each step runs only if the one before it worked. If a step fails, the panel says where the robot and gripper
   were left (for example "the robot reached the grasp, but closing the gripper failed").
6. To open or close the gripper by hand (for example to release the object), use the **Open gripper** /
   **Close gripper** buttons in the **Gripper** panel. They are greyed out while a pick is running.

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
3. Check `robot_model:=` matches your arm (default `crx30ia`; a CRX-5iA needs `robot_model:=crx5ia`, see
   [Choosing the arm](#choosing-the-arm)).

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

### Choosing the arm

Gungnir uses a FANUC **CRX-30iA** by default. For a **CRX-5iA**, add `robot_model:=crx5ia` to any of the launch
commands above, in any mode:

```bash
ros2 launch gungnir gungnir.full.launch.py mode:=sim camera:=sim robot_model:=crx5ia grasp_server:=<gpu ip address>
```

- `robot_model:=` only accepts arms that are installed in the package (`config/robots/<model>_urdf_macro.xacro`
  plus `config/meshes/<model>/`). A typo is refused at launch with the list of valid names.
- Each arm can have its own MoveIt joint speed limits in `config/joint_limits_<model>.yaml` (the CRX-5iA's J1/J2
  are faster than the CRX-30iA's). Without that file, `config/joint_limits.yaml` (the CRX-30iA's) is used. The
  launch log prints which arm and which joint-limits file it loaded.
- To add another CRX model: run `python3 ws_fanuc/src/gungnir/scripts/adopt_robot.py <model>` and rebuild, then,
  with the workspace sourced, `python3 ws_fanuc/src/gungnir/scripts/make_joint_limits.py <model>` and rebuild
  again.

## Gripper setup

The gripper is a pneumatic parallel gripper. Its double-solenoid valve is wired to the **8-pin end-effector
connector** on the CRX arm and switched by two robot outputs:

| Output | Default | Does |
|---|---|---|
| close coil | `RO[1]` (`gripper_close_output:=1`) | air to the close side: jaws close |
| open coil | `RO[2]` (`gripper_open_output:=2`) | air to the open side: jaws open |

`gripper_node.py` switches them. It never turns both on at once: it always turns the other output off first. There
are no sensors on the gripper, so the node waits `gripper_actuation_time` (1 s) after switching and then reports
the state it commanded. It does not know whether an object is actually held. It never moves the jaws when it
starts.

The node runs in every mode, and only the thing answering it changes:

| Mode | Outputs are switched by |
|---|---|
| `sim`, `mock` | `sim_gripper_stub.py`: only logs the command (the simulated gripper does not move) |
| `real` | FANUC's `fanuc_gpio_controller`, which writes the outputs on the robot controller |

### Wiring: the 8-pin end-effector connector

The end-effector (EE) interface is an 8-pin M12 socket (Phoenix Contact 1424230). Pin layout, from FANUC's
connector drawing:

| Pin | Wire colour | Signal | Gungnir use |
|---|---|---|---|
| 1 | white | Analog input 1 / RS485+ | not used |
| 2 | brown | Analog input 2 / RS485− | not used |
| 3 | green | Digital input 2 | not used (free for a future "closed" sensor) |
| 4 | yellow | Digital input 1 | not used (free for a future "open" sensor) |
| 5 | grey | Power 1 (24 V / 12 V / off) | valve coil supply, if the outputs switch to ground (see below) |
| 6 | pink | Digital output 2 / Ground 2 / open | **open coil** (digital output 2) |
| 7 | blue | Digital output 1 / Power 2 (24 V / 12 V / off) / open | **close coil** (digital output 1) |
| 8 | red | Ground 1 | coil return, if the outputs supply +24 V (see below) |

- Pins 6 and 7 can be set to different functions on the controller. **Both must be set to digital output** in the
  controller's EE interface settings (see the CRX manual), otherwise the gripper cannot be switched.
- Coil wiring depends on the output type, which the CRX manual states:
  - outputs that **supply +24 V** when ON: each coil goes between its output pin (6 or 7) and Ground 1 (pin 8);
  - outputs that **switch to ground** when ON: each coil goes between Power 1 (pin 5, set to 24 V) and its output
    pin (6 or 7).
- Check that the valve coils' voltage matches the setting (usually 24 V) and that each coil's current is within
  the output's rating in the CRX manual.
- On the controller, digital outputs 1 and 2 normally appear as `RO[1]` and `RO[2]`, which are the defaults
  (`gripper_close_output:=1`, `gripper_open_output:=2`). Step 2 below confirms the numbers.

### Before the first real run

1. **Check the wiring** against the pin table above: pins 6 and 7 set to digital output, coils wired for the
   output type, coil voltage and current within the rating.
2. **Find which output does what.** With air connected, open the robot I/O screen on the teach pendant
   (I/O → Robot) and switch `RO[1]` and `RO[2]` by hand (one at a time, never both on). Note which one closes.
3. **Test in simulation.** Start `mode:=sim`, then in a second terminal:

   ```bash
   ros2 service call /gungnir_gripper/close std_srvs/srv/Trigger
   ros2 topic echo /gungnir_gripper/state
   ```

   The answer should be `success=True`, and the launch window should show the stub log `RO[2] = False`, then
   `RO[1] = True`.
4. **Launch on the real robot** with the output numbers from step 2 (swap them if the jaws went the other way):

   ```bash
   ros2 launch gungnir gungnir.full.launch.py mode:=real camera:=real robot_ip:=<robot ip> \
       grasp_server:=<gpu ip address> gripper_close_output:=1 gripper_open_output:=2
   ```

   Click **Open gripper** and **Close gripper** in the web page once each before the first pick.
5. **Tune the timing.** Set `gripper_actuation_time:=` a little longer than the jaws take to move. Add
   `gripper_pulse:=true` only if the valve should get a short pulse instead of a steady signal.

To run without the gripper (move only, as before), launch with `gripper:=false`.

### Gripper from the command line

```bash
ros2 run gungnir gripper_node.py open     # or close; prints the result, exit code 0 = success
ros2 service call /gungnir_gripper/open std_srvs/srv/Trigger
ros2 topic echo /gungnir_gripper/state    # unknown, opening, open, closing, closed or fault
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Server status never turns **ready** | Run `curl http://<server ip>:8765/health` on the client. If it fails, check the IP address, that both computers are on one subnet, and that no firewall blocks port 8765. |
| Server on a PC runs out of GPU memory (`ResourceExhausted`, `OOM when allocating`) | Restart it with `--forward-passes 2` (or 1). Closing other programs that use the GPU also helps. |
| Server on a PC: `tf_sampling_so_x86_64.so not found` (or grouping / interpolate) | The x86-64 operators are missing. Run `python setup.py` again, or `bash compile_tf_ops.sh` with the CUDA toolkit installed. See [Server on a PC](#server-on-a-pc-wsl2-or-linux). |
| Server on a PC: `TensorFlow sees no GPU` | Check that `nvidia-smi` works (on WSL2: update the Windows NVIDIA driver), then run `python setup.py` again and read its grasp-server checks. |
| Client log: `[crop] LLM.py could not be imported: No module named 'openai'` | Run `pip install openai` in the venv (or `python setup.py` again), then relaunch. |
| Captures are never cropped; `meta.json` says `llm error: APIConnectionError` | The Gemma 4 server is not running. Check the `[llm_server]` lines in the launch log: it may still be loading, or not be installed (`python start_llm_server.py --install-only`). |
| LLM crop takes very long or times out | It is running on the CPU. Use the smaller `--model e2b` (default), or raise `client_args:="--llm-timeout 240"`. |
| `setup.py` stops at `rosdep install` (e.g. `ros-humble-warehouse-ros-mongo`) | Known issue. Run `python3 setup.py --skip-rosdep`. |
| `package 'gungnir' not found` | Run `source ~/Gungnir/ws_fanuc/install/setup.bash` in this terminal. |
| Simulation: controller spawner failed, or every move fails with error `-4` | An old Gazebo is still running. Run `pkill -9 -f gazebo; ros2 daemon stop`, then launch again. |
| Arm jumps between two poses in RViz | Same cause and fix as the line above. |
| Capture button stays grey ("camera starting...") | No camera is running. Add `camera:=real` (or `camera:=sim` with `mode:=sim`). |
| Error about the L515 driver at launch | Add `l515_path:=<folder containing l515.py>`, or run `setup.py` again. |
| No L515 inside WSL | Run `usbipd attach --wsl --busid <BUSID>` again. |
| The planner refuses the move | The straight path to the grasp is not reachable. Capture from another arm position. |
| Approval panel: "The planner could not plan this move" (red) | The dry run found the same problem before anything moved. Capture from another arm position. |
| Approval panel: preview fails with `unrecognized arguments: --plan-only` | The client is using an older planner (e.g. `send_test_cmd.py`). Install the current `Cartesian_Path_Planner.py` next to the client, or pass `planner_script:=`. |
| Approval panel: joint angles but no TCP position table | TF has no `world` frame. The planner logs `TCP poses in 'world' not reported`; check that `robot_state_publisher` is running. The move itself is not affected. |
| `robot_model:=crx5ia` refused ("provided value 'crx5ia' is not valid. Valid options are: ...") | That arm is not installed in the package. Check that `config/robots/crx5ia_urdf_macro.xacro` exists, run `colcon build` again, or add the arm with `scripts/adopt_robot.py` (see [Choosing the arm](#choosing-the-arm)). |
| Launch stops with "gripper_close_output:= and gripper_open_output:= ..." | The gripper output numbers are not two different whole numbers of 1 or higher. Fix the `gripper_*` arguments (defaults: close `1`, open `2`). |
| Real robot misses the object by a constant offset | The camera position in the robot model does not match the real mount. See [Gripper geometry](#gripper-geometry). |
| Pick stops at "Opening the gripper" / "Gripper service ... not available" | `gripper_node.py` is not running. Check the launch log for it, and that you did not launch with `gripper:=false`. |
| Gripper answers "IO service /fanuc_gpio_controller/set_bool_io is not available" | In `mode:=real` the `fanuc_gpio_controller` spawner failed (see the launch log); in `sim`/`mock` `sim_gripper_stub.py` is not running. |
| Gripper answers "controller refused the write, error id …" | The controller rejected the output. Check the output type and numbers (`gripper_io_type`, `gripper_close_output`, `gripper_open_output`) on the teach pendant. |
| Jaws open when they should close | The two outputs are swapped. Swap `gripper_close_output:=` and `gripper_open_output:=`. |
| `gripper_node.py`: `/usr/bin/env: 'python3\r': No such file or directory` | The file has Windows line endings. Run `sed -i 's/\r$//' ws_fanuc/src/gungnir/scripts/gripper_node.py`. |

## Safety

- Test new scenes in simulation first.
- Keep the emergency stop within reach and people outside the robot's range.
- Start slow (`client_args:="--move-speed 0.05"`) and raise the speed gradually.
- Always check the grasp in the 3D view before approving. MoveIt does not know where the objects are.
- **The gripper is a pinch hazard.** The **Open gripper** / **Close gripper** buttons act immediately, without a
  confirmation dialog, and **Approve & move robot** closes the jaws at the end of the pick.
- Without sensors, the system cannot tell whether an object is held. Check before moving a gripped object further.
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

    subgraph GPU ["🧠 GPU computer: Jetson Orin Nano or a PC with an NVIDIA GPU"]
        SERVER["<b>ContactGraspnet_Server.py</b><br/>Contact-GraspNet model, port 8765"]
    end

    subgraph PC ["💻 Client computer: Ubuntu 22.04 + ROS 2 Humble"]
        CAMNODE["<b>Camera node</b><br/>l515_node.py (real) or<br/>sim_camera_adapter.py (sim)"]
        CLIENT["<b>Gungnir_Client_ROS2.py</b><br/>web page + FastSAM"]
        PLANNER["<b>Cartesian_Path_Planner.py</b><br/>straight-line moves"]
        GRIPNODE["<b>gripper_node.py</b><br/>opens / closes the gripper"]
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
    CLIENT -- "open / close" --> GRIPNODE
    GRIPNODE -- "RO outputs" --> CONTROL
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
    class PLANNER,GRIPNODE,MOVEIT,CONTROL motion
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
    participant Grip as Gripper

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
    Note over You,Robot: 👤 Approve
    Web->>You: Show grasps, best one in magenta
    Web->>Robot: Dry run (--plan-only): plan both moves, robot not moved
    Robot-->>Web: TCP poses (world) + joint angles
    Web->>You: Show poses and joint angles
    You->>Web: Click "Approve & move robot"
    end

    rect rgb(220, 252, 231)
    Note over Web,Grip: 🦾 Pick
    Web->>Grip: Open
    Web->>Robot: Target pose (x y z roll pitch yaw)
    Robot->>Robot: Move to 5 cm in front of the grasp
    Robot->>Robot: Move straight in to the grasp
    Robot-->>Web: Reached the grasp
    Web->>Grip: Close
    Web->>Robot: Back out 5 cm along the approach axis
    Robot-->>Web: Done (or the step that failed)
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
| Gripper node (`gripper_node.py`, unless `gripper:=false`) | ✅ | ✅ | ✅ |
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
| Opened/closed by | – | two robot outputs on the end-effector connector, `RO[1]` close and `RO[2]` open (`gripper_node.py` → `fanuc_gpio_controller`); no sensors |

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

The client wraps these two moves into a pick:

```text
gripper_node.py open ──► planner (approach + grasp) ──► gripper_node.py close ──► planner 0 0 -0.05 in tcp_frame
```

The last step is a relative move of the fingertip centre along its own −z axis: the gripper backs out the way it
came in instead of dragging the object sideways. `--retreat-distance` sets how far (0 = stay at the grasp).

### What the approval panel shows

As soon as a grasp is proposed, the client runs the planner once with `--plan-only`: it plans the approach move
and the grasp move exactly as an approved move would, from the robot's current position, but executes nothing.
The panel then shows two tables, each with a row for the **approach** point and one for the **grasp** (final
position):

| Table | Values | Source |
|---|---|---|
| TCP position and orientation | x, y, z (mm) and roll, pitch, yaw (°) of `tcp_frame` in `world` | the targets sent to MoveIt, converted to `world` with TF |
| Joint angles | J1–J6 (°) | the last point of each planned trajectory |

- Roll, pitch, yaw are rotations about the fixed x, y and z axes, the same convention as the target pose in the
  panel. A gripper pointing straight down has roll ≈ 180°. The approach row is the grasp row moved 5 cm back along
  the tool's z axis, with the same orientation.
- After approval the tables switch to the values of the real move ("Planned for this move by MoveIt"). The TCP
  poses stay the same. The grasp joint angles can differ slightly, because the final move is planned again from
  where the robot really stopped at the approach point.
- `world` is the root frame of the robot model (`gungnir_geometry.urdf.xacro`). It is not necessarily FANUC's
  WORLD frame on the teach pendant, whose origin can be at a different height. On the real robot, compare one pose
  and one set of joint angles with the pendant before relying on them.
- The robot must not move between **Capture & Run** and **Approve**, so the dry run plans from the same start
  position as the real move.
- To skip the dry run, add `client_args:="--no-joint-preview"`.

The planner reports these values in two machine-readable output lines (see [Planner output](#planner-output)).

### Limitations

- **Width:** grasps are predicted for objects up to 8 cm wide, even though the jaws open to 24.9 cm.
- **Collisions:** the model checks collisions for the smaller Panda hand. Gungnir's longer fingers can still hit the
  table or nearby objects, so check the 3D view before approving.
- **Objects are invisible to MoveIt:** they are not in MoveIt's planning scene, because a grasp needs contact.
- **No gripper sensors:** "closed" means the close command was sent, not that an object is held.
- **The simulated gripper does not move:** in sim and mock, `sim_gripper_stub.py` only logs gripper commands, so a
  simulated pick moves the arm but never carries the object.

## Options reference

### setup.py options

| Option | Use it when |
|---|---|
| `--skip-realsense` | the computer has no L515 (e.g. the Jetson) |
| `--skip-verify` | you want to skip the final checks |
| `--skip-tf-ops` | re-running on the Jetson after the CUDA operators are already built, or skipping the operator check and rebuild on a PC with an NVIDIA GPU |
| `--skip-ros-setup` | you install ROS 2 yourself |
| `--skip-ros-build` | you do not want to build `ws_fanuc` |
| `--skip-rosdep` | `rosdep install` fails on a package you do not need |
| `--clean-ros-build` | you want to rebuild `ws_fanuc` from scratch |
| `--force-ros-build` | you want to build `ws_fanuc` on an ARM64 computer anyway |
| `--skip-llm` | you do not want llama-server built and Gemma 4 downloaded for LLM cropping (x86-64 PCs) |

`setup.py` reuses an active environment, an existing `.venv/` or `venv/`, or creates `.venv/`. On Ubuntu 22.04 it
installs ROS 2 Humble (Jazzy on 24.04). On the Jetson it installs GPU builds of TensorFlow and PyTorch and compiles
Contact-GraspNet's CUDA operators, and skips the ROS 2 workspace. On an x86-64 PC with an NVIDIA GPU it installs
`tf-keras`, checks TensorFlow on the GPU and checks (and if needed rebuilds) the x86-64 operators, so the PC can also
run the server. On the client it runs `rosdep install` and `colcon build --symlink-install` in `ws_fanuc/`.

### Server options

| Option | Default | Meaning |
|---|---|---|
| `--port` | `8765` | TCP port. For another port, use `grasp_server:=<ip>:<port>` on the client |
| `--host` | `0.0.0.0` | address to listen on |
| `--token` | `$GUNGNIR_TOKEN` | password shared with the client. On the client run `export GUNGNIR_TOKEN=<token>` before launching |
| `--forward-passes` | `5` | more passes give more grasps but are slower and use more GPU memory; use `2` on a 4 GB GPU |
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
| `--retreat-distance` | `0.05` | metres to back out along the approach axis after closing the gripper (0 = stay) |
| `--no-gripper` | off | do not open or close the gripper: an approved move only moves to the grasp (set automatically by `gripper:=false`) |
| `--gripper-timeout` | `15` | seconds to wait for one open/close command |
| `--gripper-script` | `scripts/gripper_node.py` | the gripper command the client runs |
| `--approval-timeout` | `120` | seconds before a proposed move expires |
| `--no-joint-preview` | off | do not run the dry run, so no TCP poses or joint angles appear before approval |
| `--min-depth` / `--max-depth` | `0.1` / `9` | depth range in metres (sent to the model and used for the depth image) |
| `--move-eef` / `--move-group` | `tcp_frame` / `manipulator` | link to move / MoveIt planning group |
| `--move-frame` / `--move-fixed-frame` | `camera_depth_optical_frame` / `base_link` | frame of the grasps / frame fixed to the base |
| `--stream-fps` | `15` | live-view frame rate |
| `--swap-rb` | off | swap red and blue in the live view |
| `--output-dir` | `scripts/output/runs` | where captures are saved |
| `--llm-url` | `$LLM_URL` or `http://localhost:8080` | OpenAI-compatible `llama-server` base URL for object detection |
| `--llm-model` | `$LLM_MODEL` or `gemma-4` | model name sent to the server |
| `--llm-timeout` | `120.0` | seconds to wait for one LLM call |
| `--llm-pad` | `0.5` | grow the LLM's box by this fraction of its width/height on every side before cropping, so the model also sees the surroundings |
| `--llm-min-size` | `128` | minimum side of the crop region in pixels; smaller regions are enlarged around the object's centre |
| `--no-llm` | off | disable LLM-based cropping (capture the full frame; the prompt is still saved) |

A second results window is at `http://localhost:8000/?view=results`.

The prompt box names the object to pick (e.g. "the blue mug"). Before a capture, the client asks Gemma 4 (via `LLM.py`
and the `llama-server` started by `start_llm_server.py`) to draw a bounding box on the current frame, grows that box
(by `--llm-pad` on every side and to at least `--llm-min-size` pixels, kept inside the image), then crops the RGB/depth image to it,
shifts the camera matrix accordingly and sends only the cropped image to the segmentation stage. If the prompt is
empty, the server is unreachable, or no usable box comes back, the full frame is captured and the reason is recorded
in `meta.json` (`crop.applied`, `crop.reason`). Cropping is an optimization only — it never fails a capture. The
live stream is never cropped (per-frame LLM calls are too slow). The result views also show the original frame: after
a crop the overlay is drawn on the full image with the region sent to the model outlined in cyan, and the 3D view shows
the full depth map (the capture saves the original as `full.npz` next to `input.npz`). Only the capture path is cropped, and grasp poses
are always worked with the cropped camera frame.

### Launch arguments

| Argument | Default | Meaning |
|---|---|---|
| `mode` | `mock` | robot: `mock`, `sim` or `real` |
| `camera` | `auto` | camera: `auto`, `sim`, `real` or `none` |
| `grasp_server` | – | server address, `<ip>` or `<ip>:<port>` |
| `robot_ip` | `192.168.1.100` | robot controller address (real mode) |
| `robot_model` | `crx30ia` | FANUC CRX arm: `crx30ia` (CRX-30iA) or `crx5ia` (CRX-5iA); only installed arms are accepted, add others with `scripts/adopt_robot.py` (see [Choosing the arm](#choosing-the-arm)) |
| `launch_rviz` | `true` | start RViz |
| `launch_client` | `true` | start the web page |
| `launch_llm` | `auto` | start the Gemma 4 LLM server for prompt-box cropping (`auto`: when it is used on this PC; `true`, `false`) |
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
| `gripper` | `true` | start `gripper_node.py` (`false` = no gripper; the client then only moves) |
| `gripper_io_type` | `RO` | output type the valve is wired to: `RO` (end-effector connector) or `DO` |
| `gripper_close_output` | `1` | output number of the close coil |
| `gripper_open_output` | `2` | output number of the open coil (must differ from the close one) |
| `gripper_actuation_time` | `1.0` | seconds to wait after switching before reporting done |
| `gripper_pulse` | `false` | `true` = switch the output off again after the actuation time |

### Planner options

`Cartesian_Path_Planner.py` takes 0, 3 or 6 numbers (see [Moving the robot by hand](#moving-the-robot-by-hand)) and
these options:

| Option | Default | Meaning |
|---|---|---|
| `--frame` | `camera_depth_optical_frame` | frame the numbers are given in |
| `--eef` / `--group` | `tcp_frame` / `manipulator` | link to move / MoveIt planning group |
| `--speed` | `0.2` | velocity and acceleration scaling, 0 to 1 |
| `--max-joint-step` | `10` | refuse a path with a larger joint change (°) between two points |
| `--approach-distance` | `0` | 6-number targets: stop this many metres back along the target's z axis first |
| `--fixed-frame` | `base_link` | frame that does not move with the arm, used by `--approach-distance` |
| `--world-frame` | `world` | frame in which the TCP poses are reported |
| `--plan-only` | off | plan every move and print the TCP poses and joint angles, but do not move the robot |

Exit code `0` means the robot reached the target, or with `--plan-only`, that every move could be planned.

### Moving the robot by hand

With `move_group` running (any mode):

```bash
ros2 run gungnir Cartesian_Path_Planner.py                        # 1 cm along the camera's z axis
ros2 run gungnir Cartesian_Path_Planner.py 0.05 0 0               # 5 cm along x, same orientation
ros2 run gungnir Cartesian_Path_Planner.py x y z roll pitch yaw   # absolute pose (metres, radians)
ros2 run gungnir Cartesian_Path_Planner.py 0.05 0 0 --plan-only   # TCP pose and joint angles only, no motion
ros2 run gungnir gripper_node.py open                            # or close (needs the gripper node running)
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
| `/fanuc_gpio_controller/set_bool_io` | service (`fanuc_msgs/SetBoolIO`) | writes one robot output; used by the gripper node (stub in sim and mock) |
| `/gungnir_gripper/open`, `/gungnir_gripper/close` | service (`std_srvs/Trigger`) | open / close the gripper; `success` + `message` in the answer |
| `/gungnir_gripper/state` | `std_msgs/String` (latched) | `unknown`, `opening`, `open`, `closing`, `closed` or `fault` |

### Planner output

Besides its log, `Cartesian_Path_Planner.py` prints two kinds of machine-readable lines, which the client reads to
fill the approval panel. Each is a tag, a space and one JSON object on a single line:

| Line | When | JSON fields |
|---|---|---|
| `GUNGNIR_POSE {...}` | before planning, once per target | `stage`, `frame` (e.g. `world`), `xyz` (m), `rpy_deg` (roll, pitch, yaw in °), `quat` (x, y, z, w) |
| `GUNGNIR_JOINTS {...}` | after each move is planned | `stage`, `names` (joint names), `degrees` (joint angles at the end of the move) |

`stage` is `approach`, `grasp` or, for a single move without an approach point, `target`. In a real two-stage move
`grasp` joint angles are printed twice: first from the pre-check, then just before the final move runs; the last
line is the executed one. Each machine line follows a readable copy, e.g.
`[grasp] TCP in world: x 412.3 y -50.0 z 250.0 mm, roll 180.00 pitch 0.00 yaw 90.00 deg`.

## Repository layout

```text
Gungnir/
├── setup.py                     # installer for both computers
├── requirements.txt, constraints.txt
├── ContactGraspnet_Server.py    # GPU computer: grasp server
├── compile_tf_ops.sh            # builds the PointNet++ operators (tf_*_so_x86_64.so on a PC)
├── contact_graspnet/            # NVIDIA Contact-GraspNet (code + checkpoint + Jetson and x86-64 operator builds)
├── IntelRealsense_Driver/       # L515 driver (python/l515.py) and its installer
├── LLM.py                       # find objects by name with Gemma 4 (drives capture-time cropping)
├── start_llm_server.py          # builds and starts the Gemma 4 llama-server on the client PC
├── CAD/                         # gripper CAD files
├── Sample Images/, output/, results/   # example captures and results
├── Archive/                     # older versions from before ROS 2
└── ws_fanuc/src/
    ├── fanuc_driver/            # FANUC ROS 2 driver (Humble)
    └── gungnir/
        ├── launch/              # gungnir.launch.py, gungnir.full.launch.py
        ├── config/              # robot, gripper and camera model; MoveIt and controller settings
        │   ├── robots/, meshes/ # installed CRX arms (crx30ia, crx5ia)
        │   └── joint_limits*.yaml   # MoveIt joint speed limits, one file per arm
        ├── worlds/              # simulated table scene
        └── scripts/
            ├── Gungnir_Client_ROS2.py     # web page, FastSAM, grasp approval
            ├── Cartesian_Path_Planner.py  # straight-line robot moves
            ├── l515_node.py               # real camera → ROS topics
            ├── sim_camera_adapter.py      # simulated camera → same topics
            ├── gripper_node.py            # opens / closes the pneumatic gripper (all modes)
            ├── sim_gripper_stub.py        # fake gripper output for sim and mock
            ├── make_world.py              # makes a new random table scene
            ├── adopt_robot.py             # installs another CRX arm into the package
            ├── make_joint_limits.py       # writes an arm's joint_limits*.yaml
            └── ...                        # RViz and calibration helpers
```

## Project status

| Feature | Status |
|---|---|
| Live camera (real and simulated) in the browser | ✅ working |
| Finding objects (FastSAM) | ✅ working |
| Grasp prediction on the Jetson | ✅ working |
| Grasp prediction on a WSL2 PC (RTX A2000, `--forward-passes 2`) | ✅ working in simulation (set up by hand, Dec 2026) |
| `setup.py` preparing a PC with an NVIDIA GPU as the server | 🚧 implemented; tested with stand-ins only |
| Best grasp, approval, two-step approach move | ✅ working in simulation |
| TCP poses (`world`) and joint angles in the approval panel (dry run before approval) | 🚧 implemented; tested with stand-ins only, not yet in ROS 2 |
| Moving the real robot | 🚧 not yet verified |
| Choosing the arm: CRX-30iA (default) or CRX-5iA (`robot_model:=crx5ia`) | 🚧 implemented; not yet run in ROS 2 |
| Gripper: open → grasp → close → back out, plus Open/Close buttons | 🚧 implemented; tested with stand-ins only, not yet in ROS 2 or on the robot |
| Picking an object by name (prompt box, `LLM.py`, `start_llm_server.py`) | 🚧 Gemma 4 finds the object in simulation (CPU, ~12 s); padded crop and full-frame views not yet run |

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
| `ContactGraspnet_Server.py` | Written by Claude (Oct 2026), then converted from a pipe protocol to HTTP so it can run on a separate computer. Claude later updated the start-up message, and (Opus 5.5, Dec 2026) made it add pip's CUDA 12 folders to `LD_LIBRARY_PATH` so it runs on an x86-64 / WSL2 PC. | Yes, except the latest start-up message; the WSL2 change was tested in simulation on a WSL2 PC |
| `compile_tf_ops.sh` | Written by the author. Claude (Opus 5.5, Dec 2026) made it read the GPU architecture from `nvidia-smi`, name non-Jetson builds `tf_*_so_<machine>.so`, keep its temporary files out of the repository, put pip's CUDA folders on `LD_LIBRARY_PATH` for its test, and skip comment lines in its `Status::OK()` fix. | Yes, on a WSL2 PC (built and tested the x86-64 operators) |
| `contact_graspnet/pointnet2/tf_ops/*/tf_{sampling,grouping,interpolate}.py` | Third-party loaders. Claude (Opus 5.5, Dec 2026) changed only the line that loads the compiled operator, so each machine picks its own build (`tf_*_so_x86_64.so` on a PC, `tf_*_so.so` on the Jetson). | Yes, on a WSL2 PC; not yet re-tested on the Jetson |
| `Gungnir_Client_ROS2.py` | First written by Claude (Oct–Nov 2026). ChatGPT switched the camera input to ROS 2 topics. Claude added the best-grasp selection, the approval panel, the grasp-to-robot conversion, the approach move, the cleanup on exit, the gripper pick sequence with the Open/Close buttons, (Opus 5.5, Dec 2026) the dry-run preview with the TCP-pose and joint-angle tables, and (Opus 5.5, Dec 2026) the padded LLM crop region, full-frame result views after a crop, and the "step" pill. | Yes up to the ROS 2 camera change; approval, motion, gripper and preview features not yet |
| `gripper_node.py` | Written by Claude (Opus 5.5, Nov 2026) from the author's description of the gripper wiring (two outputs, no sensors). Claude tested it with stand-in ROS modules only. | Not yet |
| `Cartesian_Path_Planner.py` | ChatGPT helped write the MoveIt straight-line planner and the angle conversion. Claude added command-line options, comments, the rename from `send_test_cmd.py`, the two-step approach move, and (Opus 5.5, Dec 2026) the joint-angle and world-frame TCP-pose report with `--plan-only` and `--world-frame`. | Not yet, after the rename |
| `l515_node.py` | Generated by Claude (Nov 2026) to publish the real L515 on the same ROS 2 topics as the simulated camera, with a replay mode for saved captures. The exact model version was not recorded. | Yes, with the real L515 in mock mode |
| `gungnir.launch.py` | Written by the author (earlier AI help was not recorded). Claude made start-up safer, finds the L515 driver automatically, stops leftover Gazebo processes, added the CRX-5iA choice (`robot_model:=` limited to installed arms, per-arm joint limits; Opus 5.5, Nov 2026), and (Opus 5.5, Dec 2026) starts the gripper node with its `gripper_*` launch arguments. | Not yet |
| `gungnir.full.launch.py` | Written by Claude (Nov 2026). ChatGPT added a default client path; Claude then fixed how the client, its Python environment and the planner are found, passes `--no-gripper` when `gripper:=false`, and (Opus 5.5, Dec 2026) starts the LLM cropping server with `launch_llm`. | Yes, except the gripper and LLM-server changes |
| `setup.py` | Started by Claude as `install.py` (Jetson GPU setup). ChatGPT added the virtual-environment handling and ROS 2 installation. Claude added the ROS 2 workspace build, and (Opus 5.5, Dec 2026) the x86-64 GPU-server setup (`tf-keras`, GPU check, operator check and rebuild) and its checks in `verify()`. The Jetson TensorFlow operator build was not written by Claude. | Yes, except the workspace build and the x86-64 GPU-server setup |
| `make_joint_limits.py` | Written by the author. Claude (Opus 5.5, Nov 2026) changed only where it writes: `config/joint_limits_<model>.yaml` for any arm other than the default. | Not yet |
| `requirements.txt`, `constraints.txt` | Written by Claude (version limits and platform choices). Claude (Opus 5.5, Dec 2026) added `openai` and `huggingface_hub` for LLM cropping. | Yes, except the Dec 2026 additions |
| `start_llm_server.py` | Written by Claude (Opus 5.5, Dec 2026) from the author's requirements (Gemma 4 server on the client PC, GPU when there is room, otherwise CPU). Claude built the pinned llama.cpp release CPU-only in a container and tested the script's helpers there. | Not yet |
| `gungnir_geometry.urdf.xacro` | The camera mount position was calculated with Claude from the Onshape model, the L515 datasheet and the camera's factory calibration. | Yes, values verified |
| `gungnir_backends.xacro`, `package.xml`, `CMakeLists.txt` | Generated by the MoveIt Setup Assistant and edited by the author; Claude made small fixes (a missing mock interface, dependencies including `std_srvs`/`std_msgs` for the gripper node, installing the planner and the gripper node). | Not yet |
| `IntelRealsense_Driver/` | ChatGPT and other assistants investigated the Python compatibility problem, designed the native Windows and Linux backends, and wrote the wrapper, setup scripts and documentation. | Syntax checked by the AI; the camera has since worked on Linux (mock mode) |
| `Archive/` | `Gungnir_Client.py` was written by Claude; parts of `Odin.py` were suggested by Claude; for `L515.py`, Gemini provided the intrinsics code and Claude helped debug. | `Gungnir_Client.py` yes; others not recorded |
| `README.md` | Written with Claude (Nov 2026) from the code in this repository, including the diagrams and this summary. Claude (Opus 5.5) later added the gripper sections and the approval-panel / planner-output sections, and (Dec 2026) merged the `main` and `LLM-Box` versions of this file, restoring the markdown formatting and updating the diagrams for the gripper and dry-run steps, then added the CRX-5iA arm choice and the gripper launch checks. Claude checked the diagrams render but did not run the commands. Claude (Opus 5.5, Dec 2026) also added the server-on-a-PC (WSL2) instructions and the related table rows, from the steps the author completed on a WSL2 PC, and the LLM-cropping instructions (the server starts with the launch). | Not yet |

**All other files** in this repository (for example the simulation helpers in `ws_fanuc/src/gungnir/scripts/`, the tools in `ws_fanuc/src/gungnir/`, `LLM.py`, `Get_Sample_Image.py` and `move_to_pose.py`) were written without AI. The files in `legacy/` were generated by the MoveIt Setup Assistant.

Third-party code (`contact_graspnet/`, `ws_fanuc/src/fanuc_driver/`) is not covered by this statement, except for the
three edited loaders listed in the table and the AI-noted edits recorded at the top of `tf_sampling.cpp` and
`tf_grouping.cpp`.
