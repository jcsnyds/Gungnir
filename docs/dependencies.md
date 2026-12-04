# Dependencies — Gungnir

Snapshot of the runtime dependencies of the Gungnir system, for every
environment/role that runs part of the pipeline. Produced in Phase S1 of the
refactor (see `refactor.md`).

Scope: what the system *needs to run*, not what was installed on any one
machine. For install failures actually observed on this machine, see
`docs/install_failures.md`.

How to use this file:
- When you touch a dependency (add/remove/change a package or module), update
  this file in the same change.
- "Verified on this machine" means the check actually ran here (see the
  verification note under each section). Anything marked **not verified** was
  derived by reading the code, not by running it.

AI use: written with assistance from pi (coding agent) in December 2026 during
Phase S1 of the refactor. Contents not yet reviewed or tested by the author.

---

## 0. How dependencies are declared

Gungnir declares dependencies in three different channels; do not confuse them:

| Channel | File | Covers |
|---|---|---|
| ROS 2 packages | `ws_fanuc/src/gungnir/package.xml` (`<exec_depend>`) | ROS 2 packages that the scripts, launch files, configs or FANUC stack need |
| Python packages | `requirements.txt` (+ `constraints.txt`), installed by the project env setup | Python modules (NumPy, OpenCV, torch, TensorFlow, Flask, ...) |
| Native / system | OS-level install plus `IntelRealsense_Driver` | RealSense L515 native wrapper, system Python/ROS |

The FANUC stack itself (`fanuc_msgs`, `fanuc_hardware_interface`,
`fanuc_controllers`, `rmi_msgs`, `fanuc_libs`, `fanuc_forward_command`,
`fanuc_moveit_config`) is **built from source** from `ws_fanuc/src/fanuc_driver/`
and is not installed via apt/pip. It is therefore not a "black-box dependency";
see the FANUC section below.

## 1. Environments and roles

The pipeline spans three distinct machines/roles. A given component is only
required to run in the environment that owns it.

| Role | Runs | Needs (ROS / Python / native) |
|---|---|---|
| **Vision / Detection / UI client** | `Gungnir_Client_ROS2.py` (Flask UI, FastSAM, camera subscriber, LLM cropping client), `LLM.py`, the launch files | ROS 2 Humble + Python env (torch, ultralytics, Flask, OpenCV, NumPy, Pillow, openai, PyYAML) |
| **Grasp-inference server (GPU)** | `ContactGraspnet_Server.py` + the `contact_graspnet` inference runner | Python env (TensorFlow GPU build, NumPy, opencv, trimesh, torch NOT required), no ROS |
| **Robot / hardware side** | `l515_node.py` + `l515_ros.py` (camera), `Cartesian_Path_Planner.py`, `gripper_node.py`, FANUC stack | ROS 2 Humble + MoveIt 2 + FANUC stack + RealSense SDK (real camera) or sim camera |

Notes:
- The client (UI/FastSAM/camera) **does not** import TensorFlow and never needs
  the GPU server's TensorFlow build.
- The server **does not** import ROS.
- The LLM cropping step talks to a Gemma 4 `llama-server` over HTTP (`$LLM_URL`)
  — the URL points at a server elsewhere, not at this file.

---

## 2. ROS 2 packages (declared in `ws_fanuc/src/gungnir/package.xml`)

Verification: `grep -rhoE '^(import|from) [a-zA-Z_0-9]+' ws_fanuc/src/gungnir --exclude-dir=legacy --exclude-dir=__pycache__`, `importlib` lookups in `launch/*.py`, and the yaml/xacro files. FANUC package internals were read directly.

### Core runtime — used by the Gungnir package

| Package | In package.xml | Where used | What it provides |
|---|---|---|---|
| `rclpy` | yes | all Gungnir ROS scripts; `launch/*.py` | ROS 2 Python client library |
| `rcl_interfaces` | **no** | `robot_info.py` (`GetParameters`) | ROS 2 parameter service |
| `builtin_interfaces` | **no** | `view_pose.py` (`Duration`) | ROS 2 time/duration builtins |
| `launch` / `launch_ros` | **no** | `launch/gungnir.launch.py`, `launch/gungnir.full.launch.py` | Launch files (`Node`, `DeclareLaunchArgument`, ...) |
| `ament_index_python` | **no** | `launch/gungnir.launch.py`, `launch/gungnir.full.launch.py` (`get_package_share_directory`) | Locate the installed package at launch time |
| `xacro` | yes | `execute_process`/`generate_description` in the launch files | Robot model description (`gungnir_backends.xacro`, `gungnir.urdf.xacro`) |
| `tf2_ros` | yes | `Cartesian_Path_Planner.py` (`Buffer`, `TransformListener`) | Transform buffers/listeners |
| `geometry_msgs` | yes | `Cartesian_Path_Planner.py` (`Pose`), `view_pose.py` (`PoseStamped`) | Pose poses (waypoints, grasp pose, FK/IK targets) |
| `sensor_msgs` | yes | `l515_node.py`, `l515_ros.py`, `sim_camera_adapter.py`, `camera_viz.py`, `Gungnir_Client_ROS2.py` | `Image`, `CameraInfo`, `PointCloud2` (camera messages) |
| `moveit_msgs` | yes | `Cartesian_Path_Planner.py` (`GetCartesianPath`, `ExecuteTrajectory`, `MoveItErrorCodes`), `view_pose.py` (`GetPositionFK`, `GetPositionIK`) | MoveIt services / actions / result codes |
| `visualization_msgs` | yes | `world_markers.py` (`Marker`/`MarkerArray`) | RViz marker messages |
| `std_srvs` | yes | `gripper_node.py` (`Trigger` for /open and /close) | Empty request / bool response services |
| `std_msgs` | yes | `gripper_node.py` (`String` state topic) | Plain-text messages |
| `fanuc_msgs` | yes | `gripper_node.py`, `world_markers.py`, FANUC stack | FANUC IO types / services |
| `robot_state_publisher` | yes | launch files (`generate_description` chain) | Publishes robot TF tree |
| `rviz2` | yes | launch files (`rviz` optional node) | 3D visualization |
| `rviz_common` / `rviz_default_plugins` | yes | rviz2 runtime | RViz plugins and common machinery |
| `moveit_ros_move_group` | yes | launch files (`move_group`) | Path planning / execution service |
| `moveit_ros_visualization` | yes | launch files | RViz integration for MoveIt |
| `moveit_ros_control_interface` | yes | FANUC/moveit_controllers yaml | Arms MoveIt at the joint level |
| `cv_bridge` | **no** | `Gungnir_Client_ROS2.py` (`CvBridge`) | Converts ROS Image messages to NumPy arrays |
| `controller_manager` | yes | launch files | ROS 2 controller manager |
| `joint_state_broadcaster` | yes | `ros2_controllers_sim.yaml` / `gungnir_moveit_controllers.yaml` | Publishes joint state |
| `ros_gz_sim` | yes | launch files (Gazebo sim mode) | Gazebo simulation (`ros_gz_sim`) |
| `ros_gz_bridge` | yes | launch files | ROS↔Gazebo message bridge |
| `gz_ros2_control` | yes | launch files (Gazebo sim mode) | Gazebo control plugin |
| `moveit_configs_utils` | yes | `launch/gungnir.launch.py` (`MoveItConfigsBuilder`) | Build MoveIt config at launch time |

### FANUC stack (built from source in `ws_fanuc/src/fanuc_driver/` — not apt-installable)

| Package | Declared | Where used | What it provides |
|---|---|---|---|
| `fanuc_hardware_interface` | yes | launch files / backend | Hardware interface for FANUC joints |
| `fanuc_controllers` | yes | `gungnir_backends.xacro`, `ros2_controllers_sim.yaml` | FANUC controllers |
| `fanuc_msgs` | yes | `gripper_node.py`, `world_markers.py` | FANUC IO / service messages (`SetBoolIO`, `IOType`) |
| `fanuc_libs` | not declared in `package.xml` (transitive) | `fanuc_controllers` | FANUC internal libraries |
| `rmi_msgs` | not declared (transitive) | `fanuc_controllers` | RMI message types |
| `fanuc_forward_command` | not declared (transitive/unused) | FANUC stack | Forward-command channel |
| `fanuc_moveit_config` | not declared (transitive) | FANUC stack | MoveIt config for the FANUC arm |

Note: `fanuc_hardware_interface`, `fanuc_controllers`, and `fanuc_msgs` **are** declared
in `gungnir/package.xml`; the rest of the FANUC stack is transitive via `colcon
--packages-up-to` or direct FANUC build, not declared in `gungnir/package.xml`.

### Declared but unused (boilerplate) — not removed in S1

These are still in `package.xml`; they may be required for the MoveIt Setup
Assistant / warehouse workflows, but **nothing in the active code uses them**:

| Package | Why it is not used |
|---|---|
| `moveit_kinematics` | Not referenced by any code, launch file or config |
| `moveit_planners` | Not referenced (we use `move_group` as a service, not the planner APIs) |
| `moveit_simple_controller_manager` | Not referenced; the package uses `controller_manager` |
| `joint_state_publisher` | Not used; we use `joint_state_broadcaster` via `ros2_controllers_sim.yaml` |
| `joint_state_publisher_gui` | Not used (GUI-only) |
| `moveit_ros_warehouse` | Not referenced by code, launch files or configs |
| `moveit_setup_assistant` | Only referenced by the `.setup_assistant` metadata of the Setup Assistant workflow — not used at runtime |

Recommendation: drop these from `package.xml` in a follow-up S1-cleanup commit if
the Setup Assistant / warehouse workflows are not needed (they are out of scope
here). They are *not* dropped here because dropping a package.xml `<exec_depend>`
is a behavior-affecting change for the FANUC hardware path.

`warehouse_ros_mongo` was removed in S1 (it is not referenced anywhere; the
MongoDB backend is only needed for the warehouse path, which we do not use).

### Missing declarations (added 2026-12-04, after the initial S1 audit)

The following imports were previously undeclared in `package.xml`; they were
flagged by the S1 audit and added on the author's go-ahead:

| Package | Used by | Added |
|---|---|---|
| `cv_bridge` | `Gungnir_Client_ROS2.py` (`CvBridge`) | yes |
| `rcl_interfaces` | `robot_info.py` (`GetParameters`) | yes |
| `builtin_interfaces` | `view_pose.py` (`Duration`) | yes |
| `ament_index_python` | `launch/gungnir.launch.py`, `launch/gungnir.full.launch.py` | yes |
| `launch`, `launch_ros` | both launch files | yes |

Also removed in S1: the duplicate `tf2_ros` and `moveit_ros_move_group`
entries. `warehouse_ros_mongo` was removed (unused). All other boilerplate is
still declared but unused (see the unused-entries table above).

---

## 3. Python modules (pip / conda / the project `.venv`)

Declared in `requirements.txt` (+ `constraints.txt` for the NumPy range) and
installed by the project env setup. The conda sandbox env `gungnir` is **not**
the production environment; `setup.py` / the install path is.

| Module | Used by | Notes |
|---|---|---|
| (stdlib) | every script | `argparse`, `json`, `os`, `sys`, `time`, `math`, `threading`, `urllib`, `pathlib`, `xml`, `re`, `typing`, `signal`, `tempfile`, `subprocess`, `struct`, `socket`, `shutil`, `shlex`, `secrets`, `queue`, `io`, `http`, `hmac`, `logging`, `collections`, `base64`, `zlib`, `random`, `importlib`, `traceback`, `__future__` — part of system Python 3.10, not installed by the project env |
| `numpy` | everywhere (client, server, scripts) | **≤1.26 on x86-64 Linux** — `cv_bridge` is compiled against NumPy 1.x; `constraints.txt` enforces this. Above 2 only on Jetson (aarch64) / non-Linux platforms. |
| `opencv-python` (cv2) | `Gungnir_Client_ROS2.py` | JPEG encoding/decoding, drawing overlays |
| `torch` (+ `torchvision`) | `Gungnir_Client_ROS2.py` (`torch.cuda.is_available()`, `torch.argsort`), REPL for the client | GPU or CPU PyTorch; required by FastSAM (`ultralytics`) |
| `ultralytics` (FastSAM) | `Gungnir_Client_ROS2.py` (`from ultralytics import FastSAM`), lazy | Torch-based FastSAM segmentation; downloads `FastSAM-s.pt` weights |
| `flask` | `Gungnir_Client_ROS2.py` (web UI) | The client's web framework; the client is an `ExecuteProcess` (not a Node) so it can use its own interpreter |
| `openai` | `LLM.py` | Talks to the Gemma 4 `llama-server` over HTTP (OpenAI-compatible API) |
| `pillow` (PIL) | `LLM.py` | Image loading for the LLM cropping pipeline |
| `pyyaml` (PyYAML) | `make_rviz_config.py`, `camera_snapshot.py`, `make_world.py`, `view_pose.py` | YAML config / viewport loading |
| `huggingface_hub` | `start_llm_server.py` | Downloads the Gemma 4 model from Hugging Face |
| `scipy` | not currently used by any active script (listed in requirements.txt) | Declared for the contact_graspnet inference runner |
| `pandas` | same | Listed in requirements.txt; used by the runner or not |
| `matplotlib` | same | Listed in requirements.txt |
| `pyevtk` | same | Listed; used by `contact_graspnet` runner |
| `timm` | same; also used transitively by `ultralytics` | |
| `trimesh` | `contact_graspnet` runner / grasp wireframe | 3D mesh building |
| `pyrender` | `contact_graspnet` runner | 3D rendering |
| `plotly` | `contact_graspnet` runner / client UI | Plot traces |
| `tensorflow` (+ `tensorflow[and-cuda]` on x86-64 Linux) | `ContactGraspnet_Server.py` (lazy import) | x86-64 Linux: official CUDA build. Windows/macOS: CPU build. Jetson: community GPU wheel (`tensorflow-jetson-jp7`). |
| `opencv-python` (cv2) | server runner (via `contact_graspnet`) | Depth/RGB loading |

### Local modules (in-repo, not pip-installable)

| Module | Where | Used by |
|---|---|---|
| `l515_ros` | `scripts/l515_ros.py` | `l515_node.py`, `camera_snapshot.py`, `depth_noise_report.py` |
| `scene_geometry` | `scene_geometry.py` | `make_world.py`, `view_pose.py` |
| `robot_info` | `robot_info.py` | `view_pose.py`, `camera_viz.py` (model constants) |
| `view_pose` | `view_pose.py` | operational script (home pose + grasp check) |
| `world_markers` | `scripts/world_markers.py` | operational script (one-shot marker stream) |
| `go_to_joints` | `go_to_joints.py` | operational script (joint move) |

### Python modules imported but historically missing from `requirements.txt` (added 2026-12-04)

These imports were seen in the active code but not listed in `requirements.txt`
(they were only provided transitively via the ultralytics chain). They were
flagged by the S1 audit and added on the author's go-ahead:

| Module | Used by | Added |
|---|---|---|
| `pillow` (PIL) | `LLM.py` (`Image.fromarray`, `Image.open`) | yes |
| `pyyaml` (PyYAML) | `make_rviz_config.py`, `camera_snapshot.py`, `make_world.py`, `view_pose.py` | yes |

Everything else imported in active code was already declared in `requirements.txt`
before the audit: `numpy`, `opencv-python`, `torch`, `ultralytics`, `flask`, `openai`,
`huggingface_hub`, `scipy`, `pandas`, `matplotlib`, `pyevtk`, `timm`, `trimesh`,
`pyrender`, `plotly`, `tensorflow`. (Note: `scipy`/`pandas`/`matplotlib`/`pyevtk`
are not used by any *active* script — they are listed for the `contact_graspnet`
runner and are flagged as unused-in-repo above.)

---

## 4. Native libraries and system tools

| Library / tool | Where required | Used by | Notes |
|---|---|---|---|
| **RealSense SDK** (`IntelRealsense_Driver`) | robot/vision side (real camera only) | `l515_node.py` + `l515_ros.py` (through the `IntelRealsense_Driver` native wrapper) | Native library + build; **not** pip-installable. Not needed for `mode:=sim`. |
| **system Python 3.10 + ROS 2 Humble** | client + robot side | all ROS scripts / launch files | `PYTHONPATH`/`PATH` must point at the ROS 2 install; the launch files choose the client interpreter explicitly (`.venv/bin/python`) |
| **`ros2` / `colcon`** | client + robot side | building and launching | colcon is the build tool (`ws_fanuc/`) |
| **Gazebo (`gz sim`)** | sim mode (`mode:=sim`) | `ros_gz_sim`, `ros_gz_bridge`, `gz_ros2_control` | Optional — sim only |
| **FANUC stack** | robot side | `fanuc_hardware_interface`, `fanuc_controllers` | Built from `ws_fanuc/src/fanuc_driver/`; the `fanuc_libs` subpackage may need an external FANUC driver |
| **GStreamer / OpenGL / GLFW** | RViz / pyrender | `rviz2`, `pyrender` | System packages; not tracked here |

Native libraries that are **not** Linux-packageable here (and are not verified
on this machine): the Intel RealSense SDK and the FANUC driver. They are handled
by `IntelRealsense_Driver/setup.py` and the FANUC-specific build steps.

---

## 5. Summary of what each environment must have

### Client (UI + FastSAM + camera + LLM cropping)

- ROS 2 Humble (`rclpy`, `sensor_msgs`, `geometry_msgs`, `moveit_msgs`, `tf2_ros`, `xacro` — indirectly via `launch`)
- `rclpy`, `launch`, `launch_ros`, `ament_index_python` for the launch files
- Python env (the `.venv` / conda env): `numpy`, `opencv-python`, `torch` (+ torchvision), `ultralytics` (FastSAM), `flask`, `openai`, `pillow`, `pyyaml`, `huggingface_hub`
- RealSense SDK **if** using the real L515 camera (otherwise sim camera)
- No TensorFlow, no MoveIt-side packages

### GPU server (grasp inference)

- Python env: `numpy`, `tensorflow` (+ `tensorflow[and-cuda]` on x86-64 Linux), `opencv-python` (via `contact_graspnet`), `trimesh`, `pyrender`, `plotly`, `scipy`, `pandas`, `matplotlib`, `pyevtk`, `timm`, `torch` (not required by the active `ContactGraspnet_Server.py`, but declared in `requirements.txt`)
- No ROS, no `rclpy`, no `sensor_msgs`
- HTTP-only interface (`http.server`); no launch files

### Robot / hardware side (planner, gripper, real camera)

- ROS 2 Humble + MoveIt 2 (`moveit_ros_move_group`, `moveit_ros_visualization`, `moveit_configs_utils`, `moveit_ros_control_interface`, `robot_state_publisher`, `controller_manager`, `joint_state_broadcaster`, `rviz2`, `xacro`)
- FANUC stack (`fanuc_hardware_interface`, `fanuc_controllers`, `fanuc_msgs`, `rmi_msgs`, `fanuc_libs`)
- `sensor_msgs`, `geometry_msgs`, `moveit_msgs`, `tf2_ros`, `visualization_msgs`, `std_srvs`, `std_msgs`
- RealSense SDK for the real camera (or sim camera via `sim_camera_adapter.py`)
- No TensorFlow, no FastSAM, no Flask UI (all client-side)

---

## 6. How to keep this file in sync

1. If you add a `<exec_depend>` to `package.xml` (or to the FANUC stack), add a
   row to section 2 with the same package name and what it is used for.
2. If you add a Python import to any active script, add a row to section 3
   (or mark it as "provided transitively").
3. If you add a native dependency (e.g. a new RealSense wrapper, a new ROS
   system service), add a row to section 4.
4. Run the package-manifest check after editing `package.xml`:
   `python -c "from catkin_pkg.package import parse_package; p = parse_package('ws_fanuc/src/gungnir/package.xml'); print(p.name, 'OK')"`
