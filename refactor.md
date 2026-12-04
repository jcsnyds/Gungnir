# refactor.md — Gungnir install, runtime and maintainability refactor

Instructions for a coding agent. Read `AGENTS.md`, `README.md` and `TODO.md` first; this file does not override them.
Work on **one task ID at a time**, in the order given, unless the person assigns a specific one. Tick the box and add a
one-line note (date, what was verified, what was not) when a task is done.

Baseline: commit `da38b89` (2026-12-03, "finished LLM Cropping. System now fully functional").

**Priority order:**
1. **Phase S, the install** (top priority). Main target: **WSL2 (Ubuntu) on x86-64 with conda-style environments**.
2. Phase 0 (safety net).
3. Phase 1 (runtime).
4. Phase 2 (maintainability).

The goal of Phase S is that a fresh WSL2 machine reaches a working simulated pick with
`git clone` → `pixi install` → `pixi run build` → `pixi run doctor`, with no apt, no sudo, no system CUDA toolkit
and no compiler errors.

---

## 0. Ground rules

1. **No behaviour change unless the task says so.** Refactor tasks (Phase 2) must leave HTTP payloads, file formats in
   `output/runs/<id>/`, ROS topics, CLI options and launch arguments identical. If a task changes an interface, it
   says so explicitly and lists every consumer to update (pipeline dependency rule, `AGENTS.md` §5).
2. **Do not touch the known defects in `TODO.md`** ("Known pre-existing defects"): the `seg_map` → `segmap` key
   mismatch and `local_regions=False, filter_grasps=False` in the server. Leave them exactly as they are.
3. **Do not edit vendored code** (`contact_graspnet/`, `ws_fanuc/src/fanuc_driver/`) except where a task names the
   exact function. Mark every such edit with a `# GUNGNIR PATCH:` comment.
4. **Robot safety.** Any task tagged `[ROBOT]` changes what reaches move_group or the gripper. For those, implement
   and test in `mode:=sim` only, then **stop** and hand over to the person for mock-robot and real-robot testing.
   Never weaken: the human approval step, proposal expiry, the single-use approval, the joint-jump check
   (`--max-joint-step`), the "refuse incomplete path" behaviour, or the planner/gripper timeouts.
5. **No hardware here.** Without hardware you can check syntax, unit tests, stand-in or fake-server tests, and
   `mode:=sim` if ROS 2 + Gazebo are available. Never claim something was tested on hardware unless it was.
   In each task note, say what was run and what was not.
6. **AI-use notes.** The repo records AI provenance. Until task M8 is done, follow the existing convention and add a
   short note to the header of every file you change: which model, the date, what changed, how it was checked, and
   "not yet reviewed or tested by the author". After M8, add the entry to `PROVENANCE.md` instead.
7. Python 3.10 (Humble, client) and 3.12 (Jetson, server) must both work. Keep `from __future__ import annotations`.
8. Commit per task: `refactor(<ID>): <summary>`. Only commit or push when the person asks for it.
9. **Install rules (Phase S):**
   - Never mix package sources in one environment. Inside the pixi/conda environments, do not `pip install` anything
     with compiled code (numpy, opencv, torch, tensorflow, scipy) and do not source `/opt/ros/*/setup.bash`.
   - Keep the existing `setup.py` apt/venv path working until the person confirms the new install works on at least
     two machines (S11). The Jetson (aarch64, JetPack) keeps the current pip-wheel path; Phase S is x86-64 only.
   - Commit `pixi.lock` with every change to `pixi.toml`, and do not loosen a pin without saying why in the commit.
   - Nothing may need sudo, except steps on the Windows side (GPU driver, `usbipd`, `.wslconfig`), which are
     documented, never scripted.

---

## 1. Facts already established (do not re-derive)

| Fact | Where |
|---|---|
| `CameraFeed.__init__` loads `SegmentationModel()` into `self.seg_model`, which is **never used**. Only `seg_model` in `create_app()` is called (`/api/capture`). | `Gungnir_Client_ROS2.py` ~L499, ~L1375, ~L1816 |
| Every pick starts **5 separate Python/rclpy processes**: plan-only preview, gripper open, the approach+grasp planner run, gripper close, retreat planner. Each pays for rclpy init, service discovery and TF fill (`lookup_pose` waits up to 5 s). | `preview_joints`, `run_move`, `run_gripper`, `run_planner_lines` |
| The server sets `CUDA_LAUNCH_BLOCKING=1` by default; the code comment says "your pipeline currently needs it". Cause unknown. | `ContactGraspnet_Server.py` `bootstrap_env()` |
| The server writes the upload to a temp file, validates it, loads it again via the repo's loader, then writes `result.npz` and reads it back to send it. | `Handler._infer`, `GraspModel.infer` |
| `result.npz` contains `pc_full` + `pc_colors` (~4 MB at 640×480). `pc_full` is the **unregularised** cloud from `extract_point_clouds()`, i.e. the same as client-side `depth_to_points(depth, K, rgb, z_range)` on `input.npz`. | `GraspModel.infer`, client `depth_to_points` |
| No warm-up inference: the first `sess.run` (cuDNN autotune, memory allocation) happens on the user's first capture. | `main()` in server |
| 3D view builds one `"rgb(r,g,b)"` string per point: measured 16 ms and 561 kB of JSON for 30k points (raw uint8 = 90 kB). | `scene_figure_json` |
| `LLM.py` sends PNG: measured 28.6 ms / 708 kB vs JPEG q90 1.4 ms / 108 kB (640×480). | `_ndarray_to_data_url` |
| `regularize_pc_point_count` uses `np.random.choice(range(N))`: measured 10.2 ms vs 0.3 ms for `rng.choice(N)`. | `contact_graspnet/contact_graspnet/data.py` |
| **Not a hotspot, leave alone:** the mask-painting loop in `SegmentationModel.segment()` (measured 2 ms for 60 masks, 12 ms for 300; the vectorised `argmax` version was ~10× slower). | `segment()` |
| `CameraFeed._color_callback` pairs each colour frame with the latest depth frame without comparing timestamps. | `Gungnir_Client_ROS2.py` |
| `rotation_to_rpy` (client) is the exact inverse of `rpy_to_quaternion` (planner), ZYX convention. | both files |
| Duplicated constants: `DEFAULT_PORT` 8765 (server + client), `JOINTS_TAG`/`POSE_TAG` (client + planner), npz keys (server docstring, client, `TODO.md`), `DEFAULT_Z` (0.1, 9.0) (server + client). | — |
| Tracked junk: 15 `__pycache__/*.pyc`, `config/kinematics.yaml.bak`, `send_test_cmd.py.bak`, `Archive/` (20 MB incl. Windows pyrealsense `.pyd`), `output/runs/` (55 MB), 4 Contact-GraspNet checkpoints (only the one named in `checkpoint` is loaded). `.git` is 186 MB. | `git ls-files` |
| No tests, no CI, no linter configuration for first-party code. | — |

Measurements were CPU micro-benchmarks on synthetic 640×480 data, not on the real system. Phase 0 gives real numbers.

### 1a. Install facts (checked 2026-12-03 against the channel indexes on conda.anaconda.org)

| Fact | Where / evidence |
|---|---|
| The current install puts **everything in one environment**: apt ROS Humble (system Python 3.10, system NumPy 1.x, system OpenCV) + a venv with `include-system-site-packages = true`, then pip installs PyTorch (CUDA 13 libraries), TensorFlow (CUDA 12 libraries), `opencv-python` and Ultralytics. llama.cpp and librealsense 2.54.2 are built from source. The NumPy pins conflict: `numpy<2` on x86 for cv_bridge vs `>=2,<2.6` elsewhere because of cupy. | `setup.py`, `requirements.txt`, `constraints.txt` |
| `setup.py` accepts an **active conda environment** (`ensure_venv_and_reexec`), but apt ROS binaries only work with `/usr/bin/python3.10` and the system `libstdc++`. With conda active, rclpy/cv_bridge imports fail (`GLIBCXX_… not found`, ABI errors) or colcon uses the wrong Python. This path cannot work reliably; it is the main conda failure. | `setup.py` ~L713–780 |
| `colcon build --symlink-install` runs with **no parallel limit and tests on**. `fanuc_libs` then downloads googletest and builds the test targets. On WSL2 (default: half of the host's RAM) parallel builds of reflect-cpp (C++20), the MoveIt plugins and ros2_control often fail with `Killed signal terminated program cc1plus`. | `build_ros_workspace()`; `fanuc_libs/CMakeLists.txt` |
| `fanuc_libs` downloads **4 git repos at build time** with `FetchContent` (sockpp, readerwriterqueue, yaml-cpp, reflect-cpp; the commits are pinned in its CMakeLists) and patches three of them through `dependencies/apply_patch.bash`, which only applies when `git status` is clean. A build therefore needs GitHub access. The upstream `.gitmodules` was copied without the submodules; `FetchContent` replaces them. | `ws_fanuc/src/fanuc_driver/fanuc_libs/` |
| **RoboStack Humble (linux-64) has every ROS dependency in the workspace's `package.xml` files** except `warehouse_ros_mongo`: MoveIt 2.5.10 (+ servo, OMPL, Pilz, configs_utils, setup_assistant), ros2_control 2.54 (controller_manager, joint_trajectory_controller, forward_command_controller, joint_state_broadcaster, realtime_tools, hardware_interface), `ros_gz_sim`/`ros_gz_bridge` 0.244.27, `gz_ros2_control` 0.7.21, `gazebo_ros2_control`, `cv_bridge` 3.2.1, RViz2, xacro, robot_state_publisher, joint_state_publisher_gui. | `robostack-humble/linux-64/repodata.json` |
| `warehouse_ros_mongo` is an `exec_depend` of `gungnir/package.xml` but **nothing in the package uses it** (legacy configs aside). | `grep -rn warehouse ws_fanuc/src/gungnir` |
| The current RoboStack Humble builds target **Python 3.14** (`python_abi 3.14`) and NumPy `>=1.25,<3`, and use OpenCV 4.13 / 5.0 from conda-forge. Older Python builds may exist on prefix.dev (it could not be checked from the session that wrote this file). | same |
| conda-forge has **PyTorch 2.15.0 CUDA 12.9 and 13.4 builds for Python 3.11–3.15**, **Ultralytics 8.4.226** (pure Python, so no pip OpenCV) and **llama.cpp with CUDA 12.9** (no need to build llama-server). | `conda-forge/{linux-64,noarch}/current_repodata.json` |
| conda-forge has **TensorFlow 2.21.0 CUDA 12.9 and 13.0 builds for Python 3.10–3.13**, plus `tf-keras` 2.21.0. That is the same TensorFlow version the project uses now. | same |
| `compile_tf_ops.sh` already honours `CUDA_HOME` and reads the TensorFlow flags from `tf.sysconfig`, so it can build against the environment's `nvcc` and TensorFlow with `CUDA_HOME=$CONDA_PREFIX`. | `compile_tf_ops.sh` L57–84 |
| The server's `from data import load_available_input_data` imports `scene_renderer` → **`pyrender` (OpenGL)** at load time, although `SceneRenderer` is only used by the training data generator (`data.py` ~L469). That makes pyrender + OpenGL a server install requirement for no reason. | `contact_graspnet/contact_graspnet/data.py` L20 |
| conda-forge `librealsense` is 2.58–2.59, which (to the best of the author's knowledge) **no longer supports the L515**. The project's own build of 2.54.2 (`IntelRealsense_Driver/`) must stay; only its toolchain changes (conda compilers + `libusb` instead of apt). | `IntelRealsense_Driver/setup.py`, `CMakeLists.txt` |
| **NEW (S0, 2026-12-04):** in sandboxes/containers with the `no new privileges` flag, `sudo` cannot run (`/etc/sudo.conf` owned by uid 65534; "sudo is running in a container"). The apt-based ROS setup in `setup.py` therefore cannot proceed at all. Phase S must remove the need for sudo (pixi/conda, no apt). | `docs/install_failures.md` |
| **NEW (S0, 2026-12-04):** `setup.py`'s ROS presence check uses `dpkg-query`, which does not see non-dpkg-packaged ROS trees (e.g. `/opt/ros/humble` as a manual file tree — `ros2` works after sourcing, yet `dpkg-query -l 'ros-humble-*'` is empty). The installer then claims ROS 2 is missing and tries to `apt-get install` it. A presence check must verify the actual runtime (`setup.bash` + importable `rclpy`), not dpkg. | `docs/install_failures.md` |
| WSL2 pitfalls the README does not cover: Windows `PATH` appended to WSL's `PATH` (a Windows `python`/`cmake` can win), a repo cloned under `/mnt/c` (slow; symlinks and execute bits break `--symlink-install`), conda `base` auto-activating in `.bashrc` alongside `/opt/ros` sourcing, and too little RAM/swap for C++ builds. | — |

---

## 2. Target layout (end state of Phase 2)

```
ws_fanuc/src/gungnir/
  gungnir_common/            # new: shared by server, client, planner (pure Python, no ROS, no TF)
    protocol.py              # DEFAULT_PORT, DEFAULT_Z, npz keys, HTTP headers, planner line tags
    geometry.py              # rpy_to_quaternion, rotation_to_rpy, grasp_to_target, TCP_IN_GRASP, GRIPPER_DEPTH
  gungnir_client/            # split out of scripts/Gungnir_Client_ROS2.py
    __main__.py / app.py     # main(), argument/config loading
    config.py                # dataclass config + validation (replaces checks in main())
    state.py                 # AppState, Proposal, enums (state machine; owns its locks)
    camera.py                # CameraFeed
    server_link.py           # ServerLink
    segmentation.py          # SegmentationModel
    cropping.py              # expand_box, crop_frame, select_detection, LLM import
    views.py                 # draw_overlay, scene_figure_json, build_views, score_tiers
    motion.py                # planner/gripper control
    web/routes.py
    web/static/index.html, app.js, app.css
  scripts/Gungnir_Client_ROS2.py   # thin shim: `from gungnir_client.app import main; main()`
tests/                       # repo root, pytest
```

The installed executable name `Gungnir_Client_ROS2.py`, its arguments and its launch-file usage must not change.
Check `CMakeLists.txt` to see how scripts and Python modules are installed (`install(PROGRAMS ...)` /
`ament_python_install_package`) and update it so the new packages are installed with `--symlink-install`.

---

## 3. Tasks

### Phase S — Install (top priority; target: WSL2 x86-64, conda/pixi environments)

Design: **two environments** from conda-forge + RoboStack, managed by **pixi** (it reads conda channels and writes a
lock file), in one `pixi.toml` at the repo root:

| Environment | Holds | Replaces |
|---|---|---|
| `client` | ROS 2 Humble + MoveIt + ros2_control + Gazebo (RoboStack), PyTorch CUDA, Ultralytics, Flask, Plotly, OpenAI client, llama.cpp, compilers, cmake, ninja, colcon, libusb | apt ROS, the venv with system site-packages, pip torch/opencv, the llama.cpp source build, apt build tools |
| `server` | Python 3.12, TensorFlow 2.21 CUDA 12.9, tf-keras 2.21, `cuda-nvcc`/CUDA headers of the **same CUDA version as the TensorFlow build**, numpy, scipy, trimesh, pyyaml, opencv, pillow, tqdm | the apt CUDA toolkit on WSL, pip TensorFlow and its CUDA wheels, the `LD_LIBRARY_PATH` re-exec in `bootstrap_env()` |

One PC can have both; the Jetson keeps its current path. If the person insists on the plain conda CLI, S2 also
produces `envs/client.yml` and `envs/server.yml` (exported from the same solve) plus `conda-lock` files. pixi stays
the reference.

Starting point for `pixi.toml` (**not solved or tested**: adjust names and pins until `pixi install` succeeds, and
record every change in the S2 note):

```toml
[workspace]
name = "gungnir"
channels = ["robostack-humble", "conda-forge"]   # prefix.dev mirrors; fall back to conda.anaconda.org URLs if blocked
platforms = ["linux-64"]

[system-requirements]
cuda = "12"            # the Windows NVIDIA driver must support CUDA 12.9 (WSL exposes it via /usr/lib/wsl/lib)

[feature.client.dependencies]
ros-humble-desktop = "*"
ros-humble-moveit = "*"
ros-humble-moveit-servo = "*"
ros-humble-pilz-industrial-motion-planner = "*"
ros-humble-moveit-configs-utils = "*"
ros-humble-ros2-control = "*"
ros-humble-ros2-controllers = "*"
ros-humble-gz-ros2-control = "*"
ros-humble-ros-gz-sim = "*"
ros-humble-ros-gz-bridge = "*"
ros-humble-cv-bridge = "*"
ros-humble-xacro = "*"
ros-humble-joint-state-publisher-gui = "*"
colcon-common-extensions = "*"
cxx-compiler = "*"
cmake = ">=3.28"
ninja = "*"
pkg-config = "*"
libusb = "*"
eigen = "*"
pytorch = { version = ">=2.14", build = "cuda129*" }
torchvision = "*"
ultralytics = "*"
flask = "*"
plotly = "*"
openai = "*"
llama.cpp = { version = "*", build = "cuda129*" }

[feature.server.dependencies]
python = "3.12.*"
tensorflow = { version = "2.21.*", build = "cuda129*" }
tf-keras = "2.21.*"
cuda-nvcc = "12.9.*"
cuda-cudart-dev = "12.9.*"
numpy = "*"
scipy = "*"
trimesh = "*"
pyyaml = "*"
opencv = "*"
pillow = "*"
tqdm = "*"

[feature.server.activation.env]
CUDA_HOME = "$CONDA_PREFIX"
TF_USE_LEGACY_KERAS = "1"

[environments]
client = { features = ["client"], no-default-feature = true }
server = { features = ["server"], no-default-feature = true }
```

- [x] **S0 Collect real failures (ask the person).** Ask for the full logs from 1–3 machines where the current
  install fails: `python setup.py 2>&1 | tee setup.log`, plus `uname -a`, `cat /etc/os-release`, `nvidia-smi`,
  `echo $PATH`, `conda info`, `free -g`, `pwd`. Sort each failure into a cause from §1a, or a new cause (add it to
  §1a), and write the list to `docs/install_failures.md`. Each later S task must say which failures it removes.
  If the person has no logs, skip this task and note it.
  *Done 2026-12-04: ran `python setup.py 2>&1 | tee setup.log` on this machine (no logs existed beforehand); install
  dies at the ROS apt step (sudo cannot run in this sandbox; dpkg does not see a working, non-dpkg `/opt/ros/humble`).
  Failure list, environment snapshot and removal mapping in `docs/install_failures.md`; two new causes added to §1a.
  Not verified: the rest of the installer (never reached) and any machine with real sudo/ROS; only one machine this round.*

- [x] **S1 Clean up the workspace's dependency declarations.**
  - Remove `<exec_depend>warehouse_ros_mongo</exec_depend>` from `gungnir/package.xml`.
  - Check every other `depend`/`exec_depend` in `gungnir/package.xml` against actual use (imports, launch files,
    xacro `$(find …)`) and list any that are unused in the task note. Do not remove the FANUC ones: `mode:=mock|real`
    needs them.
  - Write `docs/dependencies.md`: one table of every runtime dependency (ROS package, Python module, native
    library), which component uses it, and which environment provides it.
  *Done when:* the table covers every import found by
  `grep -rhoE '^(import|from) \w+' ws_fanuc/src/gungnir ContactGraspnet_Server.py LLM.py` and every `package.xml`
  dependency.
  *Done 2026-12-04: removed `<exec_depend>warehouse_ros_mongo</exec_depend>` and the duplicate `tf2_ros` and
  `moveit_ros_move_group` entries; `catkin_pkg` parses the cleaned manifest. `docs/dependencies.md` written: one
  table per environment (client / GPU server / robot-side) covering every external import (stdlib marked as system
  Python), every `package.xml` dependency (unused boilerplate entries listed separately; FANUC entries kept), and the
  local modules. Add-back follow-up (author go-ahead): added the previously-missing exec_depends (cv_bridge,
  rcl_interfaces, builtin_interfaces, ament_index_python, launch, launch_ros) and the two Python imports
  (pillow, pyyaml) to requirements.txt. Manifest: 38 exec_depends, zero duplicates. Removed-failure mapping: none
  new (this is a hygiene pass, not an install-fixing task). Not verified: no colcon/pip build was run in this
  sandbox; package.xml was only validated with catkin_pkg/xmllint.*

- [ ] **S2 `pixi.toml` + `pixi.lock`.** Start from the sketch above.
  - Solve `client` and `server` for linux-64, and commit `pixi.lock`.
  - If RoboStack's Python (3.14) breaks a client package (PyTorch, Ultralytics or its dependencies), first look for an
    older RoboStack Humble build with another Python on prefix.dev. Otherwise pin the newest versions that solve.
    Record the choice.
  - If the session cannot reach prefix.dev, use `https://conda.anaconda.org/robostack-humble` and
    `https://conda.anaconda.org/conda-forge` as the channel URLs, and say so.
  - Add `.pixi/` to `.gitignore`.
  *Done when:* `pixi install -e client` and `pixi install -e server` both succeed in a clean clone (or the session
  shows exactly which package does not solve and why, and stops).

- [ ] **S3 Offline FANUC dependencies.** Add a `fetch-deps` task (`tools/fetch_deps.py`) that:
  - reads the four `GIT_REPOSITORY`/`GIT_TAG` pairs **from `fanuc_libs/CMakeLists.txt`** (do not hard-code them);
  - clones each at that commit into `ws_fanuc/.deps/<name>` and applies the matching patch from
    `fanuc_libs/dependencies/`;
  - is idempotent (a patch already applied is detected with `git apply --reverse --check` and skipped);
  - writes `ws_fanuc/.deps/cmake-args.txt` with `-DFETCHCONTENT_SOURCE_DIR_SOCKPP=…` (one per dependency, upper-case
    name) and `-DFETCHCONTENT_FULLY_DISCONNECTED=ON`.

  Note: when `FETCHCONTENT_SOURCE_DIR_<NAME>` is set, CMake does not run that dependency's `PATCH_COMMAND`. That is
  why the fetch task applies the patches itself. Do not edit `fanuc_libs/CMakeLists.txt`.
  Add `ws_fanuc/.deps/` to `.gitignore`.
  *Done when:* a second run changes nothing, and S4's build succeeds with the network disabled after one fetch.

- [ ] **S4 `build` task for the ROS workspace** (client environment), `tools/build_ws.sh`:
  - `colcon build --symlink-install --packages-up-to gungnir --parallel-workers ${GUNGNIR_JOBS:-2}`
    `--cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release $(cat ws_fanuc/.deps/cmake-args.txt)`;
  - `MAKEFLAGS=-j${GUNGNIR_JOBS:-2}`, with ninja as the CMake generator if every package builds with it (otherwise
    Unix Makefiles, and say why);
  - refuse to run (with the fix printed) if `/opt/ros` is in `PATH`, `AMENT_PREFIX_PATH` or `PYTHONPATH`, if the repo
    is under `/mnt/`, or if `which python3` is not inside `$CONDA_PREFIX`;
  - keep the execute-bit fix from `make_installed_programs_executable()` (move the function; do not copy it);
  - also add `build-clean` (removes `ws_fanuc/{build,install,log}` only) and `GUNGNIR_JOBS` in the README.

  After the build, `ros2 pkg prefix gungnir` must resolve inside the environment, with no `/opt/ros` sourced.
  Running `ros2 launch` must use the environment (`pixi run -e client ros2 launch …` or `pixi shell -e client` + `source
  ws_fanuc/install/setup.bash`); add `sim`, `mock` and `real` tasks that wrap the README launch commands.
  *Done when:* a clean build succeeds in the client environment, and the peak memory with `GUNGNIR_JOBS=2` is in the
  note (`/usr/bin/time -v`).

- [ ] **S5 Server environment and TensorFlow ops.**
  - Add a `GUNGNIR PATCH:` to `contact_graspnet/contact_graspnet/data.py` that imports `SceneRenderer` lazily, inside
    the class that uses it (~L469), so inference no longer imports pyrender/OpenGL. Check that nothing else in the
    inference path needs pyrender.
  - Add a `build-ops` task: `CUDA_HOME=$CONDA_PREFIX bash compile_tf_ops.sh`. Before compiling, check that
    `nvcc --version` matches `tf.sysconfig.get_build_info()["cuda_version"]` (major.minor), and fail with the
    `pixi.toml` line to change if it does not. The output names stay `tf_*_so_x86_64.so`.
  - In `ContactGraspnet_Server.py` `bootstrap_env()`: when `CONDA_PREFIX` is set and TensorFlow lives inside it, do
    not add folders to `LD_LIBRARY_PATH` (conda's libraries are found through rpath) and do not re-exec for that
    reason; keep the behaviour unchanged everywhere else.
  - Add a `serve` task (`python ContactGraspnet_Server.py`, passing extra arguments through).

  *Done when:* `pixi run -e server build-ops` compiles (possible without a GPU), and the CPU-only parts of
  `TF_OPS_CHECK` import. The GPU run of `TF_OPS_CHECK` and a real `serve` need the person's machine: hand over.

- [ ] **S6 Client runtime pieces in the environment.**
  - Remove the hard `numpy<2` constraint for the conda path. Keep `constraints.txt` for the legacy path only.
  - `start_llm_server.py`: if `llama-server` is on `PATH` (conda-forge `llama.cpp`), use it and skip the build; keep the
    model download.
  - `IntelRealsense_Driver/setup.py`: when `CONDA_PREFIX` is set, skip apt and use the environment's compilers, cmake,
    ninja, `libusb` and `pkg-config`, still building librealsense 2.54.2 from source. Expose it as a `build-l515` task.
    No udev rules can be installed without sudo: print the one `sudo` command for the person to run, once.
  - FastSAM weights: load from a fixed path in the repo or a cache folder (not the current working directory), so
    `ros2 launch` started from any folder finds them.

  *Done when:* each piece runs in the client environment, or the note says exactly what still needs hardware.

- [ ] **S7 `doctor` task** (`tools/doctor.py`, standard library only, runs in either environment). One line per check,
  `PASS`/`WARN`/`FAIL`, and for every failure the exact fix. Checks:
  - running in WSL; repo not under `/mnt/`; `appendWindowsPath` off (no `/mnt/c` in `PATH`);
  - RAM + swap ≥ 16 GB in total for building (WARN below);
  - conda `base` not active, and no `/opt/ros` on any path variable;
  - `nvidia-smi` works and the driver's CUDA version is ≥ 12.9; no Linux NVIDIA driver installed inside WSL;
  - client: `import rclpy, cv_bridge` and a `cv_bridge` rgb8→bgr8 conversion (as in `verify_ros2_python()`),
    `torch.cuda.is_available()`, Ultralytics imports, `ros2 pkg prefix gungnir`, `llama-server --version`;
  - server: TensorFlow sees the GPU, the three ops load (`TF_OPS_CHECK`), the checkpoint folder exists;
  - L515 visible (`lsusb` shows 8086:0b64) when `camera:=real` is planned; otherwise WARN with the `usbipd` commands.

  *Done when:* each check has a unit test with faked inputs, and `pixi run doctor` prints a summary.

- [ ] **S8 `setup.py` becomes a dispatcher.**
  - x86-64 Linux with `pixi` on `PATH`: run `pixi install` for the needed environments, then `fetch-deps`, `build`,
    `build-ops` (only with an NVIDIA GPU) and `doctor`, keeping the existing `--skip-*` flags as far as they make
    sense.
  - x86-64 without pixi: print the one-line pixi install command (installs into `~/.pixi`, no sudo) and **ask** before
    running it. Never download and run an installer without the person saying yes.
  - aarch64 (Jetson) or `--legacy-apt`: the current behaviour, unchanged.

  *Done when:* `python setup.py --help` lists the new behaviour, and the dispatcher logic has tests with a fake `pixi`.

- [ ] **S9 README install section.** Rewrite "Install" for the new path: a WSL2 checklist with copy-paste snippets
  - `.wslconfig` with `memory=12GB` (or more) and `swap=16GB`;
  - `/etc/wsl.conf` with `[interop] appendWindowsPath=false`;
  - clone into `~`;
  - `conda config --set auto_activate_base false`;
  - NVIDIA driver on Windows only;
  - `usbipd` for the L515.

  Then the four commands, the tasks table, and a troubleshooting table that maps each error string from
  `docs/install_failures.md` to its fix. Keep the legacy apt instructions in a collapsed "Jetson / native Ubuntu"
  section.

- [ ] **S10 Install CI.** In GitHub Actions (`prefix-dev/setup-pixi`, with the cache on), on `ubuntu-latest`:
  `pixi install --locked` for both environments, `fetch-deps`, `build` with `GUNGNIR_JOBS=2`, `build-ops` (nvcc
  compiles without a GPU), `doctor` (GPU checks may be WARN), and the Phase 0 tests in the client environment.
  Run it weekly too, so a broken upstream package shows up before a user hits it. This can replace P0.6.
  *Done when:* the workflow passes on a branch.

- [ ] **S11 Hand over for machine testing (person).** Ask the person to run, on a fresh WSL2 Ubuntu and on one
  machine that failed in S0: clone → `python setup.py` → `pixi run doctor` → `pixi run sim` → one simulated capture
  and pick, then `pixi run -e server serve` on a GPU PC. Record the results in `docs/install_failures.md`. Only after
  two machines pass: make pixi the default in the README, and mark the apt/venv x86-64 path as legacy.

- [ ] **S12 (optional, only if asked) Dev container.** `.devcontainer/` built from the same `pixi.lock`, for machines
  where even the pixi install fails. GPU access through the NVIDIA container toolkit, the L515 through
  `usbipd` → `--device`, and the GUI through WSLg. Document the limits.

### Phase 0 — Safety net and baseline (no behaviour change)

- [ ] **P0.1 Tooling.** Add `pyproject.toml` at the repo root with ruff (rules `E,F,W,B,I`, line length 120, exclude
  `contact_graspnet/`, `ws_fanuc/src/fanuc_driver/`, `Archive/`) and pytest config (`testpaths = ["tests"]`).
  Fix only real errors (`F` undefined names, unused imports); do not reformat whole files in this task.
  *Done when:* `ruff check .` passes and `pytest` collects 0 tests without error.

- [ ] **P0.2 Unit tests for pure functions.** In `tests/`, import the client module without ROS or torch by stubbing
  `rclpy`, `sensor_msgs`, `cv_bridge`, `torch` and `ultralytics` in `sys.modules` (`tests/conftest.py`). Cover:
  - `rotation_to_rpy` ↔ the planner's `rpy_to_quaternion`: random rotations round-trip, including gimbal lock ±90°.
  - `grasp_to_target`: the TCP lies `GRIPPER_DEPTH` along grasp +z.
  - `expand_box`: padding, min-size growth, edge shifting, box bigger than the image.
  - `crop_frame`: a 3D point projects to the same pixel minus (x0, y0) with the shifted K; inputs are not mutated.
  - `parse_planner_line`: valid joints/pose lines, malformed JSON, `target` → `grasp`, unknown stage.
  - `record_plan_value`: "move" values replace "preview" values and are never overwritten by a late preview.
  - `score_tiers`, `grasp_points`, `server_url`.
  *Done when:* `pytest` passes locally under Python 3.10 and 3.12.

- [ ] **P0.3 Golden tests for `build_views`.** Use the saved runs in `output/runs/20261023-114913` and
  `20261018-133433` (copy the needed files into `tests/data/`, which must stay under 15 MB). Record now:
  `num_grasps`, `best_grasp` (index, score, position, rpy to 1e-6) and the trace names and point counts in
  `scene.json`. Compare `overlay.jpg` by size and by mean absolute pixel difference < 1.0 against the baseline,
  not byte-for-byte.
  *Done when:* the golden test passes on the baseline commit.

- [ ] **P0.4 HTTP protocol test with a fake model.** Start the server's `Handler` and `serve_jobs` with a stand-in
  `GraspModel` (no TensorFlow) on a random port, and drive it with the client's `ServerLink`. Cover: `/health`,
  a successful `/infer`, 400 (pickled npz, truncated body), 409 (busy), 401 (bad token), 500 → restart (patch
  `restart_self` to a stand-in).
  *Done when:* it passes in CI.

- [ ] **P0.5 Per-step timing.** Add a small `StepTimer` (monotonic) and store
  `meta["timing"] = {"llm": s, "segment": s, "save_input": s, "upload_infer_download": s, "views": s}` in
  `meta.json`, plus `proposal["timing"]` for `preview`, `gripper_open`, `move`, `gripper_close`, `retreat`.
  Server: add `X-Timing` (JSON: `load`, `extract_pc`, `predict`, `save`) next to `X-Seconds`. These are additive
  fields; existing readers ignore them.
  *Done when:* the fake-server test sees the header, a stubbed capture writes `timing`, and the README "Interfaces"
  section lists the new header. Ask the person to record one real baseline capture and pick, and paste the numbers
  here under §5.

- [ ] **P0.6 CI.** If S10 is done, add `ruff check .` and `pytest` to that workflow and skip the rest of this task.
  Otherwise: `.github/workflows/ci.yml`: Ubuntu, Python 3.10 and 3.12, install
  `numpy<2 opencv-python-headless flask plotly pytest ruff`, then run `ruff check .` and `pytest`. No GPU, no ROS.

### Phase 1 — Runtime

Do these in order. Re-run P0.2–P0.4 after each task.

- [ ] **R1 Remove the unused FastSAM instance.** Delete `self.seg_model = SegmentationModel()` from
  `CameraFeed.__init__`, and update the "Two FastSAM instances exist" note in `TODO.md` (one line, dated).
  *Done when:* `grep seg_model` shows only the `create_app` instance. Expected effect: less GPU memory and shorter startup.

- [ ] **R2 Warm-up inference on the server.** In `main()`, after `GraspModel(...)` and before
  `shared.set("ready", ...)`, run one `predict_scene_grasps` on a synthetic plane cloud (e.g. 20k points at
  z = 0.6 m), with `shared.message = "Warming up the model..."`. A warm-up failure is handled like a start-up failure
  (print and `die(2)`). Add `--no-warmup`.
  *Done when:* the fake-model path still passes, and the README options table lists `--no-warmup`. Not verifiable
  without a GPU: say so in the note.

- [ ] **R3 In-memory upload handling (server).** Keep `validate_npz` but run it on `io.BytesIO(body)`. Pass the
  arrays to `GraspModel.infer` directly instead of a path: read `depth`, `K`, `rgb` (and whatever
  `load_available_input_data` reads today — copy its key handling exactly, **including** the fact that it ignores
  `seg_map`). Build the reply with `np.savez` into a `BytesIO`. Remove `tempfile` usage.
  *Done when:* the fake-server test passes, and a test shows the new loader gives the same arrays as
  `load_available_input_data` for `tests/data/*/input.npz` (it can only run where `contact_graspnet` imports, so skip
  it if that import fails).

- [ ] **R4 Stop sending the point cloud back.** **Interface change.**
  1. Server: add request header `X-Return-Cloud: 0|1` (default `1`, for compatibility). When it is `0`, leave out
     `pc_full` and `pc_colors`.
  2. Client: send `X-Return-Cloud: 0`. In `build_views`, when `pc_full` is missing from `result.npz`, compute the
     cloud with `depth_to_points(captured["depth"], captured["K"], captured["rgb"], meta z_range)`. The crop path
     already uses `full.npz`, so it does not change.
  3. Update the protocol docstring in `ContactGraspnet_Server.py`, the README "Interfaces" section and `TODO.md`'s
     "Server contract".
  *Done when:* the golden test (P0.3) passes with the cloud rebuilt on the client: same number of points, and max
  abs diff < 1e-5 m against the stored `pc_full`. If the counts differ (border or NaN handling in `depth2pc`), make
  `depth_to_points` match `depth2pc` exactly and record why.

- [ ] **R5 Typed arrays in the 3D view.** In `scene_figure_json`, send the point colours as a numeric array
  instead of per-point strings, e.g. `marker.color` as packed ints with a fixed colorscale, or Plotly's binary
  `{"dtype","bdata"}` encoding if the installed plotly.py/plotly.js supports it (check versions and pick one).
  Downsample with `np.random.default_rng(0)` as now.
  *Done when:* `scene.json` for the golden run is at least 3× smaller, the page renders it (check it in a browser
  or with a headless Plotly smoke test, and say which), and the golden trace names and counts are unchanged.

- [ ] **R6 JPEG for the LLM request.** In `LLM.py` `_ndarray_to_data_url`, encode JPEG quality 90
  (`data:image/jpeg`) and keep PNG for images with an alpha channel. Leave the bbox schema and the clamping
  unchanged.
  *Done when:* a stubbed OpenAI client receives a JPEG data URL, and the existing fallback behaviour is unchanged.

- [ ] **R7 Faster point sampling in the vendored code.** In `contact_graspnet/contact_graspnet/data.py`
  `regularize_pc_point_count`, replace `np.random.choice(range(pc.shape[0]), ...)` with
  `np.random.choice(pc.shape[0], ...)` (same RNG stream, so the same results for a fixed seed). Mark it
  `# GUNGNIR PATCH:`.
  *Done when:* for a fixed `np.random.seed`, the old and new versions return identical indices (unit test with a
  copy of the old function).

- [ ] **R8 Timestamp-matched camera frames.** **Correctness, not speed.** In `CameraFeed`, pair depth and colour
  with `message_filters.ApproximateTimeSynchronizer` (slop 1/(2·fps)), and keep `CameraInfo` as the latest value.
  Keep the 16UC1/32FC1 and rgb8/bgr8 handling and the JPEG-rate limit unchanged.
  *Done when:* it works in `mode:=sim` (the sim adapter's stamps must match; check `sim_camera_adapter.py`), and
  `/api/status` shows fps > 0. If the sim publisher stamps depth and colour differently, stop and report instead
  of changing the publisher.

- [ ] **R9 `[ROBOT]` Persistent motion service.** The largest runtime change; do it after Phase 2 step M4.
  1. Move the planning logic out of `Cartesian_Path_Planner.py` `main()` into a class that does not call
     `rclpy.init`/`shutdown`: `CartesianMover.plan_pick(target, ...)`, `.execute(plan)`, `.retreat(d)`, with the
     same checks (joint jump, complete path, re-plan from the real position after the approach, `SETTLE_SECONDS`).
  2. Keep `Cartesian_Path_Planner.py` as a CLI with identical arguments, exit codes and `GUNGNIR_JOINTS` /
     `GUNGNIR_POSE` output (used manually and by the README).
  3. In the client, `motion.py` creates **one** long-lived node (its own `MultiThreadedExecutor` thread, separate
     from the camera executor). It calls the mover in-process and calls the gripper's `Trigger` services directly
     (the services that `gripper_node.py run_command` calls; read the exact names from `gripper_node.py`). It reports
     progress through callbacks instead of parsing stdout. Keep the subprocess path behind `--motion-backend
     subprocess` (default: `inprocess` only after the person approves; until then the default stays `subprocess`).
  4. Keep every timeout: planner run 300 s, preview 90 s, gripper `--gripper-timeout`. Cancelling at client
     shutdown must cancel the active `ExecuteTrajectory` goal (replacing `stop_active_planners`), and the README must
     say clearly that it now stops the motion instead of letting it finish. **Ask the person before making that
     behaviour change.**
  5. Do not reuse the preview's plan for execution in this task. The real move plans again, exactly as it does now.
  *Done when:* in `mode:=sim`, a full pick (open → approach → grasp → close → retreat) succeeds with both backends,
  the approval panel shows the same joints/poses, and the P0.5 timings show the saving. Then **stop** and hand over
  for mock-robot and real-robot testing.

- [ ] **R10 Investigate `CUDA_LAUNCH_BLOCKING`.** **Investigation only; do not change the default.**
  Write `docs/cuda_launch_blocking.md` covering: which error appears without the flag (ask the person to run
  `python ContactGraspnet_Server.py --no-launch-blocking` and send ~20 captures; collect the log), a
  `compute-sanitizer --tool memcheck` run command for the custom ops test in `setup.py` (`TF_OPS_CHECK`), and the
  likely suspects in `contact_graspnet/pointnet2/tf_ops/*/*.cu` (unchecked launches, missing bounds checks,
  `nsample` greater than the number of points). Propose a fix and stop. The default changes only after the person
  confirms on the Jetson **and** the x86 PC.

### Phase 2 — Maintainability (no behaviour change)

Each step must keep P0.2–P0.4 green. Move code first, unchanged, in one commit; clean it up in a separate commit.

- [ ] **M1 Repo cleanup.**
  - Run `git rm --cached` on all `__pycache__/` and `*.pyc`, and add them to `.gitignore`. Delete the two `.bak` files.
  - Ask the person before removing `Archive/`, `output/runs/`, the unused checkpoints (`model.ckpt-45045`, `-54054`,
    `-72072`, keeping the one named in `checkpoint`), or `FastSAM-s.pt`, and before choosing Git LFS vs release
    downloads. Then update `setup.py` and the README to fetch them. Never rewrite git history without explicit
    permission.
  *Done when:* `git ls-files | grep -E '__pycache__|\.bak$'` is empty.

- [ ] **M2 `gungnir_common`.** Create `protocol.py` and `geometry.py` (see §2), and make the server, client and planner
  import from them. The server runs outside ROS from the repo root, so make the import work there too (add a small
  `sys.path` insert of `ws_fanuc/src/gungnir`, or a root-level shim package; pick one and document it in the README).
  *Done when:* no duplicated constant from §1 remains (`grep -n "8765\|GUNGNIR_JOINTS\|0.1034"`), and the tests pass.

- [ ] **M3 Move the web UI out of Python.** Move `INDEX_HTML` to `gungnir_client/web/static/index.html`
  (+ `app.js`, `app.css` if it splits cleanly) and serve it with Flask. Keep all routes and `/plotly.min.js`.
  *Done when:* `GET /` returns the same HTML (after normalising whitespace), and a launch-file install
  (`colcon build --symlink-install`) includes the static files.

- [ ] **M4 Split `Gungnir_Client_ROS2.py` into the package from §2.** Move code only: same function bodies, same names
  re-exported from the shim so the tests' imports still work. `create_app()` closures become module functions that
  take `app_state`, `args`, `feed`, `server` explicitly.
  *Done when:* the shim is under 30 lines, no module is over ~500 lines, the tests pass, and `mode:=sim` starts and
  completes a capture.

- [ ] **M5 State machine.** Replace the `state` dict, `lock`, `move_lock` and `activity_lock` with `AppState`
  (`state.py`):
  - `CaptureStatus` (idle/segmenting/inferring/drawing) and `ProposalStatus` enums with the existing string values
    (the UI reads them);
  - `Proposal` dataclass with every field `proposal_snapshot()` returns today;
  - methods `try_begin_capture()`, `finish_capture(result|error)`, `publish_proposal()`, `try_approve(run_id)`,
    `decline(run_id)`, `record_plan_value(...)`, `snapshot()`; one internal lock; never call out (subprocess,
    HTTP, ROS) while holding it.
  Keep the rules: the LLM call happens before the capture is claimed; a new capture withdraws the old proposal;
  approval is single-use and checks expiry and a busy gripper; captures are refused while a move runs.
  *Done when:* each of those rules has a unit test, and `/api/status` JSON is unchanged for the same situations
  (compare snapshots taken before and after for: idle, awaiting, running, failed, expired).

- [ ] **M6 Config.** Replace the ~35 argparse options with a dataclass `ClientConfig` that has one `validate()`
  holding all the range checks now in `main()`. Load it from argparse (same flags, same defaults, same help text)
  and optionally from `--config <yaml>`. The launch file keeps passing the same flags.
  *Done when:* `--help` output is unchanged apart from the new `--config`, and the validation errors have tests.

- [ ] **M7 Split `setup.py`** (after S8). Move the legacy apt/venv and Jetson code into `install/` (`ros_apt.py`,
  `jetson.py`, `gpu.py`, `realsense.py`, `llm.py`, `verify.py`), leaving the S8 dispatcher in `setup.py`. Options and
  behaviour stay the same. Remove the "paste this Edit 4" banner text, keeping the explanation.
  *Done when:* `python setup.py --help` output is identical, and the existing stand-in checks described in its
  docstring (fake apt/rosdep/colcon, fake nvidia-smi/nvcc) are committed as tests and pass.

- [ ] **M8 Provenance and comments.** Ask the person first: course or lab rules may require the AI-use notes in each
  file. If allowed, move each file's AI-use history into `PROVENANCE.md` (per file, newest first, verbatim), keeping a
  2-line header in the file: purpose + "AI use: see PROVENANCE.md". Do **not** delete explanatory comments in this
  task; only the history blocks move.

- [ ] **M9 Remove duplicates and dead code.** List (do not delete without approval): the L515 wrappers
  (`IntelRealsense_Driver/python/l515.py`, `l515_windows.py`, `scripts/l515_ros.py`, `Archive/L515.py`), the
  placeholder launch files in `legacy/launch/`, and the root tools `move_to_pose.py`, `Get_Sample_Image.py`, plus
  `view_pose.py`, `go_to_joints.py`, `cartesian_diag.py`, `send_test_cmd`. For each: who imports or launches it
  (`grep`), and your recommendation (keep, merge into X, delete). Write it to `docs/dead_code.md` and stop.

---

## 4. Order and dependencies

```
PHASE S (first):  S0 → S1 → S2 → S3 → S4 ─┐
                               S2 → S5 ───┼→ S6 → S7 → S8 → S9 → S10 → S11 (person)     S12 optional
Phase 0:          P0.1 → P0.2 → P0.3 → P0.4 → P0.5 → P0.6   (P0.1–P0.4 may run in parallel with S1–S5;
                                                           their tests then run inside the client environment)
Phase 1:          R1, R2, R3, R6, R7 (independent, any order) → R4 → R5
Phase 2:          M1 → M2 → M3 → M4 → M5 → M6          M7 after S8;  M8, M9 independent
                  R8 after M4      R9 after M4 + M5 + S11      R10 any time (investigation only)
```

Phase S changes only the install, not the runtime code (except the S5 lazy import and `bootstrap_env()` change), so
it may start before the `TODO.md` hardware check. Do not start Phase 1 or 2 until the person confirms that the
hardware check (LLM cropping, task 6) is done or explicitly postponed, so refactor changes do not mix with that
validation.

## 5. Baseline numbers (fill in from P0.5)

| Step | Before (s) | After (s) | Task |
|---|---|---|---|
| LLM crop | | | R6 |
| Segmentation | | | R1 |
| Upload + inference + download | | | R2, R3, R4 |
| Draw views | | | R4, R5 |
| Preview plan | | | R9 |
| Full pick (approve → retreat done) | | | R9 |
| First capture after server start | | | R2 |

Install (fill in from S0 and S11):

| Measure | Old path (setup.py, apt + venv) | New path (pixi) |
|---|---|---|
| Fresh WSL2 → `doctor` all PASS (minutes) | | |
| Workspace build, wall time / peak RAM (`GUNGNIR_JOBS=2`) | | |
| Machines tried / machines that succeeded | | |
