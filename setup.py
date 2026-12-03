#!/usr/bin/env python3
"""Cross-platform project installer for Contact-GraspNet and the L515 wrapper.

Run from the project folder. The installer reuses an active environment, detects a
project-local .venv/ or venv/, or creates .venv/ automatically when needed:

    python setup.py                      # install dependencies, setup RealSense, then verify
    python setup.py --skip-realsense     # dependencies and verification only
    python setup.py --skip-verify        # install without final smoke tests
    python setup.py --skip-tf-ops        # skip the TensorFlow CUDA-op build (Jetson) / check and rebuild (x86-64 GPU PC)
    python setup.py --skip-ros-setup      # skip automatic apt-based ROS setup (advanced)
    python setup.py --skip-ros-build     # skip building the ROS 2 workspace (ws_fanuc) with colcon
    python setup.py --skip-rosdep        # build the workspace without running rosdep first
    python setup.py --clean-ros-build    # delete ws_fanuc/build, install and log, then build from scratch
    python setup.py --force-ros-build    # build the workspace even on an ARM64 (Jetson) computer
    python setup.py --skip-llm           # do not build llama-server / download Gemma 4 for LLM cropping

Segmentation in Gungnir_Client.py uses FastSAM (Ultralytics). Its weights are downloaded
automatically the first time the client runs, so this installer has no checkpoint step; the
first run therefore needs internet access, or FastSAM-s.pt must be placed next to the client.

Optional platform-specific dependency files are supported:
    requirements-windows.txt / constraints-windows.txt
    requirements-linux.txt   / constraints-linux.txt
If absent, requirements.txt is used. On Ubuntu 22.04 the installer selects ROS 2 Humble; on
Ubuntu 24.04 it selects ROS 2 Jazzy, and installs the runtime modules used by Gungnir.
Jetson-specific TensorFlow/CUDA wheels should not be
listed in a Windows requirements file. Native L515 compilation also requires the driver's
IntelRealsense_Driver/setup.py to support the current operating system and compiler.

AI use: Originally written by Claude (Anthropic; Claude Sonnet 5.5 via claude.ai), October 2026,
as install.py: venv-aware installer, Jetson GPU TensorFlow/PyTorch handling, tf-keras install and
GPU checks. Claude checked only its syntax. Later edited by the author; parts such as
build_contact_graspnet_tfops() were not written by Claude in this conversation, so disclose
their source separately.
Virtual-environment auto-detection, creation, and interpreter re-execution were added with
ChatGPT (OpenAI), November 2026. ROS 2 apt installation detection, environment sourcing,
ROS Python verification, and ROS-compatible virtual-environment configuration were also
added with ChatGPT (OpenAI), November 2026. Existing installer functionality was retained.
Claude (Anthropic; Claude Sonnet 5.5 via claude.ai), November 2026, later removed the unused
--skip-sam2 option and the SAM 2.1 checkpoint paragraph from this docstring (the client uses
FastSAM, and no checkpoint download code existed), and extended verify_ros2_python() so it also
runs a cv_bridge image conversion and reports the NumPy version, to catch a NumPy 2.x / apt
cv_bridge mismatch. Claude checked only the syntax of that edit; it has not been run on a real
machine.
Claude (Anthropic; Claude Sonnet 5.5 via claude.ai), November 2026, added build_ros_workspace() and its helpers
(ros_build_env(), run_build_step(), ensure_ros_build_tools(), verify_ros_workspace()) and the --skip-ros-build,
--skip-rosdep, --clean-ros-build and --force-ros-build options. The installer now runs rosdep and
`colcon build --symlink-install` on ws_fanuc with the project venv removed from PATH, then checks that ROS finds
the gungnir package. Claude checked these additions with py_compile under Python 3.10 and 3.12 and ran them against
stand-ins for apt, rosdep and colcon (command order, flags, failure handling, the venv PATH clean-up, and the
main() branching). They have NOT been run with the real apt, rosdep, colcon or ROS 2, and the rest of setup.py was
not re-run.
Claude (Anthropic; Claude Opus 5.5 via claude.ai), December 2026, added the x86-64 GPU-server setup so an ordinary
Linux or WSL2 PC with an NVIDIA GPU can run ContactGraspnet_Server.py: the X86_64_LINUX, TF_OPS_ROOT, COMPILE_TF_OPS
and TF_OPS_CHECK constants; has_nvidia_gpu(), gpu_summary(), is_wsl(), pip_cuda_lib_dirs(), tf_gpu_env(),
pip_cuda_release(), nvcc_release(), find_cuda_toolkit(), print_cuda_toolkit_help() and prepare_x86_gpu_server();
the call to it in main(); the grasp-server checks in verify(); and the wider --skip-tf-ops meaning. The steps follow
the manual setup that the author completed successfully on RyansW-Station (WSL2, RTX A2000 Laptop GPU) on
2026-12-02: tf-keras, pip's CUDA 12 folders on LD_LIBRARY_PATH, and compile_tf_ops.sh with a matching CUDA toolkit.
Claude checked the new code with py_compile and ran its helpers against stand-ins (a fake site-packages tree, fake
nvidia-smi and nvcc programs, and stubbed pip/subprocess calls for each branch of prepare_x86_gpu_server()). The
author's first real run (2026-12-02) showed that TF_OPS_CHECK wrongly pinned the CPU-only 3d_interpolation operator
to the GPU; Claude then moved that operator to the CPU in the check (not yet re-run by the author).
Claude (Anthropic; Claude Opus 5.5 via claude.ai), December 2026, also added START_LLM_SERVER, prepare_llm_server(),
its call in main() on x86-64 Linux, the --skip-llm option and the openai check in verify(), so a client PC gets the
Gemma 4 llama-server for LLM cropping. Checked with py_compile and stand-ins only; not yet run by the author.
Reviewed and tested by: Ryan Poliquin (everything except the December 2026 x86-64 GPU-server additions above,
which have not yet been reviewed or tested by the author)
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import platform
import re  # reads the CUDA release ("12.9") out of `nvcc --version` (x86-64 GPU-server setup)
import subprocess
import sys
import sysconfig  # sysconfig.get_paths()["purelib"]: the venv's site-packages folder (x86-64 GPU-server setup)
import tempfile
from pathlib import Path
import shlex
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parent
PY = sys.executable  # refreshed automatically after re-executing inside the selected environment
REALSENSE_SETUP = ROOT / "IntelRealsense_Driver" / "setup.py"
REQUIREMENTS = ROOT / "requirements.txt"
CONSTRAINTS = ROOT / "constraints.txt"
SYSTEM = platform.system()
IS_WINDOWS = SYSTEM == "Windows"
IS_LINUX = SYSTEM == "Linux"

# ROS 2 binary packages are mapped to their supported Ubuntu LTS releases.
ROS_DISTRO_BY_UBUNTU = {"jammy": "humble", "noble": "jazzy"}
# Required ROS packages: core Python API/CLI, launch support, messages, and cv_bridge.
ROS_PACKAGE_SUFFIXES = ("ros-base", "ros2launch", "sensor-msgs", "cv-bridge")
# Required to create the project venv on fresh Ubuntu installations.
ROS_SYSTEM_PACKAGES = ("python3-venv",)
# Official ROS package repository and signing key used by the Ubuntu deb installation instructions.
ROS_APT_REPOSITORY = "http://packages.ros.org/ros2/ubuntu"
ROS_APT_KEY_URL = "https://raw.githubusercontent.com/ros/rosdistro/master/ros.key"
ROS_APT_KEYRING = Path("/usr/share/keyrings/ros-archive-keyring.gpg")
# The ROS 2 workspace that contains the gungnir package (launch files, the Gungnir client, the l515 camera node
# and the FANUC/MoveIt packages). build_ros_workspace() builds it with colcon.
ROS_WORKSPACE = ROOT / "ws_fanuc"
# apt packages needed only to BUILD that workspace: colcon (the build tool), rosdep (installs the system packages
# that each ROS package declares in its package.xml) and the C/C++ compiler toolchain.
ROS_BUILD_PACKAGES = ("python3-colcon-common-extensions", "python3-rosdep", "build-essential")
# `rosdep init` creates this file; if it exists, rosdep has already been initialised on this computer.
ROSDEP_SOURCES_LIST = Path("/etc/ros/rosdep/sources.list.d/20-default.list")
# The three folders colcon generates inside a workspace. --clean-ros-build deletes exactly these.
ROS_GENERATED_DIRS = ("build", "install", "log")

# CUDA 13.2 PyTorch builds. On JetPack 7.2 a plain `pip install torch` can give a build that
# does not run on Orin, so Jetson installs come from this index and are verified by running a kernel.
TORCH_INDEX = "https://download.pytorch.org/whl/cu132"

AARCH64_LINUX = IS_LINUX and platform.machine().lower() in ("aarch64", "arm64")
# An ordinary 64-bit Intel/AMD PC running Linux (including WSL2). With an NVIDIA GPU it can be the grasp server.
X86_64_LINUX = IS_LINUX and platform.machine().lower() in ("x86_64", "amd64")
# Contact-GraspNet's three PointNet++ TensorFlow operators (custom CUDA/C++ code). On the Jetson they are built as
# tf_*_so.so; on any other machine compile_tf_ops.sh saves them as tf_*_so_<machine>.so (e.g. ..._x86_64.so), and
# the loaders tf_sampling.py / tf_grouping.py / tf_interpolate.py pick the file that matches the machine.
TF_OPS_ROOT = ROOT / "contact_graspnet" / "pointnet2" / "tf_ops"
# The build script used on x86-64 (it detects the GPU architecture and names the output files by machine).
COMPILE_TF_OPS = ROOT / "compile_tf_ops.sh"
# Builds llama.cpp's llama-server and downloads the Gemma 4 model that LLM.py uses for capture-time cropping
# (`--install-only` does just that, without starting the server).
START_LLM_SERVER = ROOT / "start_llm_server.py"

# Loads the three operators through the repo's own Python wrappers (so the machine-specific file is chosen exactly
# as the server will choose it) and RUNS each one on the GPU inside a TensorFlow 1 session. Running matters:
# building the graph alone would succeed even if the GPU kernels were broken.
# The tf_ops folder is passed as the first command-line argument (sys.argv[1]).
TF_OPS_CHECK = """
import os, sys
import numpy as np
ops_dir = sys.argv[1]
# Make the three wrapper modules importable (each lives in its own sub-folder).
for sub in ("sampling", "grouping", "3d_interpolation"):
    sys.path.insert(0, os.path.join(ops_dir, sub))
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()  # TF1 graph mode, as Contact-GraspNet uses
from tf_sampling import farthest_point_sample, gather_point
from tf_grouping import query_ball_point, group_point
from tf_interpolate import three_nn, three_interpolate
# sampling and grouping have CUDA kernels: pin them to the GPU so a broken GPU build is caught.
with tf.device("/GPU:0"):
    xyz = tf.constant(np.random.rand(2, 1024, 3).astype(np.float32))       # 2 clouds of 1024 random points
    new_xyz = gather_point(xyz, farthest_point_sample(128, xyz))           # sampling: pick 128 spread-out points
    idx, _ = query_ball_point(0.3, 16, xyz, new_xyz)                       # grouping: 16 neighbours per point
    grouped = group_point(xyz, idx)
# 3d_interpolation registers CPU kernels only (it has no .cu file), so it runs on the CPU, exactly as in the real
# model. Pinning it to the GPU fails with "no supported kernel for GPU devices", even when the build is fine.
with tf.device("/CPU:0"):
    dist, nn_idx = three_nn(xyz, new_xyz)                                  # interpolation: 3 nearest neighbours
    feats = tf.constant(np.random.rand(2, 128, 8).astype(np.float32))
    interp = three_interpolate(feats, nn_idx, tf.ones_like(dist) / 3.0)
config = tf.ConfigProto()
config.gpu_options.allow_growth = True  # take GPU memory only as needed (small GPUs, shared with other programs)
with tf.Session(config=config) as session:
    a, b, c = session.run([new_xyz, grouped, interp])
print("sampling", a.shape, "| grouping", b.shape, "| interpolate", c.shape)
"""

TF_CHECK = """
import math, sys
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print('TensorFlow', tf.__version__, '| built with CUDA:', tf.test.is_built_with_cuda(), '| GPUs:', gpus)
if not gpus:
    sys.exit(1)
with tf.device('/GPU:0'):
    x = tf.random.normal([1024, 1024])
    y = float(tf.reduce_sum(x @ x))
print('GPU matmul sum =', y)
sys.exit(0 if math.isfinite(y) else 1)
"""

TORCH_CHECK = """
import math, sys
import torch
print('torch', torch.__version__, '| compiled arches:', torch.cuda.get_arch_list())
if not torch.cuda.is_available():
    sys.exit(1)
x = torch.randn(1024, 1024, device='cuda')
y = (x @ x).sum().item()
print('GPU matmul sum =', y)
sys.exit(0 if math.isfinite(y) else 1)
"""

# Contact-GraspNet's pointnet2 code uses tf.compat.v1.layers, which exists only on legacy Keras (tf_keras).
TF_LEGACY_LAYERS_CHECK = """
import tensorflow as tf
tf.compat.v1.disable_eager_execution()
x = tf.compat.v1.placeholder(tf.float32, [None, 8, 4])
y = tf.compat.v1.layers.batch_normalization(x, training=True)
print('tf.compat.v1.layers OK:', y.name)
"""


def log(message: str) -> None:
    print(f"\n==> {message}", flush=True)


def run(command: list, **kwargs) -> subprocess.CompletedProcess:
    command = [str(part) for part in command]
    print("    $", " ".join(command), flush=True)
    return subprocess.run(command, check=True, **kwargs)


def pip(*args) -> None:
    run([PY, "-m", "pip", *args])


def ubuntu_release() -> tuple[str, str]:
    """Return the Ubuntu ID and codename from /etc/os-release."""
    release_file = Path("/etc/os-release")
    if not release_file.is_file():
        sys.exit("ROS 2 auto-installation requires Ubuntu with /etc/os-release.")
    values = {}
    for line in release_file.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value.strip().strip('"').strip("'")
    return values.get("ID", "").lower(), values.get("UBUNTU_CODENAME", values.get("VERSION_CODENAME", "")).lower()


def selected_ros_distro() -> tuple[str, str]:
    """Choose the ROS 2 distribution matching the Ubuntu LTS release and architecture."""
    ubuntu_id, codename = ubuntu_release()
    if ubuntu_id != "ubuntu":
        sys.exit(f"ROS 2 auto-installation currently supports Ubuntu only; detected ID={ubuntu_id!r}.")
    distro = ROS_DISTRO_BY_UBUNTU.get(codename)
    if distro is None:
        supported = ", ".join(f"{name}: ROS 2 {ros}" for name, ros in ROS_DISTRO_BY_UBUNTU.items())
        sys.exit(f"Unsupported Ubuntu release {codename!r} for automatic ROS 2 installation. Supported: {supported}.")
    current = os.environ.get("ROS_DISTRO")
    if current and current != distro:
        sys.exit(
            f"The sourced ROS_DISTRO is {current!r}, but Ubuntu {codename} maps to ROS 2 {distro!r}. "
            "Use a matching Ubuntu/ROS combination or start a clean terminal."
        )
    return codename, distro


def privileged_prefix() -> list[str]:
    """Return the command prefix needed for package-manager and system-file changes."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return []
    sudo = shutil.which("sudo")
    if sudo is None:
        sys.exit("ROS 2 installation needs administrator privileges; install sudo or rerun as root.")
    return [sudo]


def run_privileged(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run one command with administrator privileges, prompting through sudo when needed."""
    return run([*privileged_prefix(), *command], **kwargs)


def deb_package_installed(package: str) -> bool:
    """Check whether an apt package is fully installed."""
    result = subprocess.run(
        ["dpkg-query", "-W", "-f=${Status}", package],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and result.stdout.strip() == "install ok installed"


def ros_apt_repository_configured() -> bool:
    """Check the standard apt source files for an existing ROS 2 repository entry."""
    source_files = [Path("/etc/apt/sources.list")]
    source_dir = Path("/etc/apt/sources.list.d")
    if source_dir.is_dir():
        source_files.extend(source_dir.glob("*"))
    for source_file in source_files:
        try:
            if ROS_APT_REPOSITORY in source_file.read_text(errors="ignore"):
                return True
        except (OSError, IsADirectoryError):
            continue
    return False


def configure_ros_apt_repository(codename: str) -> None:
    """Add the official ROS 2 apt source if the machine does not already have it."""
    if ros_apt_repository_configured():
        log("ROS 2 apt repository already configured")
        return

    log("Configuring the official ROS 2 apt repository")
    run_privileged(["apt-get", "update"])
    run_privileged([
        "apt-get", "install", "-y",
        "curl", "ca-certificates", "gnupg", "software-properties-common",
    ])
    run_privileged(["add-apt-repository", "-y", "universe"])

    architecture = subprocess.run(
        ["dpkg", "--print-architecture"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="gungnir-ros-apt-") as temp_dir:
        temp_path = Path(temp_dir)
        key_path = temp_path / "ros-archive-keyring.gpg"
        source_path = temp_path / "ros2.list"
        urllib.request.urlretrieve(ROS_APT_KEY_URL, key_path)
        run_privileged(["install", "-D", "-m", "0644", key_path, ROS_APT_KEYRING])
        source_path.write_text(
            f"deb [arch={architecture} signed-by={ROS_APT_KEYRING}] {ROS_APT_REPOSITORY} {codename} main\n"
        )
        run_privileged([
            "install", "-D", "-m", "0644", source_path,
            "/etc/apt/sources.list.d/ros2.list",
        ])
    run_privileged(["apt-get", "update"])


def source_environment_script(script_path: Path) -> None:
    """Source a bash setup file and import its exported variables into this Python process."""
    if not script_path.is_file():
        sys.exit(f"ROS environment setup file not found: {script_path}")
    bash = shutil.which("bash") or "/bin/bash"
    command = f"source {shlex.quote(str(script_path))} >/dev/null && env -0"
    result = subprocess.run(
        [bash, "-c", command],
        env=os.environ.copy(),
        check=True,
        capture_output=True,
    )
    for entry in result.stdout.split(b"\0"):
        if b"=" not in entry:
            continue
        key, value = entry.split(b"=", 1)
        os.environ[os.fsdecode(key)] = os.fsdecode(value)


def ensure_ros2_installation() -> str:
    """Install the ROS runtime packages required by Gungnir, then source the ROS environment."""
    if not IS_LINUX:
        log("Skipping apt-based ROS 2 setup: this installer is not running on Linux")
        return ""

    codename, distro = selected_ros_distro()
    setup_script = Path("/opt/ros") / distro / "setup.bash"
    packages = [f"ros-{distro}-{suffix}" for suffix in ROS_PACKAGE_SUFFIXES]
    packages.extend(ROS_SYSTEM_PACKAGES)
    missing = [package for package in packages if not deb_package_installed(package)]

    if not setup_script.is_file() or missing:
        if missing:
            log(f"ROS 2 {distro} is missing required packages: {', '.join(missing)}")
        else:
            log(f"ROS 2 {distro} setup file is missing; installing the required runtime")
        configure_ros_apt_repository(codename)
        run_privileged(["apt-get", "install", "-y", *packages])

    if not setup_script.is_file():
        sys.exit(f"ROS 2 installation did not create the expected setup file: {setup_script}")

    current = os.environ.get("ROS_DISTRO")
    if current and current != distro:
        sys.exit(f"ROS_DISTRO={current!r} does not match the installed ROS 2 distribution {distro!r}.")
    if not current:
        log(f"Sourcing ROS 2 {distro} environment for setup.py and its child processes")
        source_environment_script(setup_script)

    overlay = os.environ.get("GUNGNIR_ROS_OVERLAY")
    if overlay:
        overlay_path = Path(overlay).expanduser().resolve()
        log(f"Sourcing user ROS workspace overlay: {overlay_path}")
        source_environment_script(overlay_path)

    return distro


def verify_ros2_python() -> None:
    """Verify the selected project interpreter can import AND use the ROS modules used by the client.

    Importing cv_bridge is not a sufficient test. Ubuntu's apt cv_bridge contains compiled code built
    against Ubuntu's NumPy 1.x. If pip installed NumPy 2.x into the venv, that NumPy shadows the system
    one (the venv sees system site-packages) and the compiled part fails. Converting an image
    between two encodings (rgb8 -> bgr8) runs that compiled code, so this check exercises it.
    """
    code = """
import numpy as np
import rclpy
from sensor_msgs.msg import CameraInfo, Image
from cv_bridge import CvBridge
print('numpy:', np.__version__, np.__file__)
print('rclpy:', rclpy.__file__)
print('sensor_msgs:', Image.__module__)
print('cv_bridge:', CvBridge.__module__)
# Round trip a tiny image through cv_bridge. Asking for a DIFFERENT encoding (bgr8) than the message
# holds (rgb8) forces cv_bridge to run its compiled colour-conversion code, not just copy the array.
bridge = CvBridge()
message = bridge.cv2_to_imgmsg(np.zeros((4, 4, 3), np.uint8), encoding='rgb8')
converted = bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
assert converted.shape == (4, 4, 3), converted.shape
print('cv_bridge image conversion: OK')
"""
    log("Verifying ROS 2 imports and cv_bridge conversion in the project Python environment")
    result = subprocess.run([PY, "-c", code], env=os.environ.copy(), text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="", flush=True)
    if result.returncode != 0:
        if result.stderr:
            print(result.stderr, file=sys.stderr, flush=True)
        sys.exit(
            "ROS 2 Python imports or the cv_bridge conversion test failed inside the selected virtual environment. "
            "The venv must use the same Python minor version as the apt-installed ROS distribution, "
            "and the /opt/ros/<distro>/setup.bash environment must be sourced. "
            "If the error above mentions NumPy 1.x / NumPy 2.x (or _ARRAY_API), pip installed NumPy 2.x "
            "over Ubuntu's NumPy 1.x that the apt cv_bridge was built against: add `numpy<2` to "
            "constraints-linux.txt (or requirements-linux.txt) and run setup.py again."
        )


# ======================================================================================================
# NOT a stand-alone script. This is "Edit 4" for setup.py: paste everything below this banner into setup.py,
# directly AFTER the end of verify_ros2_python() and BEFORE `def is_installed(`.
#
# AI use: written by Claude (Anthropic; Claude Sonnet 5.5 via claude.ai), November 2026, at the author's request
# to make setup.py build the ROS 2 workspace ws_fanuc automatically. Claude checked it with py_compile under
# Python 3.10 and 3.12 and ran it against stand-ins for apt, rosdep and colcon (command order, flags, failure
# handling, removal of the venv from PATH, and the execute-bit fix for symlink-installed programs, which Claude
# added after the author's launch failed with "executable 'sim_gripper_stub.py' not found on the libexec
# directory"), and the ROSDEP_SKIP_KEYS list, added after `rosdep install` failed with "Cannot locate rosdep
# definition for [fanuc_crx_description]". Claude reproduced that exact error with the real rosdep 0.27.0 (simulate
# mode, on a fake two-package workspace) and confirmed that --skip-keys removes it. The snippet has NOT been run with
# the real apt, colcon or ROS 2 on the author's computer.
# Reviewed and tested by: not yet reviewed or tested by the author.
# ======================================================================================================


# rosdep keys that are NOT installed and NOT built, on purpose. `rosdep install` stops with "Cannot locate rosdep
# definition for [key]" (and installs nothing) when a package.xml names a dependency that is neither a package in
# ws_fanuc/src nor a known system package. fanuc_crx_description is the FANUC robot-description package that the
# vendored FANUC driver (ws_fanuc/src/fanuc_driver) lists in its package.xml files and robot xacros, but it is not
# part of this repository. The gungnir package does not use it: it builds its robot from its own
# config/gungnir.urdf.xacro and config/robots/crx30ia_urdf_macro.xacro. If rosdep reports another unknown key
# that you do not need, add its name here.
ROSDEP_SKIP_KEYS = ("fanuc_crx_description",)


def ros_build_env() -> dict:
    """Return the environment for rosdep and colcon: the sourced ROS 2 environment WITHOUT the project venv.

    Why the venv must be hidden: setup.py runs inside .venv/, so .venv/bin is first on PATH. If colcon ran with
    that PATH, CMake and the `#!/usr/bin/env python3` line of every Python script the build installs would
    resolve to the venv's interpreter instead of /usr/bin/python3. ROS 2 binary packages are built for the
    system Python, so the workspace has to be built with the system Python on PATH.
    """
    env = os.environ.copy()
    # The venv bin/ folders to remove from PATH. sys.prefix differs from sys.base_prefix only inside a venv, so
    # that is the venv this process runs in; VIRTUAL_ENV is the venv the user's shell activated, if any.
    venv_bins = set()
    if sys.prefix != sys.base_prefix:
        venv_bins.add(os.path.realpath(os.path.join(sys.prefix, "bin")))
    activated = env.pop("VIRTUAL_ENV", None)  # pop() also removes the variable from the child's environment
    if activated:
        venv_bins.add(os.path.realpath(os.path.join(activated, "bin")))
    # Keep every PATH entry except those folders. realpath() makes "/a/.venv/bin" and "/a/./.venv/bin" equal.
    kept = [entry for entry in env.get("PATH", "").split(os.pathsep)
            if entry and os.path.realpath(entry) not in venv_bins]
    env["PATH"] = os.pathsep.join(kept)
    # PYTHONHOME would force one interpreter's library folder onto every Python child process; never wanted.
    env.pop("PYTHONHOME", None)
    return env


def run_build_step(description: str, hint: str, command: list, **kwargs) -> None:
    """Run one build command. If it fails, stop the whole installer with a message saying what to try next."""
    try:
        run(command, **kwargs)  # run() prints the command first, so the log shows exactly what was executed
    except subprocess.CalledProcessError as exc:
        sys.exit(f"\n{description} failed (exit code {exc.returncode}). {hint}")


def ensure_ros_build_tools(codename: str) -> None:
    """Install colcon, rosdep and a compiler through apt, but only the ones that are missing."""
    missing = [package for package in ROS_BUILD_PACKAGES if not deb_package_installed(package)]
    if not missing:
        return
    log(f"Installing ROS 2 build tools: {', '.join(missing)}")
    # colcon is served by the ROS apt repository; this call returns at once if that repository is already set up.
    configure_ros_apt_repository(codename)
    # Refresh the package lists first: on a fresh Ubuntu/WSL image they are often empty or stale.
    run_privileged(["apt-get", "update"])
    run_privileged(["apt-get", "install", "-y", *missing])


def make_installed_programs_executable(prefix: Path) -> None:
    """Give the execute bit to every program that `colcon build --symlink-install` linked into lib/gungnir.

    Why this is needed: `install(PROGRAMS ...)` in CMakeLists.txt copies a file AND sets its execute bit in a
    normal build, but with --symlink-install it only creates a symbolic link, so the installed program is exactly
    as executable as the file in src/. A script committed to git without the execute bit then makes
    `ros2 launch` fail with "executable '...' not found on the libexec directory".
    Everything in lib/gungnir is, by definition, a program the package wants to be runnable, so fixing the
    permission of the file each link points to is safe. Files in src/ that are NOT installed are never touched.

    prefix: the package's install folder, e.g. .../ws_fanuc/install/gungnir (from `ros2 pkg prefix gungnir`).
    """
    libexec = prefix / "lib" / "gungnir"
    if not libexec.is_dir():
        return  # a package without installed programs: nothing to do
    fixed = []
    for entry in sorted(libexec.iterdir()):
        # is_file() follows symbolic links: it is False for sub-folders and for links whose target is missing.
        # os.access(..., X_OK) asks whether the current user may execute it (False for a 644 file).
        if not entry.is_file() or os.access(entry, os.X_OK):
            continue
        # resolve() follows the link to the real file (in src/ for a symlink install).
        target = entry.resolve()
        try:
            # Add the execute bit for owner, group and others on top of the existing permissions (644 -> 755).
            target.chmod(target.stat().st_mode | 0o111)
            fixed.append(target.name)
        except OSError as exc:
            print(f"    WARNING: could not make {target} executable ({exc}). Run: chmod +x {target}")
    if fixed:
        print(f"    Made {len(fixed)} installed program(s) executable: {', '.join(fixed)}")
        print("    Their files in src/ had no execute bit, which a symlink install needs. Git now shows a mode "
              "change: commit it so a fresh clone needs no fix.")


def verify_ros_workspace(ros_setup: Path, env: dict) -> None:
    """After the build: check ROS can find the gungnir package, and that the launch file follows the source.

    ros_setup: the /opt/ros/<distro>/setup.bash file. env: the environment from ros_build_env().
    """
    install_setup = ROS_WORKSPACE / "install" / "setup.bash"
    if not install_setup.is_file():
        sys.exit(f"colcon finished, but {install_setup} was not created, so the workspace cannot be sourced.")
    log("Checking the built workspace")
    # A new bash sources the two setup files in the order a user would, then asks ROS where `gungnir` is.
    # (Sourcing happens in bash because setup.bash files are shell scripts; Python cannot source them.)
    shell_command = (f"source {shlex.quote(str(ros_setup))} && source {shlex.quote(str(install_setup))} "
                     "&& ros2 pkg prefix gungnir")
    bash = shutil.which("bash") or "/bin/bash"
    result = subprocess.run([bash, "-c", shell_command], env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr, flush=True)
        sys.exit("ROS cannot find the package 'gungnir' after the build. Check that "
                 f"{ROS_WORKSPACE / 'src' / 'gungnir' / 'package.xml'} exists and that colcon listed gungnir "
                 "in its summary above.")
    # `ros2 pkg prefix` prints the install folder of the package, e.g. .../ws_fanuc/install/gungnir.
    prefix = Path(result.stdout.strip().splitlines()[-1])
    print(f"    ros2 pkg prefix gungnir: {prefix}")
    # Fix scripts that were linked into lib/gungnir without the execute bit (see the function's docstring).
    make_installed_programs_executable(prefix)

    # The launch file that `ros2 launch` runs is the installed one. With --symlink-install it is a link to the
    # file in src/, so edits take effect at once. A plain copy goes stale after every edit until the next build:
    # this is what made an old launch file run in the author's first test.
    installed_launch = prefix / "share" / "gungnir" / "launch" / "gungnir.full.launch.py"
    source_launch = ROS_WORKSPACE / "src" / "gungnir" / "launch" / "gungnir.full.launch.py"
    if installed_launch.is_file() and source_launch.is_file():
        if installed_launch.resolve() == source_launch.resolve():
            print("    gungnir.full.launch.py: installed as a link to src/ (edits apply without rebuilding): OK")
        else:
            print("    WARNING: the installed gungnir.full.launch.py is a COPY, not a link to src/, so edits to "
                  "it are ignored until the next colcon build. Run setup.py again with --clean-ros-build.")
    else:
        print("    NOTE: gungnir.full.launch.py was not found both in src/ and under share/gungnir/launch/; "
              "check that the package installs its launch/ folder.")
    # The launch file looks for the client in src/gungnir/scripts, so report whether it is there.
    client = ROS_WORKSPACE / "src" / "gungnir" / "scripts" / "Gungnir_Client_ROS2.py"
    print(f"    Gungnir client script: {'found' if client.is_file() else 'NOT FOUND'} ({client})")


def build_ros_workspace(clean: bool, use_rosdep: bool) -> None:
    """Build ws_fanuc with colcon so that `ros2 launch gungnir gungnir.full.launch.py ...` works afterwards.

    clean:      delete the workspace's build/, install/ and log/ folders first (a from-scratch build).
    use_rosdep: install the system packages the workspace's package.xml files declare, before building.
    """
    codename, distro = selected_ros_distro()  # e.g. ("jammy", "humble"); stops with a message if unsupported
    ros_setup = Path("/opt/ros") / distro / "setup.bash"
    if not (ROS_WORKSPACE / "src").is_dir():
        sys.exit(f"ROS workspace sources not found: {ROS_WORKSPACE / 'src'}. Run setup.py from the repository "
                 "root, or pass --skip-ros-build.")

    log(f"Building the ROS 2 {distro} workspace {ROS_WORKSPACE}")
    ensure_ros_build_tools(codename)
    env = ros_build_env()
    # Building a workspace while ITS OWN install/ is already sourced can pick up stale packages. Warn, don't stop.
    if str(ROS_WORKSPACE / "install") in env.get("AMENT_PREFIX_PATH", ""):
        print("WARNING: this terminal already has ws_fanuc/install sourced. For a clean build, open a new "
              "terminal where only /opt/ros/<distro>/setup.bash was sourced, then run setup.py again.")

    if clean:
        # Delete only the three folders colcon generates, never anything else in the workspace.
        for name in ROS_GENERATED_DIRS:
            target = ROS_WORKSPACE / name
            if target.is_dir():
                print(f"    Deleting {target}")
                shutil.rmtree(target)

    if use_rosdep:
        # One-time setup of rosdep on this computer; it writes into /etc, hence the administrator rights.
        if not ROSDEP_SOURCES_LIST.is_file():
            run_build_step("`rosdep init`", "Check the internet connection (it downloads from GitHub) and try again.",
                           [*privileged_prefix(), "rosdep", "init"])
        # Download the current package database. This must run as the normal user, NOT through sudo.
        run_build_step("`rosdep update`", "Check the internet connection and try again.",
                       ["rosdep", "update", "--rosdistro", distro], env=env)
        # Install every system dependency declared by the packages in src/. --ignore-src skips dependencies that
        # are themselves packages in this workspace; rosdep asks sudo for the password when it needs it.
        # --skip-keys takes ONE argument: the keys separated by spaces. A skipped key that no package uses is harmless.
        run_build_step("`rosdep install`",
                       "A dependency could not be installed (see the message above). If it says 'Cannot locate "
                       "rosdep definition for [name]' and you do not need that package, add the name to "
                       "ROSDEP_SKIP_KEYS in setup.py. To build anyway, run setup.py again with --skip-rosdep.",
                       ["rosdep", "install", "--from-paths", "src", "--ignore-src", "--rosdistro", distro,
                        "--skip-keys", " ".join(ROSDEP_SKIP_KEYS), "-y"],
                       cwd=ROS_WORKSPACE, env=env)

    # --symlink-install links launch files and scripts into install/ instead of copying them, so an edit in
    # src/ is seen by `ros2 launch` without building again.
    run_build_step("`colcon build`", "Read the compiler errors above, fix them, and run setup.py again "
                                     "(add --clean-ros-build if the build folders look stale).",
                   ["colcon", "build", "--symlink-install"], cwd=ROS_WORKSPACE, env=env)

    verify_ros_workspace(ros_setup, env)
    log("ROS workspace built")
    print("    To use it, open a NEW terminal (no need to activate .venv) and run:")
    print(f"        source {ros_setup}")
    print(f"        source {ROS_WORKSPACE / 'install' / 'setup.bash'}")
    print("        ros2 launch gungnir gungnir.full.launch.py mode:=sim camera:=sim grasp_server:=<gpu ip address>")


def is_installed(distribution: str) -> bool:
    try:
        metadata.version(distribution)
        return True
    except metadata.PackageNotFoundError:
        return False


def venv_python(environment_dir: Path) -> Path:
    """Return the Python executable inside a virtual environment."""
    if IS_WINDOWS:
        return environment_dir / "Scripts" / "python.exe"
    return environment_dir / "bin" / "python"


def is_usable_venv(environment_dir: Path) -> bool:
    """Check for the interpreter and configuration file that identify a venv."""
    return (environment_dir / "pyvenv.cfg").is_file() and venv_python(environment_dir).is_file()


def enable_system_site_packages(environment_dir: Path) -> bool:
    """Expose apt-installed Python modules to the venv, as required by ROS 2 binary packages."""
    if not IS_LINUX:
        return False
    config_path = environment_dir / "pyvenv.cfg"
    if not config_path.is_file():
        return False
    lines = config_path.read_text().splitlines()
    updated = []
    changed = False
    found_setting = False
    for line in lines:
        if line.strip().lower().startswith("include-system-site-packages"):
            updated.append("include-system-site-packages = true")
            found_setting = True
            changed = changed or line.split("=", 1)[-1].strip().lower() != "true"
        else:
            updated.append(line)
    if not found_setting:
        updated.append("include-system-site-packages = true")
        changed = True
    if changed:
        config_path.write_text("\n".join(updated) + "\n")
        log(f"Enabled Ubuntu system Python packages for ROS 2 in {environment_dir}")
    return changed


def activate_and_reexec(environment_dir: Path, interpreter: Path) -> None:
    """Re-launch this installer using the selected environment's interpreter.

    A child Python process cannot activate the parent terminal session. Re-executing
    this script with the environment's Python provides the same effect for this
    installer and all of the subprocesses it starts.
    """
    environment_dir = environment_dir.resolve()
    interpreter = Path(os.path.abspath(interpreter))  # Preserve venv Python symlinks.
    scripts_dir = environment_dir / ("Scripts" if IS_WINDOWS else "bin")

    child_env = os.environ.copy()
    child_env["VIRTUAL_ENV"] = str(environment_dir)
    child_env.pop("PYTHONHOME", None)
    child_env["PATH"] = str(scripts_dir) + os.pathsep + child_env.get("PATH", "")

    log(f"Starting setup.py with virtual environment: {environment_dir}")
    os.execve(
        str(interpreter),
        [str(interpreter), str(Path(__file__).resolve()), *sys.argv[1:]],
        child_env,
    )


def ensure_venv_and_reexec() -> None:
    """Use an active/project virtual environment, or create .venv/ if none exists."""
    # A currently running PEP 405 virtual environment always takes precedence.
    if sys.prefix != sys.base_prefix:
        log(f"Using active virtual environment: {sys.prefix}")
        if enable_system_site_packages(Path(sys.prefix)):
            child_env = os.environ.copy()
            os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], child_env)
        return

    # Respect an active Conda environment when this interpreter belongs to it.
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix and Path(conda_prefix).resolve() == Path(sys.prefix).resolve():
        log(f"Using active Conda environment: {conda_prefix}")
        return

    # An activated environment may be present in the shell even when the user
    # explicitly invoked /usr/bin/python3 instead of the environment's Python.
    requested_environment = os.environ.get("VIRTUAL_ENV")
    if requested_environment:
        environment_dir = Path(requested_environment).expanduser()
        interpreter = venv_python(environment_dir)
        if is_usable_venv(environment_dir):
            enable_system_site_packages(environment_dir)
            activate_and_reexec(environment_dir, interpreter)
        print(
            f"WARNING: VIRTUAL_ENV points to an environment without Python: {environment_dir}",
            flush=True,
        )

    # Reuse a conventional environment already present in the project directory.
    for environment_dir in (ROOT / ".venv", ROOT / "venv"):
        interpreter = venv_python(environment_dir)
        if is_usable_venv(environment_dir):
            enable_system_site_packages(environment_dir)
            activate_and_reexec(environment_dir, interpreter)

    # No usable environment was found, so create the project's default .venv/.
    environment_dir = ROOT / ".venv"
    if environment_dir.exists():
        sys.exit(
            f"Cannot create a virtual environment because {environment_dir} already exists "
            "but does not contain a usable Python interpreter. Remove or rename that directory, "
            "then run setup.py again."
        )

    log(f"No virtual environment found; creating {environment_dir}")
    try:
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", str(environment_dir)] if IS_LINUX
            else [sys.executable, "-m", "venv", str(environment_dir)],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        sys.exit(
            "Virtual environment creation failed. On Ubuntu/Debian, install the venv support "
            "package (for example, `sudo apt install python3-venv`) and run setup.py again. "
            f"Underlying exit code: {exc.returncode}"
        )

    interpreter = venv_python(environment_dir)
    if not is_usable_venv(environment_dir):
        sys.exit(f"Virtual environment creation did not produce a usable environment: {environment_dir}")

    enable_system_site_packages(environment_dir)
    activate_and_reexec(environment_dir, interpreter)


def platform_dependency_files() -> tuple[Path, Path | None]:
    """Choose platform-specific requirements/constraints when supplied."""
    suffix = "windows" if IS_WINDOWS else "linux" if IS_LINUX else platform.system().lower()
    platform_requirements = ROOT / f"requirements-{suffix}.txt"
    platform_constraints = ROOT / f"constraints-{suffix}.txt"
    requirements = platform_requirements if platform_requirements.is_file() else REQUIREMENTS
    constraints = platform_constraints if platform_constraints.is_file() else CONSTRAINTS

    if not requirements.is_file():
        sys.exit(f"Missing requirements file: {requirements}")
    if IS_WINDOWS and requirements == REQUIREMENTS:
        print(
            "\nWARNING: requirements-windows.txt was not found, so requirements.txt will be used.\n"
            "If requirements.txt contains Jetson/Linux-only wheels or packages, create a separate\n"
            "requirements-windows.txt for Windows (recommended)."
        )
    # Do not force Linux/Jetson constraints onto Windows.
    if IS_WINDOWS and constraints == CONSTRAINTS and not (ROOT / "constraints-windows.txt").is_file():
        constraints = None
    elif not constraints.is_file():
        constraints = None
    return requirements, constraints


def warn_if_system_site_packages() -> None:
    try:
        lines = (Path(sys.prefix) / "pyvenv.cfg").read_text().splitlines()
    except OSError:
        return
    if any(line.replace(" ", "").lower() == "include-system-site-packages=true" for line in lines):
        print(
            "\nNOTE: this venv has include-system-site-packages = true, so Ubuntu's apt builds of\n"
            "numpy/scipy/pandas/matplotlib are visible and `pip check` may report their metadata.\n"
            "requirements.txt uses minimum versions so the venv still gets its own copies. Setting\n"
            "the option to false is cleaner if you don't need JetPack's system Python modules."
        )


def torch_gpu_ok() -> bool:
    """True if PyTorch imports and runs a finite matmul on the GPU.

    Deliberately not an arch-list check: a wheel built for sm_80 runs on Orin (sm_87), because
    cubins are compatible within the same major architecture.
    """
    result = subprocess.run([PY, "-c", TORCH_CHECK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0


def prepare_jetson() -> None:
    """Jetson Orin: replace CPU-only TensorFlow and make sure PyTorch runs on the GPU."""
    log("Preparing Jetson Orin (aarch64 Linux)")
    try:
        model = Path("/proc/device-tree/model").read_bytes().decode(errors="ignore")
    except OSError:
        model = ""
    if "orin" not in model.lower():
        print(
            f"WARNING: board model {model.strip(chr(0))!r} does not look like a Jetson Orin; "
            "the TensorFlow wheel in requirements.txt is built for Orin (sm_87) only."
        )
    if sys.version_info[:2] != (3, 12):
        sys.exit(
            "The Jetson TensorFlow wheel in requirements.txt is built for Python 3.12 (cp312); "
            f"this interpreter is {sys.version.split()[0]}."
        )

    # PyPI's aarch64 TensorFlow is CPU-only, and it shares the `tensorflow/` package directory
    # with the Jetson wheel, so it must be removed first.
    if is_installed("tensorflow"):
        log("Removing the CPU-only PyPI TensorFlow")
        pip("uninstall", "-y", "tensorflow")

    if not torch_gpu_ok():
        log("Installing CUDA 13.2 PyTorch")
        pip("install", "torch", "torchvision", "--extra-index-url", TORCH_INDEX)
        if not torch_gpu_ok():
            # PyPI can win over the extra index; force the CUDA build without touching its dependencies.
            log("PyTorch still does not run on the GPU; forcing the build from the CUDA 13.2 index")
            pip("install", "--force-reinstall", "--no-deps", "torch", "torchvision", "--index-url", TORCH_INDEX)


def build_contact_graspnet_tfops() -> None:
    """Build Contact-GraspNet TensorFlow custom ops natively for Jetson Orin."""
    if not AARCH64_LINUX:
        log("Skipping Contact-GraspNet CUDA ops: not running on ARM64 Linux")
        return

    import tensorflow as tf

    ops_root = ROOT / "contact_graspnet" / "pointnet2" / "tf_ops"
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")).resolve()
    nvcc = cuda_home / "bin" / "nvcc"
    cuda_lib = cuda_home / "targets" / "sbsa-linux" / "lib"
    tf_lib = Path(tf.__file__).resolve().parent

    if not nvcc.is_file():
        sys.exit(f"CUDA compiler not found: {nvcc}")

    if not cuda_lib.is_dir():
        sys.exit(f"CUDA library directory not found: {cuda_lib}")

    build_info = tf.sysconfig.get_build_info()
    tf_cuda = build_info.get("cuda_version", "unknown")

    log("Building Contact-GraspNet TensorFlow operators")
    print(f"    Architecture: {platform.machine()}, CUDA target: sm_87")
    print(f"    TensorFlow: {tf.__version__}, built against CUDA {tf_cuda}")
    print(f"    CUDA compiler: {nvcc}")
    print(f"    CUDA runtime directory: {cuda_lib}")

    if str(tf_cuda) != "13.2":
        print(
            "WARNING: TensorFlow's CUDA build version differs from the "
            "installed toolkit. Compilation may succeed while runtime "
            "compatibility remains unresolved."
        )

    backup_dir = ROOT.parent / "op_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)

    for name in (
            "sampling/tf_sampling_so.so",
            "grouping/tf_grouping_so.so",
            "3d_interpolation/tf_interpolate_so.so",
    ):
        original = ops_root / name
        if original.is_file():
            destination = backup_dir / original.name
            if not destination.exists():
                shutil.copy2(original, destination)
                print(f"    Backed up {original.name} to {destination}")

    env = os.environ.copy()
    env["CUDA_HOME"] = str(cuda_home)
    env["PATH"] = f"{cuda_home / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["TF_USE_LEGACY_KERAS"] = "1"
    env["LD_LIBRARY_PATH"] = ":".join(
        p for p in (
            str(tf_lib),
            str(cuda_lib),
            env.get("LD_LIBRARY_PATH", ""),
        ) if p
    )

    tf_cflags = tf.sysconfig.get_compile_flags()
    tf_lflags = tf.sysconfig.get_link_flags()
    common_flags = ["-std=c++17", *tf_cflags]
    cuda_link_flags = [
        f"-L{cuda_lib}",
        "-lcudart",
        f"-Wl,-rpath,{cuda_lib}",
        f"-Wl,-rpath,{tf_lib}",
    ]

    def compile_op(directory: Path, name: str) -> None:
        """Compile a CUDA kernel and its TensorFlow wrapper."""
        log(f"Compiling {name}")

        kernel = f"tf_{name}_g.cu"
        obj = f"tf_{name}_g.cu.o"
        wrapper = f"tf_{name}.cpp"
        output = f"tf_{name}_so.so"

        run([
            nvcc,
            "-std=c++17",
            "-arch=sm_87",
            "-c", kernel,
            "-o", obj,
            *tf_cflags,
            "-DGOOGLE_CUDA=1",
            "-Xcompiler=-fPIC",
        ], cwd=directory, env=env)

        run([
            "g++",
            "-shared",
            "-fPIC",
            *common_flags,
            f"-I{cuda_home / 'targets' / 'sbsa-linux' / 'include'}",
            f"-I{cuda_home / 'include'}",
            wrapper,
            obj,
            "-o", output,
            *tf_lflags,
            *cuda_link_flags,
        ], cwd=directory, env=env)

    compile_op(ops_root / "sampling", "sampling")
    compile_op(ops_root / "grouping", "grouping")

    # This operator registers CPU kernels; it does not need nvcc.
    interpolation = ops_root / "3d_interpolation"
    log("Compiling interpolation operator")

    run([
        "g++",
        "-shared",
        "-fPIC",
        *common_flags,
        "tf_interpolate.cpp",
        "-o", "tf_interpolate_so.so",
        *tf_lflags,
    ], cwd=interpolation, env=env)

    # Confirm that all three rebuilt libraries are ARM64 ELF binaries.
    for relative in (
            "sampling/tf_sampling_so.so",
            "grouping/tf_grouping_so.so",
            "3d_interpolation/tf_interpolate_so.so",
    ):
        binary = ops_root / relative
        result = subprocess.run(
            ["file", str(binary)],
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"    {result.stdout.strip()}")
        if "ARM aarch64" not in result.stdout and "ARM64" not in result.stdout:
            sys.exit(f"Unexpected binary architecture: {binary}")

    # Smoke-test loading each library with the active TensorFlow.
    smoke_test = """
import os
import tensorflow as tf

root = os.environ["CONTACT_GRASPNET_TFOPS"]
for relative in (
    "sampling/tf_sampling_so.so",
    "grouping/tf_grouping_so.so",
    "3d_interpolation/tf_interpolate_so.so",
):
    path = os.path.join(root, relative)
    print("Loading:", path, flush=True)
    tf.load_op_library(path)
    print("Loaded successfully", flush=True)
"""
    env["CONTACT_GRASPNET_TFOPS"] = str(ops_root)
    run([PY, "-c", smoke_test], env=env)

    log("Contact-GraspNet custom operators compiled and loaded")


# ======================================================================================
# x86-64 Linux / WSL2 PC as the grasp server (ContactGraspnet_Server.py)
# ======================================================================================
def has_nvidia_gpu() -> bool:
    """True if `nvidia-smi` exists and lists at least one GPU.

    On WSL2, nvidia-smi comes from the Windows NVIDIA driver (in /usr/lib/wsl/lib), so this also works there.
    A PC without an NVIDIA GPU can still run the client; it just cannot be the grasp server.
    """
    if shutil.which("nvidia-smi") is None:
        return False
    result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                            capture_output=True, text=True)
    # Success and at least one non-empty line (one line per GPU).
    return result.returncode == 0 and bool(result.stdout.strip())


def gpu_summary() -> str:
    """One line describing the first GPU, e.g. "NVIDIA RTX A2000 Laptop GPU, compute capability 8.6, 4096 MiB"."""
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
                            capture_output=True, text=True)
    if result.returncode != 0 or not result.stdout.strip():
        return "unknown GPU"
    # Only the first GPU; the server uses GPU 0.
    name, cap, memory = (part.strip() for part in result.stdout.splitlines()[0].split(","))
    return f"{name}, compute capability {cap}, {memory}"


def is_wsl() -> bool:
    """True when running inside WSL (the Linux kernel string mentions Microsoft)."""
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def pip_cuda_lib_dirs() -> list[str]:
    """Folders with pip's CUDA 12 libraries: <venv site-packages>/nvidia/<package>/lib.

    `tensorflow[and-cuda]` installs the CUDA libraries there. TensorFlow 2.21 finds most of them on its own, but
    its search list leaves out nvidia/cusolver/lib, so it reports "Cannot dlopen some GPU libraries" and sees no
    GPU unless these folders are on LD_LIBRARY_PATH. ContactGraspnet_Server.py adds them itself
    (pip_cuda_lib_dirs() there); this copy is for the checks that setup.py runs.

    Folders named like "cu13" are skipped: they hold PyTorch's CUDA 13 libraries, which TensorFlow must not mix
    with its CUDA 12 ones.
    """
    # setup.py re-runs itself inside the venv, so "purelib" is the venv's site-packages folder.
    nvidia = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    if not nvidia.is_dir():
        return []
    return [str(package / "lib") for package in sorted(nvidia.iterdir())
            if not re.fullmatch(r"cu\d+", package.name) and (package / "lib").is_dir()]


def tf_gpu_env() -> dict:
    """Environment for running TensorFlow on the GPU the way the server does.

    TF_USE_LEGACY_KERAS=1: Contact-GraspNet's tf.compat.v1.layers need legacy Keras (tf-keras).
    LD_LIBRARY_PATH: pip's CUDA 12 folders first (see pip_cuda_lib_dirs()), then whatever was there before.
    """
    env = {**os.environ, "TF_USE_LEGACY_KERAS": "1"}
    current = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]  # drop empty entries
    dirs = [d for d in pip_cuda_lib_dirs() if d not in current]
    if dirs:
        env["LD_LIBRARY_PATH"] = ":".join(dirs + current)
    return env


def pip_cuda_release() -> str | None:
    """The CUDA release of pip's CUDA runtime as "major.minor" (e.g. "12.9"), or None if it is not installed.

    The TensorFlow operators must be compiled with a CUDA toolkit of the same major version (12), and ideally the
    same release, because at run time they use the CUDA runtime library that TensorFlow loaded from pip.
    """
    try:
        version = metadata.version("nvidia-cuda-runtime-cu12")  # e.g. "12.9.79"
    except metadata.PackageNotFoundError:
        return None
    return ".".join(version.split(".")[:2])


def nvcc_release(cuda_home: Path) -> str | None:
    """The release printed by <cuda_home>/bin/nvcc --version (e.g. "12.9"), or None if nvcc is missing/broken."""
    nvcc = cuda_home / "bin" / "nvcc"
    if not nvcc.is_file():
        return None
    result = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True)
    # The last lines read e.g. "Cuda compilation tools, release 12.9, V12.9.86".
    match = re.search(r"release (\d+\.\d+)", result.stdout)
    return match.group(1) if match else None


def find_cuda_toolkit(wanted: str | None) -> tuple[Path | None, str | None]:
    """Find a CUDA toolkit (nvcc + headers) usable for building the operators.

    wanted: the pip CUDA runtime release (e.g. "12.9").
    Returns (CUDA_HOME, its release), or (None, None) if no toolkit of the same MAJOR version is installed.
    Candidates, best first: $CUDA_HOME, /usr/local/cuda-<wanted>, /usr/local/cuda, the nvcc on PATH.
    """
    candidates = []
    if os.environ.get("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]))
    if wanted:
        candidates.append(Path(f"/usr/local/cuda-{wanted}"))  # the exact release, if installed side by side
    candidates.append(Path("/usr/local/cuda"))                  # the default symlink set by NVIDIA's packages
    nvcc_on_path = shutil.which("nvcc")
    if nvcc_on_path:
        candidates.append(Path(nvcc_on_path).resolve().parent.parent)  # .../bin/nvcc -> CUDA_HOME
    for home in candidates:
        release = nvcc_release(home)
        if release is None:
            continue
        # A different MAJOR version (e.g. a CUDA 13 toolkit with TensorFlow's CUDA 12 runtime) is not usable.
        if wanted and release.split(".")[0] != wanted.split(".")[0]:
            print(f"    Ignoring the CUDA {release} toolkit in {home}: TensorFlow uses CUDA {wanted}.")
            continue
        return home, release
    return None, None


def print_cuda_toolkit_help(release: str | None) -> None:
    """Explain how to install the CUDA toolkit that the operator build needs (it is several GB, so not automatic)."""
    release = release or "12.9"
    package = "cuda-toolkit-" + release.replace(".", "-")  # e.g. cuda-toolkit-12-9
    if is_wsl():
        repo = "wsl-ubuntu"
    else:
        # NVIDIA's repository names follow the Ubuntu release: ubuntu2204, ubuntu2404, ...
        try:
            version_id = next(line.split("=", 1)[1].strip().strip('"')
                              for line in Path("/etc/os-release").read_text().splitlines()
                              if line.startswith("VERSION_ID="))
        except (OSError, StopIteration):
            version_id = "22.04"
        repo = "ubuntu" + version_id.replace(".", "")
    print(
        f"\n    To build the operators, install the CUDA {release} toolkit (compiler and headers only, ~9 GB), then run\n"
        f"    setup.py again (or: bash compile_tf_ops.sh):\n\n"
        f"        cd /tmp\n"
        f"        wget https://developer.download.nvidia.com/compute/cuda/repos/{repo}/x86_64/cuda-keyring_1.1-1_all.deb\n"
        f"        sudo dpkg -i cuda-keyring_1.1-1_all.deb\n"
        f"        sudo apt-get update\n"
        f"        sudo apt-get -y install {package}\n"
    )
    if is_wsl():
        print("    On WSL install ONLY the cuda-toolkit-* package: the 'cuda', 'cuda-X-Y' and 'cuda-drivers' packages\n"
              "    try to add a Linux GPU driver, which breaks GPU access in WSL (WSL uses the Windows driver).")


def prepare_x86_gpu_server(skip_tf_ops: bool) -> None:
    """Get an x86-64 Linux/WSL2 PC with an NVIDIA GPU ready to run ContactGraspnet_Server.py.

    1. Install tf-keras (legacy Keras) at the installed TensorFlow's version.
    2. Check that TensorFlow sees the GPU (with pip's CUDA folders on LD_LIBRARY_PATH, as the server does).
    3. Check that the PointNet++ operators load and run. The repository ships x86-64 builds
       (tf_*_so_x86_64.so, TensorFlow 2.21, CUDA 12.9, sm_86 + PTX so newer GPUs work too); if they do not work
       here, rebuild them with compile_tf_ops.sh when a matching CUDA toolkit is installed, otherwise explain how
       to install one.

    Nothing here is fatal: a PC that only runs the client still finishes setup; verify() reports what failed.
    """
    if not has_nvidia_gpu():
        log("No NVIDIA GPU found (nvidia-smi): skipping grasp-server setup. This PC can still run the client.")
        if is_wsl():
            print("    On WSL, install the NVIDIA driver in WINDOWS (not inside WSL), then reopen the WSL terminal.")
        return
    log(f"Preparing this PC as a grasp server: {gpu_summary()}")

    # --- 1. tf-keras ------------------------------------------------------------------------------------------------
    try:
        tf_version = metadata.version("tensorflow")  # e.g. "2.21.0"
    except metadata.PackageNotFoundError:
        print("    WARNING: TensorFlow is not installed in this environment; check the requirements step above.")
        return
    major_minor = ".".join(tf_version.split(".")[:2])  # "2.21"
    next_minor = f"{major_minor.split('.')[0]}.{int(major_minor.split('.')[1]) + 1}"  # "2.22"
    log(f"Installing legacy Keras (tf-keras {major_minor}) for tf.compat.v1.layers")
    # --no-deps: tf-keras must not pull in a different TensorFlow than the one already installed.
    pip("install", "--no-deps", f"tf-keras>={major_minor},<{next_minor}")

    # --- 2. TensorFlow on the GPU -----------------------------------------------------------------------------------
    if subprocess.run([PY, "-c", TF_CHECK], env=tf_gpu_env()).returncode != 0:
        print(
            "    WARNING: TensorFlow does not see the GPU even with pip's CUDA libraries on LD_LIBRARY_PATH.\n"
            "    Check that `nvidia-smi` works, then reinstall TensorFlow with its CUDA libraries:\n"
            f"        pip install --force-reinstall --no-deps \"tensorflow[and-cuda]=={tf_version}\"\n"
            "    (the operator check below is skipped until TensorFlow sees the GPU)."
        )
        return

    # --- 3. PointNet++ operators ------------------------------------------------------------------------------------
    if skip_tf_ops:
        log("Skipping the Contact-GraspNet operator check/build (--skip-tf-ops)")
        return
    log("Checking the Contact-GraspNet operators (tf_*_so_x86_64.so) on the GPU")
    if subprocess.run([PY, "-c", TF_OPS_CHECK, str(TF_OPS_ROOT)], env=tf_gpu_env()).returncode == 0:
        print("    The operators load and run: nothing to build.")
        return

    # The shipped builds do not work here (other TensorFlow version, very different GPU, or files missing): rebuild.
    wanted = pip_cuda_release()
    cuda_home, release = find_cuda_toolkit(wanted)
    if cuda_home is None:
        print("    The operators need rebuilding for this PC, but no CUDA "
              f"{wanted.split('.')[0] if wanted else '12'}.x toolkit (nvcc) was found.")
        print_cuda_toolkit_help(wanted)
        return
    if wanted and release != wanted:
        print(f"    NOTE: building with CUDA {release}; TensorFlow's CUDA runtime is {wanted}. This usually works;\n"
              f"    if the operators fail, install cuda-toolkit-{wanted.replace('.', '-')} and run setup.py again.")
    log(f"Building the Contact-GraspNet operators with CUDA {release} ({cuda_home})")
    try:
        # compile_tf_ops.sh reads the GPU architecture from nvidia-smi, writes tf_*_so_x86_64.so (never the
        # Jetson's tf_*_so.so files) and tests each operator. "python" must be the venv's, so the venv's bin folder
        # goes first on PATH.
        build_env = {**tf_gpu_env(), "CUDA_HOME": str(cuda_home),
                     "PATH": f"{Path(PY).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        run(["bash", COMPILE_TF_OPS], env=build_env, cwd=ROOT)
    except subprocess.CalledProcessError as exc:
        print(f"    WARNING: compile_tf_ops.sh failed (exit code {exc.returncode}); see its output above.")
        return
    # Final proof, exactly as the server will load them.
    if subprocess.run([PY, "-c", TF_OPS_CHECK, str(TF_OPS_ROOT)], env=tf_gpu_env()).returncode == 0:
        log("Contact-GraspNet operators rebuilt and running on the GPU")
    else:
        print("    WARNING: the rebuilt operators still do not run; see the errors above.")


def prepare_llm_server() -> None:
    """Build llama-server and download Gemma 4 for LLM cropping on this (client) PC.

    Runs `start_llm_server.py --install-only`: builds llama.cpp once (with CUDA when a toolkit and a GPU exist, so it
    can use the GPU when there is room) and downloads the model once (about 3 GB). Not fatal: without it the client
    still works and simply captures the full frame (the crop falls back).
    """
    log("Preparing the Gemma 4 llama-server for LLM cropping (start_llm_server.py --install-only)")
    try:
        run([PY, START_LLM_SERVER, "--install-only"], cwd=ROOT)
    except subprocess.CalledProcessError as exc:
        print(f"    WARNING: the LLM server setup failed (exit code {exc.returncode}); see above. The client still\n"
              "    works; captures just use the full frame. Fix the problem, then run:  python start_llm_server.py")


def check(label: str, code: str, env: dict | None = None) -> bool:
    log(f"Checking {label}")
    ok = subprocess.run([PY, "-c", code], env=env).returncode == 0
    print(f"    {label}: {'OK' if ok else 'FAILED'}")
    return ok


def verify(skip_tf_ops: bool = False) -> int:
    """Final smoke tests. skip_tf_ops: do not run the Contact-GraspNet operator check (x86-64 GPU PC)."""
    if AARCH64_LINUX:
        tf_ok = check("TensorFlow on GPU", TF_CHECK)
        torch_ok = check("PyTorch on GPU", TORCH_CHECK)
        legacy_env = {**os.environ, "TF_USE_LEGACY_KERAS": "1"}
        legacy_ok = check("tf.compat.v1.layers (needs TF_USE_LEGACY_KERAS=1)", TF_LEGACY_LAYERS_CHECK, env=legacy_env)
        if tf_ok and torch_ok and legacy_ok:
            log("All Jetson GPU checks passed")
            print("    Reminder: set TF_USE_LEGACY_KERAS=1 before running Contact-GraspNet inference.")
            return 0
        print(
            "\nA Jetson GPU check failed. Confirm that the installed TensorFlow and PyTorch builds "
            "match the JetPack/CUDA environment."
        )
        return 1

    # Windows and general-purpose PCs may be CPU-only. Test imports and CPU execution first;
    # if a CUDA GPU is available, test it as an additional check without requiring one.
    tf_cpu_check = """
import math, tensorflow as tf
x = tf.random.normal([128, 128])
y = float(tf.reduce_sum(x @ x))
print('TensorFlow', tf.__version__, '| CPU matmul sum =', y)
assert math.isfinite(y)
"""
    torch_cpu_check = """
import math, torch
x = torch.randn(128, 128)
y = (x @ x).sum().item()
print('PyTorch', torch.__version__, '| CPU matmul sum =', y, '| CUDA available:', torch.cuda.is_available())
assert math.isfinite(y)
if torch.cuda.is_available():
    z = (torch.randn(128, 128, device='cuda') @ torch.randn(128, 128, device='cuda')).sum().item()
    print('PyTorch GPU matmul sum =', z)
    assert math.isfinite(z)
"""
    tf_ok = check("TensorFlow import/CPU operation", tf_cpu_check)
    torch_ok = check("PyTorch import/CPU operation (GPU tested if available)", torch_cpu_check)

    # x86-64 Linux / WSL2 PC with an NVIDIA GPU: also check everything ContactGraspnet_Server.py needs, with the
    # same environment the server sets up for itself (tf_gpu_env()).
    if X86_64_LINUX and has_nvidia_gpu():
        server_ok = (check("TensorFlow on GPU (grasp server)", TF_CHECK, env=tf_gpu_env())
                     and check("tf.compat.v1.layers (needs TF_USE_LEGACY_KERAS=1)", TF_LEGACY_LAYERS_CHECK,
                               env=tf_gpu_env()))
        # The operator check is skipped with --skip-tf-ops (it is the slowest one and needs the built files).
        if server_ok and not skip_tf_ops:
            log("Checking Contact-GraspNet operators on GPU")
            server_ok = subprocess.run([PY, "-c", TF_OPS_CHECK, str(TF_OPS_ROOT)], env=tf_gpu_env()).returncode == 0
            print(f"    Contact-GraspNet operators on GPU: {'OK' if server_ok else 'FAILED'}")
        if server_ok:
            log("Grasp-server checks passed: this PC can run  python ContactGraspnet_Server.py")
        else:
            # Not fatal for the client, so it does not change the exit code; it only explains.
            print("\nA grasp-server check failed (see above). The client is not affected; this PC just cannot run\n"
                  "ContactGraspnet_Server.py until it is fixed. Ignore this if the Jetson is your grasp server.")

    # LLM cropping: LLM.py needs the openai package (installed from requirements.txt). Not fatal: without it the
    # client captures the full frame.
    if not check("openai package (LLM cropping)", "import openai; print('openai', openai.__version__)"):
        print("    LLM cropping will fall back to the full frame until `pip install openai` succeeds.")

    if tf_ok and torch_ok:
        log("Python framework checks passed")
        if IS_WINDOWS:
            print(
                "    Note: standard native Windows TensorFlow installs are generally CPU-only. "
                "For NVIDIA GPU TensorFlow, use a supported WSL2/Linux setup."
            )
        return 0
    print("\nOne or more Python framework checks failed. Review the errors above.")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--skip-realsense", action="store_true", help="Skip the RealSense L515 native-wrapper setup.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip final smoke tests.")
    parser.add_argument("--skip-tf-ops", action="store_true",
                        help="Skip building Contact-GraspNet TensorFlow custom operators (Jetson), or checking and "
                             "rebuilding them (x86-64 PC with an NVIDIA GPU).")
    parser.add_argument("--skip-ros-setup", action="store_true",
                        help="Skip ROS 2 apt installation and ROS Python checks.")
    # --- ROS 2 workspace build options (used by build_ros_workspace) ---
    parser.add_argument("--skip-ros-build", action="store_true",
                        help="Skip building the ROS 2 workspace (ws_fanuc) with colcon.")
    parser.add_argument("--skip-rosdep", action="store_true",
                        help="Build the ROS 2 workspace without first installing its dependencies with rosdep.")
    parser.add_argument("--clean-ros-build", action="store_true",
                        help="Delete ws_fanuc/build, install and log before building (a from-scratch build).")
    parser.add_argument("--skip-llm", action="store_true",
                        help="Do not build llama-server or download the Gemma 4 model for LLM cropping (x86-64 Linux).")
    parser.add_argument("--force-ros-build", action="store_true",
                        help="Build the ROS 2 workspace even on an ARM64/Jetson computer (skipped there by default).")
    args, realsense_args = parser.parse_known_args()

    if IS_LINUX and not args.skip_ros_setup:
        ensure_ros2_installation()
    elif args.skip_ros_setup:
        log("Skipping automatic ROS 2 installation and verification (--skip-ros-setup)")

    ensure_venv_and_reexec()
    warn_if_system_site_packages()
    requirements, constraints = platform_dependency_files()

    # PIP_CONSTRAINT is inherited by child setup scripts. Use platform-matched constraints only.
    if constraints is not None:
        os.environ["PIP_CONSTRAINT"] = str(constraints)
    else:
        os.environ.pop("PIP_CONSTRAINT", None)

    if not args.skip_realsense:
        if not REALSENSE_SETUP.is_file():
            sys.exit(f"RealSense setup script not found: {REALSENSE_SETUP}")
        log(f"RealSense L515 wrapper setup ({SYSTEM})")
        try:
            run([PY, REALSENSE_SETUP, *realsense_args])
        except subprocess.CalledProcessError as exc:
            if IS_WINDOWS:
                sys.exit(
                    "The RealSense wrapper setup failed on Windows. Its native backend must be "
                    "built as a Windows DLL with a supported Windows compiler. If you only need "
                    "Contact-GraspNet on Windows, rerun with --skip-realsense.\n"
                    f"Underlying exit code: {exc.returncode}"
                )
            raise

    if AARCH64_LINUX:
        prepare_jetson()

    log(f"Installing Python dependencies from {requirements.name}")
    pip("install", "-r", requirements)

    if AARCH64_LINUX:
        # tf-keras otherwise attempts to install PyPI TensorFlow over the Jetson-specific wheel.
        log("Installing legacy Keras (tf-keras) for tf.compat.v1.layers")
        pip("install", "--no-deps", "tf-keras>=2.21,<2.22")
        if not args.skip_tf_ops:
            build_contact_graspnet_tfops()
    elif X86_64_LINUX:
        # An x86-64 Linux / WSL2 PC: with an NVIDIA GPU it can also be the grasp server (tf-keras, GPU check and the
        # PointNet++ operators). Without a GPU this only prints a note; the client setup below is unaffected.
        prepare_x86_gpu_server(args.skip_tf_ops)
    elif IS_WINDOWS:
        log("Skipping Jetson-only TensorFlow CUDA-op compilation on Windows")
        print(
            "Windows note: this installer does not compile the Contact-GraspNet PointNet2 .so ops. "
            "Those are Linux shared objects; Windows would need a separate native Windows/CUDA "
            "implementation or a WSL2/Linux environment."
        )

    if IS_LINUX and not args.skip_ros_setup:
        verify_ros2_python()
        # Build the ROS 2 workspace (ws_fanuc) so that `ros2 launch gungnir ...` works with no manual colcon step.
        if args.skip_ros_build:
            log("Skipping the ROS 2 workspace build (--skip-ros-build)")
        elif AARCH64_LINUX and not args.force_ros_build:
            # An ARM64 Linux computer is the Jetson GPU server; the ROS client stack runs on the camera computer.
            log("Skipping the ROS 2 workspace build on this ARM64 (Jetson) computer: the client stack runs on "
                "the camera computer. Use --force-ros-build to build here anyway.")
        else:
            build_ros_workspace(clean=args.clean_ros_build, use_rosdep=not args.skip_rosdep)

    # LLM cropping runs next to the client, so it is prepared on x86-64 Linux / WSL2 PCs (not on the Jetson).
    if X86_64_LINUX:
        if args.skip_llm:
            log("Skipping the LLM server setup (--skip-llm)")
        else:
            prepare_llm_server()

    return 0 if args.skip_verify else verify(args.skip_tf_ops)


if __name__ == "__main__":
    sys.exit(main())
