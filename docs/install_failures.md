# Install failures — Phase S (S0)

Collected 2026-12-04, one machine: WSL2 x86-64 (this sandbox), conda user env `gungnir`.
Command used: `python setup.py 2>&1 | tee setup.log` (log captured in `setup.log`, same repo root).

AI-use note: failure log and environment snapshot produced with pi (coding agent) by running the
installer; contents not yet reviewed or tested by the author.

## Environment snapshot (this machine)

| Fact | Value |
|---|---|
| `uname -a` | Linux Dell 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC, x86_64 |
| `/etc/os-release` | Ubuntu 22.04.5 LTS (jammy) |
| `nvidia-smi` | **Fails** — "Failed to initialize NVML: GPU access blocked by the operating system" (no GPU visible here) |
| `PATH` | `~/miniforge3/envs/gungnir/bin` + `~/miniforge3/condabin` (conda env `gungnir` **active**); no `/opt/ros` in `PATH` (ROS is only available after sourcing) |
| `conda info` | Miniforge3; active env `gungnir` at `/home/jcnsyds/miniforge3/envs/gungnir` (Python 3.10.22); conda-forge channels |
| `free -g` | 19 GB RAM, ~5 GB available, 5 GB swap |
| `pwd` | `/home/jcnsyds/sandbox/Gungnir` |
| `/opt/ros/humble` | Present as a file tree; `ros2 --help` works after `source /opt/ros/humble/setup.bash` |
| `/opt/ros` in `PATH` | No — installer sources `/opt/ros/humble/setup.bash` itself |
| `pixi` | Not installed |
| `dpkg-query -l 'ros-humble-*'` | **Zero packages** — ROS is not dpkg-packaged here |
| `ros2` after sourcing (conda env active) | `rclpy` and `cv_bridge` **import fine**; NumPy 1.26.4 |

## Failure 1 — sudo cannot run in this sandbox (environmental / new cause)

First and fatal step of `python setup.py`:

```
==> ROS 2 humble is missing required packages: ros-humble-ros-base, ros-humble-ros2launch,
    ros-humble-sensor-msgs, ros-humble-cv-bridge, python3-venv
==> ROS 2 apt repository already configured
    $ /usr/bin/sudo apt-get install -y ros-humble-ros-base ...
sudo: /etc/sudo.conf is owned by uid 65534, should be 0
sudo: The "no new privileges" flag is set, which prevents sudo from running as root.
subprocess.CalledProcessError ... returned non-zero exit status 1
```

- **Objective fact.** `/usr/bin/sudo` exists but cannot run: `/etc/sudo.conf` is owned by uid 65534
  (nobody) and the container sets the `no new privileges` flag. The apt-based ROS setup cannot
  proceed on this machine, and nothing can fix it from inside the sandbox.
- **Classification.** New cause (not in §1a). The install cannot complete on machines where the
  apt/sudo step is impossible. Phase S must remove the need for sudo entirely (pixi/conda path,
  no apt).
- **Where fixed.** S2/S4/S5 (pixi-based install) and S1 (dependency cleanup so apt ROS is not
  required). S0 itself documents it; it is not removable by S1 alone.

## Failure 2 — installer's ROS presence check disagrees with a working ROS tree (new cause)

Same run, first line of output: the installer claims ROS 2 Humble is missing, and tries to
`apt-get install` it — despite `/opt/ros/humble` existing and working.

- **Objective fact.** `setup.py` checks `deb_package_installed(package)` (`dpkg-query`) for
  `ros-humble-*` and `python3-venv`. All return "no packages found" and `dpkg-query` finds zero
  `ros-humble-*` packages, even though `/opt/ros/humble/setup.bash` exists and the `ros2` CLI
  runs after sourcing it. The `python3-venv` package is also never installed here (venv-less
  conda env).
- **Hypothesis 1.** `/opt/ros` is a manual or otherwise non-dpkg-packaged tree on this machine
  (e.g. built/copied from a prior setup), so dpkg does not know about it.
- **Hypothesis 2.** The environment this sandbox runs in (no sudo, no privilege boundary) mirrors
  exactly the conditions Phase S is designed to remove. The check may also be stale against
  RoboStack/conda installs, which never register with dpkg.
- **Classification.** New cause — a presence check that assumes dpkg is authoritative is wrong
  for non-apt installs (RoboStack, manual trees). The fix direction is to check for the actual
  runtime (`setup.bash` + a importable `rclpy`) instead of dpkg. **Documented, not fixed here.**
- **Where fixed.** S2 (pixi/conda install provides ROS without dpkg) and S11 (rewrite of the
  installer). Not S1 — see note below.

## What was NOT verified / not reproduced

- §1a's "conda env + apt ROS imports fail (GLIBCXX/ABI)" did **not** reproduce on this machine.
  With the conda env `gungnir` active and `/opt/ros/humble/setup.bash` sourced, `rclpy` and
  `cv_bridge` import fine and NumPy is 1.26.4. The failure chain is the sudo/dpkg one above.
- The rest of the installer (requirements install, `tf-ops`, ROS workspace build, LLM server,
  `verify()`) was never reached — it dies in `ensure_ros2_installation()` before anything else.
- No hardware (L515, FANUC/MoveIt, GPU) is available in this environment, so nothing downstream
  of install can be verified here.

## Removal mapping (which S task removes which failure)

| Failure | Task that removes it | Notes |
|---|---|---|
| 1 — sudo/apt cannot run | S2 (pixi install), S5 (installer rewrite) | pixi path installs no apt packages |
| 2 — dpkg presence check mismatch | S2 (RoboStack provides ROS; dpkg not consulted), S11 (installer rewrite) | `setup.py` is kept working until the new install is confirmed (S11) |

Per refactor.md §0, Phase S is x86-64 only; the Jetson (aarch64) keeps the current pip-wheel path.
