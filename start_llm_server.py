#!/usr/bin/env python3
"""start_llm_server.py: run the Gemma 4 vision model that LLM.py uses for capture-time cropping.

    python start_llm_server.py                 # build llama.cpp and download the model if needed, then start
    python start_llm_server.py --install-only  # only build and download (setup.py runs this)
    python start_llm_server.py --device cpu    # force the CPU (or: --device gpu)
    python start_llm_server.py --model e4b     # the larger Gemma 4 E4B instead of E2B
    python start_llm_server.py --no-install    # start only if already installed (gungnir.full.launch.py uses this)

gungnir.full.launch.py starts this script automatically next to the client (launch_llm:=auto), so normally you do
not run it by hand except once with --install-only (setup.py does that too). If a server already answers on the
port, the script reuses it and exits.

What it does:
  1. Builds llama.cpp's `llama-server` (a pinned release) once, into ~/.local/share/gungnir/llama.cpp. If a CUDA
     toolkit (nvcc) is installed it builds with CUDA, so the same program can use the GPU or the CPU.
  2. Downloads the Gemma 4 model and its vision projector ("mmproj") from Hugging Face once, into
     ~/.local/share/gungnir/models.
  3. Decides GPU or CPU (--device auto): the GPU is used only if, after leaving --gpu-reserve-mib free for the
     grasp server, FastSAM and Gazebo, enough GPU memory is left. Otherwise everything runs on the CPU, and the GPU
     is hidden from llama-server so it cannot take memory that the grasp server needs.
  4. Starts llama-server on http://127.0.0.1:8080 under the model name "gemma-4". Those are the client's defaults
     (LLM_URL / LLM_MODEL), so a client on this PC needs no settings. llama-server replaces this script's process,
     so Ctrl-C stops it.

Settings (environment variables; the command-line options below override them):
  GUNGNIR_LLM_DEVICE      auto | gpu | cpu                   (default: auto)
  GUNGNIR_LLM_MODEL       e2b | e4b                          (default: e2b)
  GUNGNIR_LLM_GPU_RESERVE GPU memory (MiB) to leave free     (default: 2560)
  LLAMA_CPP_DIR           where llama.cpp is built           (default: ~/.local/share/gungnir/llama.cpp)
  GUNGNIR_LLM_MODELS      where models are downloaded        (default: ~/.local/share/gungnir/models)
  CUDA_HOME               CUDA toolkit to build with         (default: /usr/local/cuda, or the nvcc on PATH)

Needs: git, cmake and a C++ compiler (sudo apt install git cmake build-essential), and huggingface_hub (installed
in the project's .venv by setup.py). Run it with the project's venv active.

AI use: Written by Claude (Anthropic; Claude Opus 5.5 via claude.ai), December 2026, from the author's requirements:
run the Gemma 4 llama-server on the client PC, on the GPU when it has room and otherwise on the CPU, with the client
finding it through LLM_URL / LLM_MODEL. The llama.cpp command-line options were checked against the README of the
pinned release (b12940), and the model file names against the ggml-org Hugging Face repositories. Claude built that
llama.cpp release CPU-only in a Linux container and ran this script's helper functions there; the CUDA build, the
model download and a real detection have NOT been run by Claude or tested by the author.
Later the same day Claude added --no-install and server_already_running() so the launch file can start it; tested
with stand-ins only.
"""

from __future__ import annotations

import argparse  # command-line options
import json  # the small build record (which release / CUDA or not)
import os  # environment variables, os.execve (replace this process with llama-server)
import shutil  # shutil.which: find git / cmake / nvcc / nvidia-smi on PATH; rmtree for --rebuild
import subprocess  # run git, cmake and nvidia-smi
import sys  # sys.exit with a message
import urllib.error  # errors from the "is a server already running?" check
import urllib.request  # GET /health on an already running llama-server
from pathlib import Path  # file paths

# --------------------------------------------------------------------------------------------------------------------
# Fixed choices
# --------------------------------------------------------------------------------------------------------------------
# The llama.cpp release to build. Pinned so every computer builds the same, known-good version (Gemma 4 vision
# support was added in April 2026). Override with --llama-cpp-tag to try a newer one.
LLAMA_CPP_TAG = "b12940"
LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"

# The models offered. Q4_0 weights (smallest that keep quality) and the Q8_0 vision projector.
# Sizes are in MiB, used to judge whether the model fits on the GPU (from the Hugging Face file lists).
MODELS = {
    "e2b": {"repo": "ggml-org/gemma-4-E2B-it-GGUF",
            "model": "gemma-4-E2B-it-Q4_0.gguf", "mmproj": "mmproj-gemma-4-E2B-it-Q8_0.gguf",
            "size_mib": 2710 + 530},
    "e4b": {"repo": "ggml-org/gemma-4-E4B-it-GGUF",
            "model": "gemma-4-E4B-it-Q4_0.gguf", "mmproj": "mmproj-gemma-4-E4B-it-Q8_0.gguf",
            "size_mib": 4380 + 535},
}

# The name the server answers to. It must match the client's --llm-model / $LLM_MODEL (client default: "gemma-4").
MODEL_ALIAS = "gemma-4"
# Context size in tokens: one image plus the prompt and the short JSON answer fit comfortably.
CONTEXT_TOKENS = 8192
# Extra GPU memory (MiB) the model needs beyond its file sizes (context, compute buffers).
GPU_OVERHEAD_MIB = 1024
# Below this much usable GPU memory (MiB), offloading part of the model is not worth it: use the CPU instead.
MIN_USEFUL_GPU_MIB = 1024

# Default folders, outside the git repository so `git status` stays clean.
DATA_DIR = Path.home() / ".local" / "share" / "gungnir"


def log(message: str) -> None:
    """Print a progress line that stands out from the tools' own output."""
    print(f"\n==> {message}", flush=True)


def run(command: list, **kwargs) -> None:
    """Show a command, then run it; stop the script if it fails."""
    command = [str(part) for part in command]
    print("    $", " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


# --------------------------------------------------------------------------------------------------------------------
# GPU and CUDA detection
# --------------------------------------------------------------------------------------------------------------------
def nvidia_smi(query: str) -> str | None:
    """Ask nvidia-smi about the first GPU (e.g. query="memory.free"); None if there is no NVIDIA GPU/driver."""
    if shutil.which("nvidia-smi") is None:
        return None
    result = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True)
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return result.stdout.splitlines()[0].strip()  # first GPU only


def find_nvcc() -> Path | None:
    """The CUDA compiler to build llama.cpp with: $CUDA_HOME/bin/nvcc, /usr/local/cuda/bin/nvcc, or nvcc on PATH."""
    candidates = []
    if os.environ.get("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc")
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))  # symlink that NVIDIA's toolkit packages create
    on_path = shutil.which("nvcc")
    if on_path:
        candidates.append(Path(on_path))
    return next((c.resolve() for c in candidates if c.is_file()), None)


def cuda_lib_dir(nvcc: Path) -> Path | None:
    """The toolkit's library folder (libcudart, libcublas), so llama-server finds them at run time."""
    home = nvcc.parent.parent  # .../cuda-12.9/bin/nvcc -> .../cuda-12.9
    for candidate in (home / "lib64", home / "targets" / "x86_64-linux" / "lib", home / "lib"):
        if candidate.is_dir():
            return candidate
    return None


# --------------------------------------------------------------------------------------------------------------------
# Step 1: build llama-server
# --------------------------------------------------------------------------------------------------------------------
def build_llama_server(llama_dir: Path, tag: str, rebuild: bool) -> tuple[Path, dict]:
    """Build llama.cpp's llama-server once; return (path of the program, build record).

    The build record (build/gungnir_build.json) remembers the release and whether CUDA was used, so the build is
    repeated only when one of them changes (or with --rebuild).
    """
    src = llama_dir / "src"  # the llama.cpp source code
    build = src / "build"  # CMake's build folder
    server = build / "bin" / "llama-server"  # the program we want
    record_path = build / "gungnir_build.json"

    nvcc = find_nvcc()
    # Build with CUDA only if there is both a GPU and a CUDA compiler; the CUDA build also runs on the CPU.
    gpu_arch = nvidia_smi("compute_cap")  # e.g. "8.6"
    use_cuda = nvcc is not None and gpu_arch is not None
    wanted = {"tag": tag, "cuda": use_cuda, "nvcc": str(nvcc) if use_cuda else None}

    # Already built with the same settings? Then there is nothing to do.
    if not rebuild and server.is_file() and record_path.is_file():
        try:
            if json.loads(record_path.read_text()) == wanted:
                return server, wanted
        except (OSError, json.JSONDecodeError):
            pass  # unreadable record: build again

    # The tools the build needs.
    missing = [tool for tool in ("git", "cmake", "c++") if shutil.which(tool) is None]
    if missing:
        sys.exit(f"Missing build tools: {', '.join(missing)}. Install them with:\n"
                 "    sudo apt-get install -y git cmake build-essential")

    # Fresh source at the wanted release: remove an old checkout (other release, or --rebuild) and clone again.
    if src.exists():
        log(f"Removing the old llama.cpp checkout in {src}")
        shutil.rmtree(src)
    src.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading llama.cpp {tag}")
    run(["git", "clone", "--depth", "1", "--branch", tag, LLAMA_CPP_REPO, src])

    # CMake options:
    #   GGML_CUDA            CUDA support (when a toolkit and a GPU exist)
    #   LLAMA_OPENSSL=OFF    no HTTPS inside llama.cpp: the model is downloaded by this script, not by llama-server
    #   tests/examples OFF   build only what we need (much faster)
    options = ["-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_OPENSSL=OFF",
               "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"]
    if use_cuda:
        arch = gpu_arch.replace(".", "")  # "8.6" -> "86": compile only for this GPU (a full CUDA build takes long)
        options += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
        log(f"Building llama-server with CUDA (sm_{arch}, {nvcc}). This takes 10-30 minutes.")
    else:
        options += ["-DGGML_CUDA=OFF"]
        reason = "no NVIDIA GPU found" if gpu_arch is None else "no CUDA toolkit (nvcc) found"
        log(f"Building llama-server for the CPU only ({reason}). This takes 5-15 minutes.")
    run(["cmake", "-S", src, "-B", build, *options])
    # Build only the llama-server target, using every CPU core.
    run(["cmake", "--build", build, "--target", "llama-server", "-j", str(os.cpu_count() or 2)])

    if not server.is_file():
        sys.exit(f"The build finished but {server} is missing; see the output above.")
    record_path.write_text(json.dumps(wanted))
    return server, wanted


# --------------------------------------------------------------------------------------------------------------------
# Step 2: download the model
# --------------------------------------------------------------------------------------------------------------------
def download_model(models_dir: Path, choice: str) -> tuple[Path, Path]:
    """Download the model and its vision projector once; return their paths."""
    spec = MODELS[choice]
    target = models_dir / spec["repo"].split("/")[-1]  # e.g. ~/.local/share/gungnir/models/gemma-4-E2B-it-GGUF
    model, mmproj = target / spec["model"], target / spec["mmproj"]
    if model.is_file() and mmproj.is_file():
        return model, mmproj  # already downloaded
    try:
        # Imported here so --help works even without the package.
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub is not installed. Activate the project's venv (source .venv/bin/activate) "
                 "or run:  pip install huggingface_hub")
    log(f"Downloading Gemma 4 {choice.upper()} from {spec['repo']} (about {spec['size_mib'] // 1024 + 1} GB, once)")
    for filename in (spec["model"], spec["mmproj"]):
        print(f"    {filename}", flush=True)
        # local_dir: save the real file in our folder (not only in Hugging Face's cache).
        hf_hub_download(repo_id=spec["repo"], filename=filename, local_dir=str(target))
    return model, mmproj


# --------------------------------------------------------------------------------------------------------------------
# Step 3: GPU or CPU?
# --------------------------------------------------------------------------------------------------------------------
def choose_device(requested: str, cuda_build: bool, model_mib: int, reserve_mib: int) -> tuple[str, bool, str]:
    """Return (device, offload_mmproj, explanation). device is "gpu" or "cpu".

    requested:  auto | gpu | cpu
    cuda_build: llama-server was built with CUDA
    model_mib:  model + vision projector size (MiB)
    reserve_mib: GPU memory to leave free for the grasp server, FastSAM and Gazebo
    """
    if requested == "cpu":
        return "cpu", False, "--device cpu"
    if not cuda_build:
        if requested == "gpu":
            print("    WARNING: --device gpu, but llama-server was built without CUDA; using the CPU.")
        return "cpu", False, "llama-server was built without CUDA"
    free = nvidia_smi("memory.free")  # MiB free on the GPU right now
    if free is None:
        return "cpu", False, "nvidia-smi does not report the GPU"
    budget = int(float(free)) - reserve_mib  # what we may use without squeezing the other GPU programs
    need = model_mib + GPU_OVERHEAD_MIB  # what the whole model needs on the GPU
    if requested == "gpu" or budget >= need:
        # Whole model fits (or the user insists): llama.cpp's --fit keeps reserve_mib free in any case.
        return "gpu", budget >= need, f"{free} MiB free, {reserve_mib} MiB reserved, model needs ~{need} MiB"
    if budget >= MIN_USEFUL_GPU_MIB:
        # Part of the model fits: --fit puts as many layers on the GPU as the budget allows; the vision projector
        # stays on the CPU so it does not eat into that budget.
        return "gpu", False, (f"{free} MiB free, {reserve_mib} MiB reserved: part of the model on the GPU "
                              f"(it needs ~{need} MiB for all of it)")
    return "cpu", False, (f"only {free} MiB free on the GPU and {reserve_mib} MiB are reserved for the grasp server, "
                          "FastSAM and Gazebo")


def server_already_running(host: str, port: int) -> bool:
    """True if something already answers llama-server's GET /health on host:port.

    llama-server answers /health with 200 when the model is loaded and 503 while it is still loading; both mean a
    server is there. Used so that a second start (e.g. a ros2 launch while one was started by hand) reuses the
    running server instead of failing with "address already in use".
    """
    # 0.0.0.0 means "all interfaces" when listening; to connect, ask the local machine.
    address = "127.0.0.1" if host in ("0.0.0.0", "") else host
    try:
        with urllib.request.urlopen(f"http://{address}:{port}/health", timeout=1.0):
            return True  # 200: running and ready
    except urllib.error.HTTPError:
        return True  # 503 etc.: running (still loading the model)
    except (urllib.error.URLError, OSError):
        return False  # nothing listening there


def server_command(server: Path, model: Path, mmproj: Path, device: str, offload_mmproj: bool,
                   reserve_mib: int, host: str, port: int) -> list[str]:
    """The llama-server command line (options as documented for release b12940)."""
    cmd = [str(server),
           "-m", str(model),                 # the language model
           "--mmproj", str(mmproj),          # the vision projector: without it the model cannot see images
           "--alias", MODEL_ALIAS,           # the model name the client sends ("gemma-4")
           "--host", host, "--port", str(port),
           "-c", str(CONTEXT_TOKENS),        # context size (tokens)
           "--reasoning-budget", "0"]        # no "thinking" before the answer: faster, and LLM.py wants plain JSON
    if device == "gpu":
        # -ngl auto + --fit on: llama.cpp puts as many layers on the GPU as fit while leaving --fit-target MiB free.
        cmd += ["-ngl", "auto", "--fit", "on", "--fit-target", str(reserve_mib)]
        if not offload_mmproj:
            cmd += ["--no-mmproj-offload"]
    else:
        cmd += ["-ngl", "0", "--no-mmproj-offload"]  # everything on the CPU
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--install-only", action="store_true", help="build llama-server and download the model, then exit")
    parser.add_argument("--model", choices=sorted(MODELS), default=os.environ.get("GUNGNIR_LLM_MODEL", "e2b"),
                        help="Gemma 4 size: e2b (smaller, ~3.2 GB) or e4b (better, ~4.9 GB). Default: $GUNGNIR_LLM_MODEL or e2b")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default=os.environ.get("GUNGNIR_LLM_DEVICE", "auto"),
                        help="where to run the model (default: $GUNGNIR_LLM_DEVICE or auto)")
    parser.add_argument("--gpu-reserve-mib", type=int, default=int(os.environ.get("GUNGNIR_LLM_GPU_RESERVE", "2560")),
                        help="GPU memory (MiB) to leave free for the grasp server, FastSAM and Gazebo (default 2560)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (default 127.0.0.1: only this PC; the client runs here too)")
    parser.add_argument("--port", type=int, default=8080, help="port (default 8080, the client's default LLM_URL port)")
    parser.add_argument("--llama-cpp-tag", default=LLAMA_CPP_TAG, help=f"llama.cpp release to build (default {LLAMA_CPP_TAG})")
    parser.add_argument("--rebuild", action="store_true", help="build llama-server again even if it is up to date")
    parser.add_argument("--no-install", action="store_true",
                        help="never build or download: if llama-server or the model is missing, explain and exit "
                             "(used by gungnir.full.launch.py so a launch never starts a long build)")
    args = parser.parse_args()

    llama_dir = Path(os.environ.get("LLAMA_CPP_DIR", DATA_DIR / "llama.cpp")).expanduser()
    models_dir = Path(os.environ.get("GUNGNIR_LLM_MODELS", DATA_DIR / "models")).expanduser()

    # A server already answering on this port (started by hand, or by an earlier launch that is still running):
    # use it instead of starting a second one, which would fail with "address already in use".
    if not args.install_only and server_already_running(args.host, args.port):
        log(f"A llama-server is already running on port {args.port}; the client will use it. Nothing to start.")
        return 0

    if args.no_install:
        # Started by the launch file: only check that everything is in place, never build or download (that can
        # take half an hour and would look like a hung launch).
        spec = MODELS[args.model]
        target = models_dir / spec["repo"].split("/")[-1]
        missing = [str(p) for p in (llama_dir / "src" / "build" / "bin" / "llama-server",
                                    target / spec["model"], target / spec["mmproj"]) if not p.is_file()]
        if missing:
            print("[llm] LLM cropping is not installed yet, so captures will use the full frame. Missing:\n    "
                  + "\n    ".join(missing)
                  + "\n[llm] Install it once (10-30 min build + ~3 GB download) with the venv active:\n"
                    "    cd ~/Gungnir && python start_llm_server.py --install-only", flush=True)
            return 0  # not an error for the launch: the client simply works without cropping

    # Steps 1 and 2: build and download (each only if needed).
    server, build_info = build_llama_server(llama_dir, args.llama_cpp_tag, args.rebuild)
    model, mmproj = download_model(models_dir, args.model)
    log(f"llama-server: {server} ({'CUDA' if build_info['cuda'] else 'CPU-only'} build of {build_info['tag']})")
    print(f"    model:  {model}\n    mmproj: {mmproj}")
    if args.install_only:
        log("Installed. Start the server with:  python start_llm_server.py")
        return 0

    # Step 3: GPU or CPU.
    device, offload_mmproj, why = choose_device(args.device, build_info["cuda"], MODELS[args.model]["size_mib"],
                                                args.gpu_reserve_mib)
    log(f"Running Gemma 4 {args.model.upper()} on the {device.upper()} ({why})")

    # Environment for llama-server.
    env = os.environ.copy()
    if device == "cpu":
        # Hide the GPU completely so the CUDA build does not allocate any GPU memory (the grasp server needs it).
        env["CUDA_VISIBLE_DEVICES"] = ""
    if build_info["cuda"] and build_info.get("nvcc"):
        lib = cuda_lib_dir(Path(build_info["nvcc"]))
        if lib is not None:
            # Make sure the toolkit's CUDA libraries are found at run time.
            env["LD_LIBRARY_PATH"] = f"{lib}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else str(lib)

    # Step 4: start. The client's defaults already match (LLM_URL=http://localhost:8080, LLM_MODEL=gemma-4), so the
    # export line is only needed for a different host or port.
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"    The client finds this server at {url}"
          + ("" if args.port == 8080 else f"  (before launching:  export LLM_URL={url})"))
    print("    Wait for 'listening on http://...' below (after 'model loaded'); stop with Ctrl-C.\n", flush=True)
    cmd = server_command(server, model, mmproj, device, offload_mmproj, args.gpu_reserve_mib, args.host, args.port)
    print("    $", " ".join(cmd), flush=True)
    # Replace this Python process with llama-server (Ctrl-C then goes straight to it).
    os.execve(cmd[0], cmd, env)
    return 0  # not reached


if __name__ == "__main__":
    sys.exit(main())
