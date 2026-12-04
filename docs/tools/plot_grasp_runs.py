#!/usr/bin/env python3
# =====================================================================================================
# AI use statement:
#   Written by Claude (Anthropic; Claude Opus 5.5 via claude.ai), December 2026, at the request of
#   Ryan Poliquin, to make the results figure and tables for the final README from the capture runs
#   saved by the Gungnir client. The author has not yet run or reviewed this script.
# =====================================================================================================
"""
plot_grasp_runs.py - summarise saved Gungnir captures as one results figure for the README.

Every "Capture & Run" in the Gungnir client saves a folder <runs>/<date-time>/ that holds:
    meta.json   - run information written by the client: "seconds" (grasp inference time as the client
                  measured it), "num_grasps", "best_score", "forward_passes", "prompt", and "crop"
                  (whether the LLM crop was applied, and why not)
    result.npz  - the server's answer, including "scores" (one quality score per predicted grasp)

This script reads every run folder it is given and draws two panels side by side:
    (a) grasp inference time of every capture, grouped by the number of forward passes
        (one dot per capture, a black line at each group's median, also given in the axis label)
    (b) histogram of all predicted grasp scores, pooled over every readable capture

It also prints Markdown tables (per-group timing, and every pick-by-name capture) to paste into the README.

Usage (from the repository root, with the .venv active):
    python docs/tools/plot_grasp_runs.py
    python docs/tools/plot_grasp_runs.py --runs output/runs other/runs --out docs/media/results.png
"""

import argparse          # command-line options (--runs, --out)
import json              # reads meta.json
import zipfile           # opens result.npz (an .npz file is a zip archive of .npy arrays)
from pathlib import Path # path handling that works on Linux and Windows

import numpy as np                # array maths, medians
import matplotlib                 # plotting library
matplotlib.use("Agg")             # draw to a file only; no window is needed (works over SSH / in WSL)
import matplotlib.pyplot as plt   # the plotting interface

# ---------------------------------------------------------------------------------------------
# Colours: one hue for data (the "series 1" blue) and neutral greys for text and guides, so the
# figure reads the same in colour and in a black-and-white print of the README PDF.
# ---------------------------------------------------------------------------------------------
DATA_BLUE = "#257de0"      # dots and histogram fill
TEXT_PRIMARY = "#191919"   # titles and labels
TEXT_SECONDARY = "#666666" # axis ticks, notes, median lines
GRID_GREY = "#e5e5e5"      # recessive horizontal grid

# Both places the client has saved captures to over the semester (repository root first, then the
# ROS 2 package's scripts folder, which is the default output folder since the ROS 2 client).
DEFAULT_RUN_DIRS = ["output/runs", "ws_fanuc/src/gungnir/scripts/output/runs"]


def read_scores(result_file: Path) -> np.ndarray:
    """Return the per-grasp scores stored in result.npz, or an empty array if they cannot be read.

    Only the "scores" member is read, straight out of the zip archive, with allow_pickle=False so a
    data file can never execute Python code. Some committed result.npz files are damaged (a binary file
    changed by line-ending conversion); those are reported and skipped for the score histogram only.
    """
    try:
        with zipfile.ZipFile(result_file) as archive, archive.open("scores.npy") as member:
            return np.lib.format.read_array(member, allow_pickle=False).astype(float).ravel()
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as err:
        print(f"warning: could not read scores from {result_file} ({err}); time used, scores skipped")
        return np.array([])


def load_runs(run_dirs):
    """Return a list of dicts, one per completed capture, from every folder in run_dirs.

    A capture counts as completed when meta.json has an inference time ("seconds"). Captures that were
    cancelled or failed before inference have no time and are skipped (they are counted and reported).
    """
    runs, skipped = [], 0
    for runs_dir in map(Path, run_dirs):
        if not runs_dir.is_dir():
            print(f"note: {runs_dir} not found, skipped")
            continue
        for folder in sorted(p for p in runs_dir.iterdir() if p.is_dir()):  # sorted = time order
            meta_file = folder / "meta.json"
            if not meta_file.exists():
                skipped += 1
                continue
            meta = json.loads(meta_file.read_text())
            if meta.get("seconds") is None:
                skipped += 1  # capture did not reach the grasp server
                continue
            result_file = folder / "result.npz"
            scores = read_scores(result_file) if result_file.exists() else np.array([])
            crop = meta.get("crop") or {}
            runs.append({
                "id": meta.get("id", folder.name),           # e.g. 20261023-114913
                "seconds": float(meta["seconds"]),           # client-measured inference time
                "num_grasps": int(meta.get("num_grasps") or 0),
                "best_score": meta.get("best_score"),        # None when no grasp was found
                "forward_passes": int(meta.get("forward_passes", 0)),
                "prompt": meta.get("prompt") or "",
                "crop": crop,
                "scores": scores,
            })
    print(f"{len(runs)} completed captures, {skipped} incomplete captures skipped")
    return runs


def style_axis(ax):
    """Apply the shared, quiet axis style: no top/right frame, light horizontal grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.yaxis.grid(True, color=GRID_GREY, linewidth=0.8)
    ax.set_axisbelow(True)  # grid behind the data


def main():
    # --- command-line options --------------------------------------------------------------
    parser = argparse.ArgumentParser(description="Plot inference time and grasp scores of saved captures")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUN_DIRS, help="folders that hold run folders")
    parser.add_argument("--out", default="docs/media/results_grasp_runs.png", help="PNG file to write")
    args = parser.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit("No completed captures found")

    # --- group the captures by the number of forward passes (the server's speed/quality knob) --------
    groups = sorted({r["forward_passes"] for r in runs})            # e.g. [2, 3, 5]
    times = {g: np.array([r["seconds"] for r in runs if r["forward_passes"] == g]) for g in groups}
    all_scores = np.concatenate([r["scores"] for r in runs])
    n_scored = sum(1 for r in runs if r["scores"].size)              # captures whose scores were readable

    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)

    # (a) one dot per capture, spread sideways a little so equal times do not hide each other
    rng = np.random.default_rng(0)  # fixed seed: the figure is the same every time it is made
    for i, g in enumerate(groups):
        t = times[g]
        x = i + rng.uniform(-0.12, 0.12, size=t.size)                # small horizontal jitter
        ax_t.scatter(x, t, s=36, color=DATA_BLUE, edgecolor="white", linewidth=1, zorder=3)
        med = float(np.median(t))
        ax_t.hlines(med, i - 0.3, i + 0.3, color=TEXT_PRIMARY, linewidth=1.5, zorder=4)  # median line
    # The median goes in the axis label instead of next to the dots, where it would cover them.
    ax_t.set_xticks(range(len(groups)),
                    [f"{g} forward passes\nn = {times[g].size}, median {np.median(times[g]):.2f} s" for g in groups])
    ax_t.set_xlim(-0.5, len(groups) - 0.5)
    ax_t.set_ylim(bottom=0)
    ax_t.set_ylabel("seconds", fontsize=9, color=TEXT_SECONDARY)
    ax_t.set_title("(a) Grasp inference time per capture", fontsize=10, color=TEXT_PRIMARY, loc="left")
    style_axis(ax_t)

    # (b) distribution of every predicted grasp score
    ax_s.hist(all_scores, bins=20, range=(0, 1), color=DATA_BLUE, edgecolor="white", linewidth=1)
    ax_s.set_xlabel("Contact-GraspNet grasp score", fontsize=9, color=TEXT_SECONDARY)
    ax_s.set_ylabel("number of grasps", fontsize=9, color=TEXT_SECONDARY)
    ax_s.set_title(f"(b) Scores of all {all_scores.size:,} predicted grasps ({n_scored} captures)",
                   fontsize=10, color=TEXT_PRIMARY, loc="left")
    style_axis(ax_s)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)  # create docs/media/ if needed
    fig.savefig(args.out, facecolor="white")
    print(f"wrote {args.out}")

    # --- Markdown table 1: timing and grasp counts per forward-pass setting --------------------------
    print("\n| Forward passes | Captures | Inference time median (min-max), s | Grasps median (min-max) | Best score median |")
    print("|---|---|---|---|---|")
    for g in groups:
        sel = [r for r in runs if r["forward_passes"] == g]
        n = np.array([r["num_grasps"] for r in sel])
        best = [r["best_score"] for r in sel if r["best_score"] is not None]
        print(f"| {g} | {len(sel)} | {np.median(times[g]):.2f} ({times[g].min():.2f}-{times[g].max():.2f}) "
              f"| {np.median(n):.0f} ({n.min()}-{n.max()}) | {np.median(best):.2f} |")

    # --- Markdown table 2: every capture that had a pick-by-name prompt -------------------------------
    print("\n| Capture | Prompt | Crop applied | Reason if not | Grasps | Best score |")
    print("|---|---|---|---|---|---|")
    for r in runs:
        if r["crop"]:  # only captures made after LLM cropping existed record a "crop" entry
            bs = f"{r['best_score']:.2f}" if r["best_score"] is not None else "n/a"
            print(f"| {r['id']} | {r['prompt']} | {r['crop'].get('applied')} | {r['crop'].get('reason') or ''} "
                  f"| {r['num_grasps']} | {bs} |")


if __name__ == "__main__":
    main()
