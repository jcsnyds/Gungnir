#!/usr/bin/env python3
# =====================================================================================================
# AI use statement:
#   Written by Claude (Anthropic; Claude Opus 5.5 via claude.ai), December 2026, at the request of
#   Ryan Poliquin, to assemble the comparison figures in the final README from overlay images that the
#   Gungnir client saved during sample runs. It only arranges and labels existing images; it does not
#   change any result. The author has not yet run or reviewed this script.
# =====================================================================================================
"""
make_readme_figures.py - build the side-by-side README figures from saved capture overlays.

Each capture folder (<runs>/<date-time>/) has an overlay.jpg: the camera image with every predicted grasp
drawn on it (magenta = best, gold = top 10 %, green = top 30 %, grey = rest) and, for pick-by-name captures,
the LLM crop region in cyan. This script puts chosen overlays next to each other with a caption bar above
each panel and writes them to docs/media/:

    gallery_simulation.jpg          full-frame captures of the simulated table from two arm positions
    pick_by_name.jpg                the LLM crop around the named object, in simulation and on real depth

Only successful-looking captures are used (the best grasp is on the intended object). The October captures in
output/runs/ are not used: their overlays were drawn before the grasp drawing was corrected.

Usage (from the repository root):
    python docs/tools/make_readme_figures.py
"""

from pathlib import Path                         # path handling
from PIL import Image, ImageDraw, ImageFont      # Pillow: open, paste, draw text, save

# Where the client has saved captures since November (the ROS 2 package's scripts folder).
NEW_RUNS = Path("ws_fanuc/src/gungnir/scripts/output/runs")
OUT_DIR = Path("docs/media")

PANEL_W, PANEL_H = 640, 480    # every panel is scaled to the camera resolution
CAPTION_H = 54                 # height of the caption bar above each panel
GAP = 8                        # white gap between panels
TEXT = (25, 25, 25)            # caption text colour (near black)
SUBTEXT = (102, 102, 102)      # second caption line (grey)


def load_font(size: int):
    """Return a TrueType font if one is installed (sharper), otherwise Pillow's built-in font."""
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT = load_font(19)        # first caption line
FONT_SMALL = load_font(15)  # second caption line


def panel(overlay: Path, title: str, subtitle: str) -> Image.Image:
    """Return one captioned panel: a caption bar on top of the overlay, scaled to 640 x 480.

    Small overlays (the early tiny LLM crops are only ~72 x 80 px) are enlarged with NEAREST so the
    pixels stay visibly blocky: the reader should see that the model really got a tiny image.
    """
    img = Image.open(overlay).convert("RGB")
    small = img.width < PANEL_W // 2
    img = img.resize((PANEL_W, PANEL_H) if not small else _fit(img), Image.NEAREST if small else Image.LANCZOS)
    tile = Image.new("RGB", (PANEL_W, CAPTION_H + PANEL_H), "white")
    # centre the image under the caption (only matters for the enlarged small crops)
    tile.paste(img, ((PANEL_W - img.width) // 2, CAPTION_H + (PANEL_H - img.height) // 2))
    draw = ImageDraw.Draw(tile)
    draw.text((8, 6), title, font=FONT, fill=TEXT)
    draw.text((8, 31), subtitle, font=FONT_SMALL, fill=SUBTEXT)
    return tile


def _fit(img: Image.Image):
    """Largest size that keeps the image's aspect ratio and fits in one panel."""
    scale = min(PANEL_W / img.width, PANEL_H / img.height)
    return int(img.width * scale), int(img.height * scale)


def row(panels, out_name: str):
    """Place the panels left to right with a small gap and save as a JPEG in docs/media/."""
    width = len(panels) * PANEL_W + (len(panels) - 1) * GAP
    sheet = Image.new("RGB", (width, CAPTION_H + PANEL_H), "white")
    for i, p in enumerate(panels):
        sheet.paste(p, (i * (PANEL_W + GAP), 0))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / out_name
    sheet.save(out, quality=88, optimize=True)  # JPEG quality 88 keeps grasp lines sharp, files small
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


def main():
    # Only captures where the best grasp (magenta) sits on a sensible object are used as figures.

    # 1. Gallery: full-frame captures of the simulated table from two arm positions
    row([
        panel(NEW_RUNS / "20261122-162057/overlay.jpg", "Simulation, arm position 1",
              "86 grasps, best 0.77 on the red cylinder"),
        panel(NEW_RUNS / "20261122-174723/overlay.jpg", "Simulation, arm position 2",
              "82 grasps, best 0.75 on the red cylinder"),
    ], "gallery_simulation.jpg")

    # 2. Pick by name: the LLM crop (cyan) around the named object, in simulation and on real depth
    row([
        panel(NEW_RUNS / "20261202-235202/overlay.jpg", 'Prompt "blue sphere" (simulation)',
              "crop on the sphere; best grasp on the sphere"),
        panel(NEW_RUNS / "20261203-103744/overlay.jpg", 'Prompt "Red Tape Measure" (real L515)',
              "crop on the tape measure; 92 grasps, best 0.42"),
    ], "pick_by_name.jpg")


if __name__ == "__main__":
    main()
