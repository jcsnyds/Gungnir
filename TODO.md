# TODO — Gungnir

## Current Milestone: LLM-based image cropping before segmentation

**Status:** 🚧 implemented and stub-tested (2026-11-30); not yet verified on hardware

Verified without hardware: overlay/scene/meta/npz writers, projection math, crop selection and all fallback
paths (empty prompt, zero detections, unreachable server, bad/tiny boxes) via a stubbed harness.
Not verified: a live `llama-server` call from the camera machine and a real full-frame vs cropped grasp
comparison (needs the GPU server + L515).

**Status Update by Human** (2026-12-3)
Verfied LLM implementation on hardware. Pipeline works for a real world grasp.

**Goal:** Pick an object by name. The user types a prompt into the web UI (e.g. "the blue mug"); Gemma4 (via `LLM.py` and an OpenAI-compatible `llama-server`) draws a bounding box on the captured RGB frame, the image is cropped to that box, and only the cropped image is sent to the segmentation stage.

**Why:** FastSAM (and the depth/rgb data sent to Contact-GraspNet) currently process the full frame on every capture. Cropping to the requested object before segmentation cuts the segmentation compute while keeping grasp prediction behaviour intact.

**Current state (verified 2026-11-30):** The prompt box exists in the UI but "is saved with each capture, not used by the model yet" (README.md, "Project status"). `Gungnir_Client_ROS2.py` `/api/capture` has an explicit `# TODO: Add image cropping based on "prompt"` marker and feeds the full `rgb` image straight to `SegmentationModel.segment()`.

### Key design facts (do not re-derive)

- **Integration point:** `/api/capture` in `Gungnir_Client_ROS2.py` (around the `# TODO: Add image cropping based on "prompt"` marker).
- **K-matrix shift:** after cropping to `[y0:y1, x0:x1]`, the new principal point is `cx - x0, cy - y0`; `fx`/`fy` are unchanged. `draw_overlay()` projects grasps with `K[0,0]*x/z + K[0,2]`, so a shifted principal point keeps old grasp poses projecting into the same cropped pixels. Never mutate the shared `K` in place — shallow-copy it.
- **Fallback-first design:** cropping is an optimization. On any failure (empty prompt, zero detections, unreachable `llama-server`, `openai`/parse error, tiny box) the capture must proceed with the full frame and record the reason in `meta.json`. Never fail the whole capture because the cosmetic optimizer failed.
- **Server contract:** the client saves `input.npz` with keys `depth`, `K`, `rgb`, `seg_map`. The server reads `depth`/`K`/`rgb`; the `seg_map` key is *not* consumed by the grasp model today (its loader looks for `segmap`/`seg`, and the server runs with `local_regions=False, filter_grasps=False`). Cropping reduces the arrays regardless; do not claim the model uses the map.
- **Two FastSAM instances exist** (one in `CameraFeed.__init__` for the live stream, one in the capture route). Crop only the capture path — the live stream runs per-frame and cannot afford an LLM call.

### Task Breakdown

- [ ] **1. Component analysis & requirement gathering**
  - [x] Confirm every reader/writer of the capture arrays (overlay, `scene.json`, `input.npz`/`result.npz`, client meta) still works after cropping. (Verified with real cv2/plotly against a synthetic cropped run.)
  - [ ] Confirm whether the camera machine can reach the `llama-server` (endpoint shape confirmed via `LLM.py`: OpenAI-compatible base URL + model name, `$LLM_URL`/`$LLM_MODEL`, CLI flags; reachability not verifiable without the machine). *Dec 2026: `start_llm_server.py` now runs the server on the client PC itself (`http://localhost:8080`, model `gemma-4` = the client defaults), GPU when there is room, otherwise CPU. Not yet run on hardware.*
- [x] **2. LLM integration**
  - [x] Extend `LLM.py` `_BBOX_SCHEMA` with a `confidence` field (0–1) and add it to the system prompt and the result dict; keep `bbox_xyxy` pixel output and clamping.
  - [x] Import `LLM.py` lazily inside the capture route (it imports `openai`; added to `requirements.txt` in Dec 2026, but the lazy import stays so a missing package still falls back); never import at module top level.
  - [x] Add CLI args to `main()`: `--llm-url`, `--llm-model`, `--llm-timeout`, `--no-llm`, `--llm-min-size`.
- [x] **3. Cropping implementation**
  - [x] Add a `crop_frame()` helper: crop `depth`/`rgb`/`seg_map` to `[y0:y1, x0:x1]`, return the shifted `K` (shallow-copy, never mutate in place) and the crop metadata `{x0, y0, x1, y1, label, confidence, reason}`.
  - [x] Guard against empty/tiny boxes (< `--llm-min-size` px on either side) → return `None` (caller falls back to full frame).
    *Dec 2026, at the author's request: superseded. The first hardware test rejected a 69x56 px box in simulation, so the box is now grown instead (`expand_box()`: `--llm-pad` 0.5 on every side, at least `--llm-min-size` 128 px, kept inside the image); only an empty region still falls back. The result views now show the original full frame (`full.npz`).*
- [x] **4. Pipeline update**
  - [x] In `/api/capture`: read prompt → if non-empty and LLM enabled, call `get_bounding_boxes()` **before** acquiring `lock` (the LLM call can take seconds) → re-check state after the call → pick best detection (highest confidence; largest box as fallback) → crop → `seg_model.segment(cropped_rgb)` → save cropped npz with shifted `K` → record crop info in `meta.json`.
  - [x] Wrap the whole LLM step in try/except; on any failure, fall back to the full frame and log the reason.
- [x] **5. UI & UX enhancements**
  - [x] Update the prompt-box placeholder and the header comment ("saved with each capture, not used by the model yet" → "drives cropping before segmentation").
  - [x] Optionally show the crop box/label in the overlay for auditability. (Label + confidence drawn under the caption; summary line in the UI.)
- [ ] **6. Validation & testing**
  - [x] Projection test: a known 3D point projects to the same cropped pixel before/after the `K` shift.
  - [x] Stubbed-LLM capture test: crop applied, `input.npz` contains cropped arrays with shifted `K`, `meta.json` records the crop.
  - [ ] Full-frame vs cropped comparison on a saved frame: grasps still found, scores in a sane range. (Needs the GPU server + FastSAM; blocked without hardware.)
  - [x] Confirm empty prompt / zero detections / unreachable server all fall back to the full frame cleanly (no crash, no hung capture).

### Out of scope (do not do without explicit request)

- Fixing the `seg_map` → `segmap` key mismatch and making the grasp model actually use the segmentation map (`local_regions=False, filter_grasps=False` in `ContactGraspnet_Server.py`). Separate task; recorded here for visibility.
- Cropping the live browser stream (per-frame LLM calls are too slow).
- Any change to grasp scoring, move planning, or the robot.

## Known pre-existing defects (do not silently fix)

- `seg_map` saved in `input.npz` is ignored by the grasp server today (wrong key name; see above).
- `Gungnir_Client_ROS2.py` holds the whole capture under a single lock; the LLM call adds latency to that lock. Treat the LLM call as pre-lock work; keep the segment+save section under the lock.

---

AI use: Claude (Anthropic; Claude Opus 5.5 via claude.ai), December 2026, updated the two italic/parenthetical notes
about `llama-server` reachability and the `openai` dependency above, after adding `start_llm_server.py` and adding
`openai` to `requirements.txt`, and the note under the tiny-box guard about the box padding. The rest of this file is
unchanged.
