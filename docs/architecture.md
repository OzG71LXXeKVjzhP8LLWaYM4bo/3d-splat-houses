# Architecture

How a phone video becomes a browser tour, step by step, with the code that does each part.

## Overview

```
Browser (web/)                         Modal (backend/)
 index.html ── POST /jobs ──────────►  api (FastAPI, CPU)            app.py
                                         └─ spawn process_scene ──►  process_scene (L40S)   pipeline.py
                                                                       1 frames             frames.py
                                                                       2 poses + depth ──►  COLMAP (CPU, same container)
                                                                                        └►  da3_reconstruct (H100)  da3.py
                                                                       3 preview  ──────►  ct3d_reconstruct (L40S) ct3d.py
                                                                       4 train (gsplat)     gsplat_init.py
                                                                       5 export (.sog)
 index.html ◄─ GET /jobs/<id> (poll 5 s) ── modal.Dict "splat-jobs"
 viewer.html ◄─ GET /scenes/<id>/… ──────── modal.Volume "splat-data"
```

### Shared state (`backend/common.py`)

| Object | Purpose |
|---|---|
| Volume `splat-data` (mounted at `/data`) | Videos, hand-off folders between GPU functions, and outputs, all under `jobs/<id>/` |
| Volume `splat-models` (mounted at `/models`) | Hugging Face cache for DA3 and 3DCT weights (`HF_HOME`) |
| Dict `splat-jobs` | Job status records that the web UI polls |

### Container images

Each model needs its own software stack, so each GPU step runs in its own image. All Python packages are installed with uv (`uv_pip_install`, and `uv pip install --system` for source builds):

| Image | Runs | Stack |
|---|---|---|
| `web_image` | `api` | Python 3.11, FastAPI, no GPU |
| `gpu_image` | `process_scene`: ffmpeg, COLMAP, gsplat, splat-transform | CUDA 12.4 devel, torch 2.4.1, gsplat v1.5.3 (compiled at build), Node 22 |
| `da3_image` | `da3_reconstruct` | torch 2.5.1, xformers, Depth Anything 3 |
| `ct3d_image` | `ct3d_reconstruct`, `ct3d_smoke` | CUDA 13.0 devel, Python 3.11, torch 2.9, flash-attn, 3DCT repo at a pinned commit |

GPU functions exchange data through the Volume. The caller copies inputs into `jobs/<id>/<step>/` and commits. The callee reloads, writes `out/` and commits. The caller then reloads, copies the results back to local disk and deletes the hand-off folder (`pipeline.volume_workdir`).

## Step 0: Upload (`app.py`)

`POST /jobs` (multipart field `video`, query `name`):
1. checks the extension (`.mp4 .mov .m4v .webm .mkv`);
2. streams the file to `/data/jobs/<id>/input.<ext>` in 8 MB chunks and commits;
3. writes `{status: "queued"}` to the Dict;
4. calls `process_scene.spawn(id)` and returns `{id}` without waiting.

`modal run app.py --video x.mp4` does the same from the CLI (`_upload_job`) and waits for the report.

## Step 1: Frames (`frames.py`)

1. ffmpeg samples **3 fps** and scales the long side to **1600 px**.
2. The frames are split into about **250 equal windows**, and the **sharpest** frame in each window is kept, measured by the variance of the Laplacian. This keeps even coverage of the walk while dropping motion blur.
3. Fewer than 20 frames fails the job.

## Step 2: Camera poses and depth (`pipeline.py`, `da3.py`)

Chosen by `pose_method` (default `auto`):

| Method | What runs |
|---|---|
| `colmap` | COLMAP only |
| `colmap_da3` | COLMAP, then DA3 **conditioned on COLMAP poses** for dense depth at COLMAP's scale |
| `da3` | DA3 only (pose-free) |
| `auto` | `colmap_da3`; if COLMAP raises `PoseError`, falls back to `da3` |

### COLMAP (`solve_poses_colmap`, CPU)
1. `feature_extractor`: SIFT, one shared `SIMPLE_RADIAL` camera, at most 8192 features per image.
2. `sequential_matcher` with overlap 15. Video frames only need to match their neighbours.
3. `glomap mapper` if installed, otherwise `colmap mapper`.
4. Keeps the largest reconstructed model. If it holds **fewer than 60%** of the frames, it raises `PoseError` with filming advice.
5. `image_undistorter` produces a PINHOLE dataset (`images/` plus `sparse/`).
6. Saves a copy of this sparse model as `colmap_sparse`. 3DCT uses it later, because DA3 overwrites `sparse/`.

### Depth Anything 3 (`da3_reconstruct`, H100)
1. Loads `depth-anything/DA3-LARGE-1.1` and runs one `inference()` over all frames at `process_res=504` with `ref_view_strategy="first"`.
   - **Pose-free:** DA3 predicts poses (world-to-camera, OpenCV), intrinsics and z-depth.
   - **Conditioned:** COLMAP's poses and intrinsics are passed in. DA3 keeps them and rescales its depth to COLMAP units.
2. DA3 resizes frames (to multiples of 14, without cropping), so intrinsics are scaled back to full resolution separately per axis.
3. **Dense points:** per frame it keeps pixels above DA3's 40th confidence percentile and below the 98th depth percentile, which drops windows. It samples evenly to **about 600k points** in total and back-projects them to world space.
4. Writes a COLMAP text model (`colmap_io.write_text_model`), which `colmap model_converter` turns into binary:
   - one shared PINHOLE camera (COLMAP's, or DA3's median);
   - every point records the pixel it came from, which gsplat's `--depth_loss` uses to **supervise depth**.

### Viewer metadata (`write_meta` → `meta.json`)
Computed from the final camera poses:
- `up`: the average camera up vector. COLMAP/DA3 worlds have arbitrary orientation, but people hold phones upright.
- `start`: the first frame's position and viewing direction.
- `center` and a sample of `cameras`, used to frame the Overview view.
- `antialiased: true`: the viewer must render the splat with anti-aliasing to match training.

## Step 3: Instant preview with 3D Consistency Tokens (`ct3d.py`, L40S)

Runs when `preview=True` (the default) or `recon="ct3d_init"`. It is **non-fatal**: any error, or a portrait video, is recorded in `preview_error`, and training continues.

1. **Inputs:**
   - undistorted `images/`;
   - a sparse model: COLMAP's when COLMAP ran (what 3DCT was trained on), otherwise DA3's.
2. **Views:** at most **64** context frames, evenly spaced (`ct3d_math.select_views`). When evaluating, every 8th frame is held out, the same split gsplat uses.
3. **Loading:** the **repo's own `DatasetColmap`** does the work, so the inputs match the authors' exactly:
   - point visibility filter: points seen by context views, one per pixel;
   - camera normalization: the farthest camera at distance 1;
   - resize to 544×960.
4. **Normalization check:** `ct3d_math.canonical_frame` recomputes the normalization so it can be inverted, and checks the result against the loader's cameras (it fails if they differ by more than 1e-3).
5. **Points:** at most 40k points, about 5k tokens, which matches the paper.
6. **Forward pass:** one pass with the posed `dl3dv_544x960.pt` checkpoint, in bf16.
7. **Output:** one Gaussian per pixel per view, about 33M at 64 views.
8. **Pruning:** drops Gaussians with opacity below 0.05, then keeps the top **1.5M** by opacity × size. Opacity uses the DC term of 3DCT's view-dependent opacity.
9. **Back to world:** `ct3d_math.to_world` maps everything back to the COLMAP/DA3 world, so the existing `meta.json` still applies:
   - means: `x = R·(x_n/s) + t`
   - log-scales: minus `log s`
   - quaternions: `q_R ⊗ q`
   - SH band 1: rotated; band 2: dropped.
10. **Outputs:**
    - `preview.ply` via gsplat's `export_splats`, converted to `preview.sog`, after which `preview_ready=true` is set;
    - `init.npz`, the top 1M Gaussians, for step 4.

## Step 4: Training (`pipeline.train_gsplat`)

gsplat's `simple_trainer.py mcmc` runs with these flags:

| Flag | Why |
|---|---|
| `--strategy.cap-max 1500000` | caps the Gaussian count so the result stays web-sized |
| `--app_opt` | per-frame exposure and white balance; phone auto-exposure changes between rooms |
| `--antialiased` | less shimmer up close |
| `--no-normalize-world-space` | keeps the COLMAP/DA3 frame, so `meta.json` and the preview line up |
| `--depth_loss` | DA3 methods: depth supervision from the dense points |
| `--pose_opt` | `da3`: refines the feed-forward poses |
| `--test_every 8` / `100000` | evaluation split / train on every frame |

- `recon="train"`: starts from the SfM or DA3 points and runs **30k** steps.
- `recon="ct3d_init"`: runs `gsplat_init.py` instead, for **10k** steps.
  - The wrapper executes the trainer's code and wraps `create_splats_with_optimizers`.
  - After the normal init it swaps in the 3DCT means, scales, rotations, opacities and colours. With `--app_opt`, colours become `logit(rgb)` plus random features.
  - Then it runs the trainer's own `__main__` block unchanged.

## Step 5: Export

1. Copies the final PLY to `jobs/<id>/scene.ply`.
2. Runs `splat-transform` to produce `scene.sog`, about 10× smaller.
3. Writes `report.json` with the method used, the 3DCT stats, metrics, per-stage timings and the `.sog` size.
4. Sets `status: done`.

On failure, the status becomes `failed` with the stage and a readable error, and the local work directory is always deleted.

## Viewer (`web/`)

- **Upload page** (`index.html`, `src/upload.ts`):
  - upload with a progress bar (XHR);
  - polls each running job;
  - shows **Instant preview** once `preview_ready` is set, and the tour link once the job is `done`.
- **Viewer** (`viewer.html`, `src/viewer.ts`), built on PlayCanvas 2.24:
  - loads `meta.json`, then `scene.sog` (or `preview.sog` with `&variant=preview`) as a `gsplat` asset;
  - rotates the scene so `meta.up` points to +Y;
  - turns on anti-aliased rendering for gsplat-trained scenes only, because 3DCT renders without it;
  - camera uses PlayCanvas `CameraControls`, with two modes:
    - **Walk:** fly mode, WASD and drag to look, starting at the first filmed position;
    - **Overview:** orbit around the scene centre.
  - In preview mode a banner polls the job and links to the full tour when it is done.
  - `?url=<splat>` loads any public `.ply` or `.sog` without the backend.

## Status record (Dict `splat-jobs`)

```json
{
  "id": "…", "name": "…", "status": "queued|running|done|failed",
  "stage": "frames|poses|depth|preview|train|export|done", "stage_label": "Training splat",
  "frames": 248, "used_method": "colmap_da3", "preview_ready": true, "preview_error": null,
  "timings": {"frames": 42.1, "poses": 610.4}, "metrics": {}, "error": null
}
```
