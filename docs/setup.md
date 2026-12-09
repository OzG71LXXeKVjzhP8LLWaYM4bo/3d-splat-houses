# Setup, running and troubleshooting

## Prerequisites

- Python 3.10+ and Node 20+ locally.
- A [Modal](https://modal.com) account. GPU time is billed per second; check your credits before benchmarking.
- Nothing GPU-related runs locally. All heavy work runs on Modal.

## 1. Install the Modal CLI (project virtual environment)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r backend/requirements.txt pytest numpy   # Windows
# macOS/Linux: .venv/bin/python -m pip install -r backend/requirements.txt pytest numpy
```

## 2. Log in to Modal

```bash
.venv/Scripts/python -m modal setup
```

This opens a browser; approve the request, and a token is saved to `~/.modal.toml`.

**Windows notes:**
- `Error: 'charmap' codec can't encode characters`: the console isn't UTF-8. Prefix Modal commands with `PYTHONUTF8=1 PYTHONIOENCODING=utf-8` (Git Bash), or run `set PYTHONUTF8=1` (cmd) or `$env:PYTHONUTF8=1` (PowerShell) first.
- `The modal command was not found on your path`: use `python -m modal …` from the venv, or activate it first (`.venv\Scripts\activate`).
- **No browser:** create a token in the Modal dashboard (Settings → API Tokens), then run `python -m modal token set --token-id ak-… --token-secret as-…`.

Check it worked: `python -m modal app list` prints a table instead of "Token missing".

## 3. Verify the GPU stacks (recommended first run)

```bash
cd backend
python -m modal run ct3d.py::smoke          # 3DCT: CUDA 13 driver, flash-attn, weights, memory at 16/64 views
```

The first run builds the images, which takes roughly 20–40 minutes in total for `gpu_image` (compiles gsplat), `da3_image` and `ct3d_image`. Later runs reuse them.

## 4. Process a video

```bash
cd backend
python -m modal run app.py --video ../house.mp4                         # defaults: pose_method=auto, recon=train, preview on
python -m modal run app.py --video ../house.mp4 --pose-method da3       # force DA3 poses
python -m modal run app.py --video ../house.mp4 --recon ct3d_init       # 3DCT-initialised training
python -m modal run app.py::bench --video ../house.mp4 --recons train,ct3d_init
```

Use a short (about 60 s) landscape clip of one room for a first test.

## 5. Web app

```bash
python -m modal serve app.py      # dev API with live reload (or: python -m modal deploy app.py)
cp web/.env.example web/.env      # set VITE_API_URL to the printed URL
cd web && npm install && npm run dev
```

Open http://localhost:5173. Without a backend, the viewer can show any public splat:
`http://localhost:5173/viewer.html?url=https://raw.githubusercontent.com/playcanvas/engine/main/examples/assets/splats/biker.compressed.ply`

To deploy, run `npm run build` and serve `web/dist/` from any static host (Cloudflare Pages, Vercel, …).

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/jobs?name=…` | multipart field `video` → `{id}`; starts processing |
| GET | `/jobs` | 50 most recent jobs |
| GET | `/jobs/{id}` | status record (see [architecture](architecture.md#status-record-dict-splat-jobs)) |
| GET | `/scenes/{id}/scene.sog` · `preview.sog` · `scene.ply` · `meta.json` | outputs |

## Useful commands

```bash
python -m modal volume ls splat-data jobs/<id>              # a job's files
python -m modal volume get splat-data jobs/<id>/report.json .
python -m modal volume get splat-data jobs/<id>/scene.ply .
python -m modal app logs splat-houses                       # live logs
```

## Tests

```bash
cd backend && python -m pytest tests -q
cd web && npx tsc --noEmit && npx vite build
```

The backend tests are numpy-only. They cover 3DCT normalisation and its inverse against a port of the repo's shim, Gaussian covariance and SH rotation, view selection, and the gsplat init wrapper. To also check the wrapper against the real trainer source, set `GSPLAT_TRAINER_SRC` to a local `gsplat/examples/simple_trainer.py`.

## Filming tips

- Walk slowly and hold the phone steady. Shoot **landscape**, 4K/30 or 1080p/60. Landscape is required for the instant preview.
- Overlap a lot: walk a slow loop around each room and move through doorways gradually.
- Avoid fast turns, long shots of blank walls, people moving, and aiming at bright windows or mirrors.
- 1–3 minutes per area works best; whole-house videos need chunking, which isn't built yet.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| "Only N% of frames could be placed in 3D" | COLMAP failed. `auto` falls back to DA3 by itself; with `--pose-method colmap`, refilm slower or use `auto` |
| Preview link never appears | See `preview_error` in `GET /jobs/<id>`: portrait video, fewer than 16 frames, or a 3DCT error (check `report.json`) |
| `ct3d.py::smoke` fails importing flash_attn / CUDA errors | Modal's driver can't run CUDA 13: rebuild `ct3d_image` on cu128 torch 2.9 with flash-attn built from source |
| Trainer rejects a flag | Flag names are for gsplat v1.5.3 (`common.GSPLAT_REF`); check `python simple_trainer.py mcmc --help` in `gpu_image` |
| Tour is tilted | `meta.up` comes from the average camera up vector; filming with the phone tilted the whole time skews it |

## Known limits / TODO

- No authentication: anyone with the API URL can upload. Add auth before sharing publicly.
- Uploads go through the Modal endpoint; switch very large files to presigned R2/S3 uploads.
- COLMAP runs on the CPU (Ubuntu apt build); a CUDA build or GLOMAP would speed up poses.
- DA3 is pinned to `main`; pin a commit once a run is verified (`common.DA3_REF`).
- Not built yet: whole-house chunking (DA3-Streaming / VGGT-Long), Brush trainer, floor-plan navigation.
