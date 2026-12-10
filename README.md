# 3d-splat-houses

Film a walkthrough of a house on your phone, upload the video, and get a 3D Gaussian splat tour you can walk through in the browser.

```
phone video ─► frames ─► camera poses + depth ─► instant preview ─► splat training ─► web tour
              ffmpeg     COLMAP / Depth Anything 3   3D Consistency Tokens   gsplat      PlayCanvas
```

- **Upload page:** drag in a video and watch progress. An **instant preview** appears a few minutes in, and the full-quality tour follows.
- **Viewer:** *Walk* mode (WASD and drag, starting where you filmed) and *Overview* mode (orbit), plus share and fullscreen. Works on desktop and mobile.
- **Backend:** runs on [Modal](https://modal.com) serverless GPUs, so there are no servers to manage.

> **Status:** research prototype. The 3DCT stack passes its smoke test on Modal (L40S, up to 128 views); the full pipeline hasn't run end-to-end on a real video yet. Start with the smoke test in [docs/setup.md](docs/setup.md).

## Quick start

Python dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`); the web app uses npm.

```bash
# 1. Install deps + log in to Modal (Windows: prefix modal commands with PYTHONUTF8=1)
uv sync
uv run modal setup

# 2. Process a video (first run builds GPU images, ~20–40 min)
cd backend
uv run modal run app.py --video ../house.mp4

# 3. Web app
uv run modal serve app.py                                           # prints the API URL
cd ../web && cp .env.example .env                                   # set VITE_API_URL
npm install && npm run dev                                          # http://localhost:5173
```

## Documentation

| Doc | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How it works, step by step: Modal functions, data flow, every pipeline stage, viewer |
| [docs/methods.md](docs/methods.md) | Models used (DA3, 3D Consistency Tokens, gsplat, COLMAP), why, licences, benchmarking, research landscape |
| [docs/setup.md](docs/setup.md) | Install, Modal login (including Windows fixes), running jobs, API, tests, filming tips, troubleshooting |

## Repository layout

```
backend/
  app.py          HTTP API + CLI entrypoints (main, bench)
  pipeline.py     process_scene: frames → poses/depth → preview → train → export
  frames.py       ffmpeg extraction + sharpest-frame selection
  da3.py          Depth Anything 3 poses + dense depth → COLMAP model (H100)
  ct3d.py         3D Consistency Tokens preview + training init (L40S)
  ct3d_math.py    normalization / Gaussian transforms for 3DCT (numpy, tested)
  colmap_io.py    COLMAP text model read/write (numpy)
  gsplat_init.py  runs gsplat's trainer seeded from 3DCT Gaussians
  common.py       Modal app, volumes, container images
  tests/          pytest (numpy-only)
web/
  index.html, src/upload.ts   upload + job list
  viewer.html, src/viewer.ts  PlayCanvas tour viewer
docs/             architecture, methods, setup
```

## Licences and caveats

- **Depth Anything 3:** the default `DA3-LARGE-1.1` weights are **non-commercial (CC BY-NC 4.0)**; `DA3-BASE` is Apache-2.0.
- **3D Consistency Tokens:** the code is MIT, but the weights have **no stated licence**. Research use only.
- **No authentication yet:** don't share the API URL publicly.
