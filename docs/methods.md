# Methods, models and research notes

What each model contributes, why it was chosen, and how to compare the options. Research was surveyed in December 2026.

## Choices at a glance

| Stage | Default | Alternatives in code | Setting |
|---|---|---|---|
| Camera poses | COLMAP → DA3 fallback (`auto`) | `colmap`, `colmap_da3`, `da3` | `pose_method` |
| Dense depth / init | Depth Anything 3 (when DA3 runs) | none | n/a |
| Instant preview | 3D Consistency Tokens | off | `preview` |
| Final reconstruction | gsplat, 30k steps | 3DCT-initialised gsplat, 10k steps | `recon` = `train` / `ct3d_init` |
| Web format | PlayCanvas SOG | `.ply` download | n/a |

## Depth Anything 3 (DA3)

- **Paper:** "Depth Anything 3: Recovering the Visual Space from Any Views" (ByteDance Seed, ICLR 2026, arXiv 2511.10647). Code: github.com/ByteDance-Seed/Depth-Anything-3.
- **What it does:** one transformer that predicts camera poses, intrinsics and depth for any number of views. It can also take known poses and return depth at their scale.
- **Why chosen:**
  - The authors report about 36% better pose accuracy than VGGT and about 17–22% better than π³.
  - An independent evaluation (LoopVGGT, arXiv 2611.38227) also places it among the strongest.
  - It installs with pip, and its source is clear about conventions: world-to-camera OpenCV extrinsics, z-depth, resize without crop.
- **How it's used:** see [architecture](architecture.md#step-2-camera-poses-and-depth-pipelinepy-da3py). In short, it gives pose-free poses for hard scenes, and depth at COLMAP's scale for dense init plus depth supervision.
- **Licence:**
  - `DA3-LARGE-1.1` (the default) and the Giant models are **CC BY-NC 4.0**.
  - `DA3-BASE` and `DA3-SMALL` are **Apache-2.0**.
  - For commercial use, change `DEFAULT_MODEL` in `backend/da3.py` and re-run the benchmark.
- **Limits:**
  - One pass over about 250 frames at 504 px is expected to fit an H100, but this isn't documented by the authors.
  - Long whole-house videos need DA3-Streaming or chunking (not built).

## 3D Consistency Tokens (3DCT)

- **Paper:** "3D Consistency Tokens: Explicit Geometric Anchors for Feedforward 3D Gaussian Splatting" (Nam et al., NeurIPS 2026, arXiv 2612.09874). Code: github.com/stnamjef/3DConsistencyTokens (MIT). Weights: huggingface.co/stnamjef/3DConsistencyTokens (**no licence stated**).
- **What it does:**
  - Groups points from the input point cloud into tokens of 8 along a Hilbert curve.
  - Image tokens (pixels plus camera rays) and these "consistency tokens" exchange information through bidirectional cross-attention.
  - The network decodes one Gaussian per pixel, with SH-2 colour and SH-2 view-dependent opacity.
- **Reported results:**
  - On DL3DV posed at 544×960 it beats per-scene 3DGS from 16 to 128 views. At 128 views the margin is 29.71 vs 29.43 dB.
  - On Mip-NeRF 360 at 128 views it is below 3DGS (25.73 vs 27.78).
  - The authors claim about 2.5 s for 128 views.
  - No indoor numbers are published.
- **How it's used:**
  - An instant `preview.sog`.
  - Optionally a 1M-Gaussian initialisation for a shorter gsplat run (`recon=ct3d_init`).
  - Details in [architecture](architecture.md#step-3-instant-preview-with-3d-consistency-tokens-ct3dpy-h100).
- **Limits:**
  - Inference only; the training code is unreleased.
  - Tested with at most 128 views.
  - Frames are stretched to 544×960, so it is landscape only.
  - Mirrors and glass are a stated failure mode.
  - The preview stores opacity as the DC term only and SH colour up to degree 1.

## gsplat (per-scene training)

nerfstudio-project/gsplat v1.5.3, using `examples/simple_trainer.py`. It is the most configurable 3DGS trainer: MCMC densification, appearance optimisation, anti-aliasing, depth loss and pose refinement are all flags. Reported quality differences against Inria 3DGS, nerfstudio splatfacto and Brush are within about 0.5 dB. Brush is the main alternative still worth benchmarking.

## COLMAP

The classic SfM pipeline: the most precise when frames overlap well, and slow. It currently runs on the CPU from Ubuntu apt. GLOMAP is used automatically when installed.

## Benchmarking

```bash
cd backend
modal run app.py::bench --video ../house.mp4 --methods colmap,colmap_da3,da3 --recons train,ct3d_init
```

- Runs every method × recon combination in parallel, holding out every 8th frame.
- Writes `bench.csv` with:
  - PSNR/SSIM/LPIPS of the final splat;
  - the same three metrics for the 3DCT preview;
  - Gaussian count, `.sog` size, steps, and per-stage and total time.
- Each run is also a normal job you can open in the viewer.

**Caveats:**
- For `da3`, gsplat refines training poses but not the held-out poses, which slightly penalises its scores.
- Always compare visually as well, especially windows, mirrors and blank walls.

**Rule for changing defaults:** adopt `ct3d_init`, or a different pose method, only if it matches or beats the current default on PSNR/LPIPS across 3–5 real house videos, with lower total time.

## Landscape: models considered but not built

| Area | Candidates | Status |
|---|---|---|
| Feed-forward poses / geometry | VGGT, VGGT-X, VGGT-Ω, π³, MapAnything, CUT3R, MASt3R-SfM | Same role as DA3, which currently leads; easy to add as another `pose_method` |
| Long videos | DA3-Streaming, VGGT-Long, HiP3R, CLoSeR | Next step for whole-house videos (chunking plus loop closure) |
| Feed-forward splats | AnySplat, DA3 GS head, Off The Grid, YoNoSplat | Reported misalignment and duplicate geometry; 3DCT chosen instead |
| Geometry-accurate splats | 2DGS, PGSR, RaDe-GS, PlanarGS, G4Splat | Useful for floor plans and measurements later |
| Trainers | Brush, splatfacto, Inria 3DGS | Brush is worth adding to the benchmark |
| Large scenes | Hierarchical 3DGS, Octree-GS, CityGaussian | Needed for multi-room level of detail |

## Sources

- [DA3 paper](https://arxiv.org/abs/2511.10647)
- [LoopVGGT](https://arxiv.org/abs/2611.38227)
- [3D Consistency Tokens](https://arxiv.org/abs/2612.09874)
- [VGGT-Long](https://arxiv.org/abs/2507.16443)
- [HiP3R](https://arxiv.org/abs/2610.31635)
- [CLoSeR](https://arxiv.org/abs/2610.01927)
- [AnySplat](https://arxiv.org/abs/2505.23716)
- [GLOMAP](https://arxiv.org/abs/2407.20219)
- [gsplat](https://github.com/nerfstudio-project/gsplat)
