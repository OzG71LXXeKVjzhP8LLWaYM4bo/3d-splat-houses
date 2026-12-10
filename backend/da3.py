"""Depth Anything 3: camera poses + dense depth for every frame, exported as a COLMAP model.

Two modes:
- pose-free (`condition_on_input=False`): DA3 predicts poses, intrinsics and depth.
- pose-conditioned (`condition_on_input=True`): poses/intrinsics come from COLMAP; DA3 only adds
  dense depth, rescaled to COLMAP's scale (DA3's `align_to_input_ext_scale`).

In both modes the depth is back-projected into a capped, confidence-filtered dense point cloud.
Each point records the pixel it came from, so gsplat's --depth_loss uses it as depth supervision.
"""

from __future__ import annotations

import time
from pathlib import Path

from common import DA3_GPU, DATA_DIR, MODELS_DIR, app, da3_image, models_volume, volume

# DA3-LARGE-1.1 is CC BY-NC 4.0 (non-commercial). DA3-BASE / DA3-SMALL are Apache-2.0.
DEFAULT_MODEL = "depth-anything/DA3-LARGE-1.1"
MAX_POINTS = 600_000
CONF_PERCENTILE = 40.0   # drop the least confident 40% of pixels (DA3's own export default)
FAR_PERCENTILE = 98.0    # per frame, drop the farthest pixels (windows, mirrors, sky)


@app.function(image=da3_image, gpu=DA3_GPU, timeout=60 * 60,
              volumes={DATA_DIR: volume, MODELS_DIR: models_volume})
def da3_reconstruct(work_rel: str, condition_on_input: bool = False, model_id: str = DEFAULT_MODEL,
                    process_res: int = 504, max_points: int = MAX_POINTS) -> dict:
    """Reads `<work>/images/*.jpg` (+ `<work>/input_txt/` if conditioned), writes `<work>/da3_txt/`."""
    import numpy as np
    import torch
    from depth_anything_3.api import DepthAnything3
    from PIL import Image

    from colmap_io import read_images_txt, read_pinhole_camera_txt, write_text_model

    t0 = time.time()
    volume.reload()
    work = Path(DATA_DIR) / work_rel
    paths = sorted((work / "images").glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No frames in {work / 'images'}")
    W, H = Image.open(paths[0]).size
    n = len(paths)

    kwargs: dict = {"process_res": process_res, "ref_view_strategy": "first"}
    K_in = None
    if condition_on_input:
        _, _, K_in = read_pinhole_camera_txt(work / "input_txt" / "cameras.txt")
        poses = {name: (R, t) for name, R, t in read_images_txt(work / "input_txt" / "images.txt")}
        paths = [p for p in paths if p.name in poses]  # only frames COLMAP registered
        n = len(paths)
        ext = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
        for i, p in enumerate(paths):
            R, t = poses[p.name]
            ext[i, :3, :3], ext[i, :3, 3] = R, t
        kwargs |= {"extrinsics": ext, "intrinsics": np.repeat(K_in[None].astype(np.float32), n, 0)}

    model = DepthAnything3.from_pretrained(model_id).to("cuda").eval()
    models_volume.commit()  # cache downloaded weights for next time
    with torch.inference_mode():
        pred = model.inference([str(p) for p in paths], **kwargs)
    t_infer = time.time() - t0

    depth = np.asarray(pred.depth, dtype=np.float32)       # (n, h, w) z-depth
    conf = np.asarray(pred.conf, dtype=np.float32)
    Ks = np.asarray(pred.intrinsics, dtype=np.float64)     # (n, 3, 3) in processed pixels
    colors = np.asarray(pred.processed_images)             # (n, h, w, 3) uint8
    ext = np.asarray(pred.extrinsics, dtype=np.float64)    # (n, 3|4, 4) world -> camera
    if depth.shape[0] != n:
        raise RuntimeError(f"DA3 returned {depth.shape[0]} views for {n} frames")
    _, h, w = depth.shape
    sx, sy = W / w, H / h   # DA3 resizes (no crop), rounding each side to a multiple of 14

    # One shared camera at full resolution: COLMAP's when conditioned, else DA3's median.
    if K_in is not None:
        K_full = K_in
    else:
        f = np.median(Ks[:, [0, 1, 0, 1], [0, 1, 2, 2]], axis=0) * [sx, sy, sx, sy]
        K_full = np.array([[f[0], 0, f[2]], [0, f[1], f[3]], [0, 0, 1.0]])

    # Dense points: per frame, confident and not-too-far pixels, evenly budgeted.
    rng = np.random.default_rng(0)
    conf_thr = np.percentile(conf, CONF_PERCENTILE)
    per_frame = max(1, max_points // n)
    xyz, rgb, obs_img, obs_xy = [], [], [], []
    for i in range(n):
        d = depth[i]
        valid = (conf[i] >= conf_thr) & (d > 0) & (d < np.percentile(d, FAR_PERCENTILE))
        idx = np.flatnonzero(valid)
        if idx.size > per_frame:
            idx = rng.choice(idx, per_frame, replace=False)
        v, u = np.divmod(idx, w)
        rays = np.linalg.inv(Ks[i]) @ np.stack([u, v, np.ones_like(u)]).astype(np.float64)
        Xc = rays * d.reshape(-1)[idx]
        R, t = ext[i, :3, :3], ext[i, :3, 3]
        xyz.append((R.T @ (Xc - t[:, None])).T)
        rgb.append(colors[i, v, u])
        obs_img.append(np.full(idx.size, i))
        obs_xy.append(np.stack([u * sx, v * sy], 1))  # same scaling as the intrinsics

    images = [(p.name, ext[i, :3, :3], ext[i, :3, 3]) for i, p in enumerate(paths)]
    write_text_model(work / "da3_txt", W, H, K_full, images, np.concatenate(xyz),
                     np.concatenate(rgb), np.concatenate(obs_img), np.concatenate(obs_xy))
    volume.commit()

    stats = {"model": model_id, "frames": n, "points": int(sum(len(x) for x in xyz)),
             "process_hw": [h, w], "conditioned": condition_on_input,
             "infer_seconds": round(t_infer, 1), "total_seconds": round(time.time() - t0, 1)}
    print(stats, flush=True)
    return stats
