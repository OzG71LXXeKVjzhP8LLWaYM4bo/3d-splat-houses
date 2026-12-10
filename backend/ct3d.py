"""3D Consistency Tokens (Nam et al., NeurIPS 2026): feed-forward Gaussians from posed frames
plus a point cloud. Used for an instant preview tour and to initialise gsplat training.

Research use only: the code is MIT, but the weights (huggingface.co/stnamjef/3DConsistencyTokens)
state no licence. Inference only; the training code is unreleased.

Input on the Volume:  <work>/scene/images/*.jpg  and  <work>/scene/sparse/0/{cameras,images,points3D}.bin
Output on the Volume: <work>/out/preview.ply, <work>/out/init.npz
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from common import CT3D_DIR, CT3D_GPU, DATA_DIR, MODELS_DIR, app, ct3d_image, models_volume, volume

WEIGHTS_REPO = "stnamjef/3DConsistencyTokens"
WEIGHTS_FILE = "dl3dv_544x960.pt"   # posed model, 544x960, trained with 16-128 context views
IMAGE_HW = (544, 960)
MAX_POINTS = 40_000        # ~5K consistency tokens (8 points each), as in the paper
MIN_OPACITY = 0.05
PREVIEW_MAX = 1_500_000
INIT_MAX = 1_000_000       # stays under gsplat MCMC cap-max (1.5M) so training can still grow


def _load_model():
    """Build the posed ConsistencyTokens model and load the checkpoint (as src/eval/load.py)."""
    import torch
    import yaml
    from easydict import EasyDict
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, CT3D_DIR)
    from src.model import get_model

    raw = yaml.safe_load(open(f"{CT3D_DIR}/configs/model/consistency_tokens.yaml"))
    cfg = EasyDict({k: _yaml_number(v) for k, v in raw.items()})
    model = get_model(cfg)
    ckpt = hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE)
    models_volume.commit()  # cache the weights
    missing, unexpected = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True),
                                                strict=False)
    missing = [k for k in missing if not k.startswith("backbone.")]
    if missing or unexpected:
        raise RuntimeError(f"3DCT checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.cuda().eval()


def _yaml_number(v):
    """PyYAML (YAML 1.1) reads `1e-2` as a string; Hydra, which the repo uses, reads it as a float."""
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


@app.function(image=ct3d_image, gpu=CT3D_GPU, timeout=60 * 60,
              volumes={DATA_DIR: volume, MODELS_DIR: models_volume})
def ct3d_reconstruct(work_rel: str, max_views: int = 64, evaluate: bool = False,
                     preview_max: int = PREVIEW_MAX, init_max: int = INIT_MAX) -> dict:
    import numpy as np
    import torch
    from easydict import EasyDict
    from gsplat import export_splats

    from ct3d_math import SH_C0, canonical_frame, normalize_c2w, select_views, to_world

    sys.path.insert(0, CT3D_DIR)
    from src.dataset.dataset_colmap import DatasetColmap
    from src.utils.metrics import compute_lpips, compute_psnr, compute_ssim
    from src.utils.rasterization_deferred import rasterize_splat_deferred

    t0 = time.time()
    volume.reload()
    work = Path(DATA_DIR) / work_rel
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- views + inputs, via the repo's own COLMAP loader (visibility filter, normalization, resize)
    cfg = EasyDict(
        root=str(work), index_path=str(work / "index.json"), camera_file="images.bin", image_dir="images",
        image_dir_per_scene={}, load_points=True, normalization="camera", resize="rescale",
        input_image_shape=list(IMAGE_HW), near=0.01, far=500.0, min_num_points=1000,
        min_scene_bbox=-5, max_scene_bbox=5,
    )
    # load_cameras only reads self.cfg, so call it before the index file exists
    c2w_all, _, _, names = DatasetColmap.load_cameras(_Cfg(cfg), str(work / "scene"))
    ctx_idx, tgt_idx = select_views(len(names), max_views, evaluate)
    if len(ctx_idx) < 16:
        raise ValueError(f"3DCT needs >= 16 context views, got {len(ctx_idx)}")
    (work / "index.json").write_text(json.dumps({"scene": {"context": ctx_idx, "target": tgt_idx or ctx_idx[:1]}}))
    sample = EasyDict(DatasetColmap(cfg, "test")[0])

    # Our inverse must match the repo's forward normalization exactly.
    M, s = canonical_frame(c2w_all[ctx_idx].double().numpy())
    drift = np.abs(normalize_c2w(c2w_all[ctx_idx].double().numpy(), M, s)
                   - sample.context.camtoworlds.double().numpy()).max()
    if drift > 1e-3:
        raise RuntimeError(f"Normalization mismatch with 3DCT loader (max diff {drift:.2e})")

    xyz, rgb = sample.xyz, sample.rgb
    n_points_visible = len(xyz)
    if len(xyz) > MAX_POINTS:
        keep = torch.from_numpy(np.random.default_rng(0).choice(len(xyz), MAX_POINTS, replace=False))
        xyz, rgb = xyz[keep], rgb[keep]
    xyz = xyz[: len(xyz) // 8 * 8]  # tokens are groups of 8 points
    rgb = rgb[: len(xyz)]

    context = EasyDict({k: v[None].cuda() for k, v in sample.context.items()})
    context.near, context.far = cfg.near, cfg.far
    t_prep = time.time() - t0

    # ---- inference
    model = _load_model()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(context=context, pc_xyz_list=[xyz.cuda()], pc_rgb_list=[rgb.cuda()])
    torch.cuda.synchronize()
    t_infer = time.time() - t1
    g = output.gaussians[0]
    n_raw = len(g.means)

    # ---- prune: drop faint Gaussians, keep the most important (opacity x size)
    with torch.no_grad():
        op_logit = SH_C0 * g.opacities[:, 0, 0] if g.opacities.ndim == 3 else g.opacities
        opa = torch.sigmoid(op_logit)
        score = opa * torch.exp(g.scales).mean(-1)
        score[opa < MIN_OPACITY] = -1
        k = int(min(preview_max, (opa >= MIN_OPACITY).sum().item()))
        order = torch.topk(score, k).indices  # sorted, most important first

    metrics = {}
    if evaluate and tgt_idx:
        tgt = EasyDict({k_: v[None].cuda() for k_, v in sample.target.items()})
        pruned = EasyDict(means=g.means[order], scales=g.scales[order], quats=g.quats[order],
                          opacities=op_logit[order], shs=g.shs[order][:, :4])  # what the preview stores
        metrics = {"raw": _score(g, tgt, cfg, rasterize_splat_deferred, compute_psnr, compute_ssim, compute_lpips),
                   "preview": _score(pruned, tgt, cfg, rasterize_splat_deferred, compute_psnr, compute_ssim,
                                     compute_lpips)}
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    # ---- back to the COLMAP/DA3 world and write outputs
    def world(idx):
        cpu = lambda t: t[idx].float().cpu().numpy().astype(np.float64)
        w = to_world(cpu(g.means), cpu(g.scales), cpu(g.quats), cpu(g.shs), M, s)
        w["opacities"] = op_logit[idx].float().cpu().numpy()
        return w

    prev = world(order)
    tt = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    export_splats(means=tt(prev["means"]), scales=tt(prev["scales"]), quats=tt(prev["quats"]),
                  opacities=tt(prev["opacities"]), sh0=tt(prev["sh0"]), shN=tt(prev["shN"]),
                  format="ply", save_to=str(out_dir / "preview.ply"))
    n_init = min(init_max, k)
    np.savez(out_dir / "init.npz", **{key: v[:n_init].astype(np.float32) for key, v in prev.items()})
    volume.commit()

    stats = {"views": len(ctx_idx), "targets": len(tgt_idx), "points_visible": n_points_visible,
             "points_used": len(xyz), "tokens": str(output.num_consistency_tokens),
             "gaussians_raw": n_raw, "gaussians_preview": k, "gaussians_init": n_init,
             "prep_seconds": round(t_prep, 1), "infer_seconds": round(t_infer, 2),
             "total_seconds": round(time.time() - t0, 1), "peak_gpu_gb": round(peak_gb, 1),
             "metrics": metrics}
    print(stats, flush=True)
    return stats


class _Cfg:
    """Minimal stand-in so DatasetColmap.load_cameras can be called before an index exists."""

    def __init__(self, cfg):
        self.cfg = cfg


def _score(gaussians, tgt, cfg, rasterize, psnr, ssim, lpips, chunk: int = 4) -> dict:
    import torch

    H, W = tgt.images.shape[-2:]
    scores = {"psnr": [], "ssim": [], "lpips": []}
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        for i in range(0, tgt.images.shape[1], chunk):
            sl = slice(i, i + chunk)
            pred = rasterize(gaussians=gaussians, worldtocams=tgt.worldtocams[0, sl],
                             intrinsics=tgt.intrinsics[0, sl], near_plane=cfg.near, far_plane=cfg.far,
                             image_width=W, image_height=H, render_mode="RGB").color.clamp(0, 1)
            gt = tgt.images[0, sl]
            scores["psnr"].append(psnr(gt, pred))
            scores["ssim"].append(ssim(gt, pred))
            scores["lpips"].append(lpips(gt, pred))
    return {k: round(torch.cat(v).mean().item(), 4) for k, v in scores.items()}


# ---------------------------------------------------------------- smoke test

@app.function(image=ct3d_image, gpu=CT3D_GPU, timeout=30 * 60, volumes={MODELS_DIR: models_volume})
def ct3d_smoke(view_counts: list[int]) -> list[dict]:
    """Synthetic forward passes: checks the CUDA 13 / flash-attn stack, weights and memory."""
    import subprocess

    import numpy as np
    import torch
    from easydict import EasyDict

    print(subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                         capture_output=True, text=True).stdout)
    import flash_attn
    import gsplat
    print(f"torch {torch.__version__} cuda {torch.version.cuda} flash_attn {flash_attn.__version__} "
          f"gsplat {gsplat.__version__}", flush=True)
    model = _load_model()
    results = []
    for V in view_counts:
        ang = np.linspace(0, np.pi / 2, V)  # cameras on an arc, looking at the origin
        c2w = np.tile(np.eye(4), (V, 1, 1))
        for i, a in enumerate(ang):
            pos = np.array([np.sin(a), 0, -np.cos(a)])
            fwd = -pos
            right = np.cross([0, 1, 0], fwd)
            c2w[i, :3, :3] = np.stack([right, [0, 1, 0], fwd], 1)
            c2w[i, :3, 3] = pos
        K = np.array([[0.8, 0, 0.5], [0, 0.8 * 960 / 544, 0.5], [0, 0, 1]])
        ctx = EasyDict(images=torch.rand(1, V, 3, *IMAGE_HW).cuda(),
                       camtoworlds=torch.tensor(c2w, dtype=torch.float32)[None].cuda(),
                       intrinsics=torch.tensor(np.repeat(K[None], V, 0), dtype=torch.float32)[None].cuda(),
                       near=0.01, far=500.0)
        pts = (torch.rand(MAX_POINTS, 3) * 2 - 1) * 0.5
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(context=ctx, pc_xyz_list=[pts.cuda()], pc_rgb_list=[torch.rand(MAX_POINTS, 3).cuda()])
        torch.cuda.synchronize()
        r = {"views": V, "seconds": round(time.time() - t, 2), "gaussians": len(out.gaussians[0].means),
             "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
        print(r, flush=True)
        results.append(r)
        del out
        torch.cuda.empty_cache()
    return results


@app.local_entrypoint()
def smoke(views: str = "16", gpu: str = "L40S"):
    """`modal run ct3d.py::smoke [--views 16,64] [--gpu H100]`: verify the 3DCT stack on Modal."""
    for r in ct3d_smoke.with_options(gpu=gpu).remote([int(v) for v in views.split(",")]):
        print(r)
