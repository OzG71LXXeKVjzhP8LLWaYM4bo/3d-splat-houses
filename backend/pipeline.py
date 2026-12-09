"""GPU pipeline: video -> frames -> camera poses (+ dense depth) -> Gaussian splat -> web .sog.

Pose methods (see README "Methods"):
  colmap      COLMAP SfM only; sparse points init.
  da3         Depth Anything 3 poses + dense depth; gsplat refines poses (--pose_opt).
  colmap_da3  COLMAP poses + DA3 dense depth aligned to COLMAP scale (dense init + depth loss).
  auto        colmap_da3, falling back to da3 when COLMAP cannot register enough frames.

Reconstruction (`recon`), after poses:
  train       gsplat from SfM/DA3 points, TRAIN_STEPS.
  ct3d_init   gsplat seeded with 3D Consistency Tokens Gaussians, CT3D_INIT_STEPS.
Independently, `preview=True` publishes a 3DCT preview tour (preview.sog) before training.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

from common import DATA_DIR, GSPLAT_DIR, GSPLAT_INIT_SCRIPT, app, gpu_image, jobs, volume
from ct3d import ct3d_reconstruct
from da3 import da3_reconstruct
from frames import extract_frames

POSE_METHODS = ("auto", "colmap", "da3", "colmap_da3")
RECONS = ("train", "ct3d_init")
CT3D_INIT_STEPS = 10_000
CT3D_MIN_ASPECT = 1.5  # 3DCT resizes to 544x960 without keeping aspect: landscape only
MIN_REGISTERED_RATIO = 0.6
TRAIN_STEPS = 30_000
MAX_GAUSSIANS = 1_500_000

STAGES = {
    "frames": "Extracting frames",
    "poses": "Solving camera poses",
    "depth": "Estimating depth (Depth Anything 3)",
    "preview": "Building instant preview",
    "train": "Training splat",
    "export": "Compressing for web",
}


class PoseError(RuntimeError):
    """COLMAP could not reconstruct the scene well enough."""


def set_status(job_id: str, **fields) -> None:
    job = jobs.get(job_id, {})
    job.update(fields, updated_at=time.time())
    jobs[job_id] = job


def run(cmd: list[str], **kw) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def model_to_txt(model_dir: Path, txt_dir: Path) -> list:
    from colmap_io import read_images_txt

    txt_dir.mkdir(parents=True, exist_ok=True)
    run(["colmap", "model_converter", "--input_path", str(model_dir),
         "--output_path", str(txt_dir), "--output_type", "TXT"])
    return read_images_txt(txt_dir / "images.txt")


def txt_to_bin(txt_dir: Path, model_dir: Path) -> None:
    shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir(parents=True)
    run(["colmap", "model_converter", "--input_path", str(txt_dir),
         "--output_path", str(model_dir), "--output_type", "BIN"])


# ---------------------------------------------------------------- poses: COLMAP

def solve_poses_colmap(work: Path, frames_dir: Path, n_frames: int) -> Path:
    """COLMAP SfM + undistortion. Returns a gsplat dataset dir (images/ + sparse/, PINHOLE)."""
    db = work / "colmap.db"
    sparse = work / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)
    db.unlink(missing_ok=True)

    run(["colmap", "feature_extractor", "--database_path", str(db), "--image_path", str(frames_dir),
         "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "SIMPLE_RADIAL",
         "--SiftExtraction.use_gpu", "0", "--SiftExtraction.max_num_features", "8192"])
    run(["colmap", "sequential_matcher", "--database_path", str(db),
         "--SiftMatching.use_gpu", "0", "--SequentialMatching.overlap", "15"])
    mapper = ["glomap", "mapper"] if shutil.which("glomap") else ["colmap", "mapper"]
    try:
        run([*mapper, "--database_path", str(db), "--image_path", str(frames_dir),
             "--output_path", str(sparse)])
    except subprocess.CalledProcessError as exc:
        raise PoseError("COLMAP mapper failed") from exc

    # The mapper may produce several disconnected models; keep the largest.
    models = [d for d in sparse.iterdir() if d.is_dir()]
    if not models:
        raise PoseError("Camera poses could not be solved. Try a slower, steadier video with more overlap.")
    sizes = {m: len(model_to_txt(m, work / "txt" / m.name)) for m in models}
    best = max(sizes, key=sizes.get)
    ratio = sizes[best] / n_frames
    print(f"COLMAP registered {sizes[best]}/{n_frames} frames ({ratio:.0%})", flush=True)
    if ratio < MIN_REGISTERED_RATIO:
        raise PoseError(
            f"Only {ratio:.0%} of frames could be placed in 3D. Walk slower, avoid fast turns "
            "and blank walls, and keep plenty of overlap between views.")

    dataset = work / "dataset"
    shutil.rmtree(dataset, ignore_errors=True)
    run(["colmap", "image_undistorter", "--image_path", str(frames_dir), "--input_path", str(best),
         "--output_path", str(dataset), "--output_type", "COLMAP"])
    return dataset


# ---------------------------------------------------------------- poses/depth: DA3

def volume_workdir(job_id: str, name: str) -> tuple[str, Path]:
    """A fresh scratch dir on the Volume for handing data to another GPU function."""
    rel = f"jobs/{job_id}/{name}"
    path = Path(DATA_DIR) / rel
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return rel, path


def run_da3(job_id: str, work: Path, images_dir: Path, dataset: Path, conditioned: bool) -> dict:
    """Hand frames (and COLMAP poses if conditioned) to the DA3 GPU function via the Volume,
    then install its COLMAP model as `dataset/sparse`."""
    remote_rel, remote = volume_workdir(job_id, "da3")
    shutil.copytree(images_dir, remote / "images")
    if conditioned:
        model_to_txt(dataset / "sparse", remote / "input_txt")
    volume.commit()

    stats = da3_reconstruct.remote(remote_rel, condition_on_input=conditioned)

    volume.reload()
    txt = work / "da3_txt"
    shutil.rmtree(txt, ignore_errors=True)
    shutil.copytree(remote / "da3_txt", txt)
    shutil.rmtree(remote, ignore_errors=True)
    volume.commit()

    if not conditioned:  # dataset = raw frames + DA3 model
        shutil.rmtree(dataset, ignore_errors=True)
        shutil.copytree(images_dir, dataset / "images")
    txt_to_bin(txt, dataset / "sparse")
    return stats


# ---------------------------------------------------------------- 3D Consistency Tokens

def run_ct3d(job_id: str, job_dir: Path, work: Path, dataset: Path, sparse: Path,
             evaluate: bool, max_views: int) -> tuple[dict, Path | None]:
    """Feed-forward 3DCT Gaussians: writes `job_dir/preview.sog`, returns (stats, local init.npz)."""
    import cv2

    first = next((dataset / "images").iterdir())
    h, w = cv2.imread(str(first)).shape[:2]
    if w / h < CT3D_MIN_ASPECT:
        return {"skipped": f"frames are {w}x{h}; 3DCT needs landscape (>= {CT3D_MIN_ASPECT}:1)"}, None

    rel, remote = volume_workdir(job_id, "ct3d")
    shutil.copytree(dataset / "images", remote / "scene" / "images")
    shutil.copytree(sparse, remote / "scene" / "sparse" / "0")
    volume.commit()

    stats = ct3d_reconstruct.remote(rel, max_views=max_views, evaluate=evaluate)

    volume.reload()
    local = work / "ct3d"
    shutil.rmtree(local, ignore_errors=True)
    shutil.copytree(remote / "out", local)
    shutil.rmtree(remote, ignore_errors=True)
    run(["splat-transform", "-w", str(local / "preview.ply"), str(job_dir / "preview.sog")])
    volume.commit()
    return stats, local / "init.npz"


# ---------------------------------------------------------------- viewer metadata

def write_meta(dataset: Path, out: Path) -> None:
    """Viewer metadata in the splat's coordinate frame (the COLMAP/DA3 world)."""
    import numpy as np

    cams = sorted(model_to_txt(dataset / "sparse", dataset / "sparse_txt"), key=lambda c: c[0])
    shutil.rmtree(dataset / "sparse_txt", ignore_errors=True)  # not part of the dataset
    centers = np.array([-R.T @ t for _, R, t in cams])
    ups = np.array([-R[1] for _, R, _ in cams])       # camera y points down
    forwards = np.array([R[2] for _, R, _ in cams])   # camera looks along +z
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    meta = {
        "antialiased": True,  # matches --antialiased in train_gsplat; viewer must render to match
        "up": up.tolist(),
        "center": centers.mean(0).tolist(),
        "start": {"position": centers[0].tolist(), "forward": forwards[0].tolist()},
        "cameras": centers[:: max(1, len(centers) // 100)].tolist(),
    }
    out.write_text(json.dumps(meta))


# ---------------------------------------------------------------- training

def train_gsplat(dataset: Path, result_dir: Path, steps: int, *, depth_loss: bool,
                 pose_opt: bool, evaluate: bool, init_npz: Path | None = None) -> tuple[Path, dict]:
    """Train with gsplat's simple_trainer; with `init_npz`, seed it from 3DCT via gsplat_init.py."""
    shutil.rmtree(result_dir, ignore_errors=True)
    script = GSPLAT_INIT_SCRIPT if init_npz else f"{GSPLAT_DIR}/examples/simple_trainer.py"
    cmd = [
        "python", script, "mcmc",
        "--data_dir", str(dataset), "--data_factor", "1", "--result_dir", str(result_dir),
        "--max_steps", str(steps), "--ply_steps", str(steps), "--save_ply",
        "--eval_steps", str(steps), "--save_steps", str(steps),
        # evaluate: hold out every 8th frame for PSNR/SSIM/LPIPS; else train on all frames
        "--test_every", "8" if evaluate else "100000",
        "--strategy.cap-max", str(MAX_GAUSSIANS),
        "--app_opt",                           # per-frame exposure / white balance
        "--antialiased",                       # less shimmer up close
        "--no-normalize-world-space",          # keep input frame so meta.json matches
        "--disable_viewer",
    ]
    if depth_loss:
        cmd.append("--depth_loss")             # supervise rendered depth at DA3 points
    if pose_opt:
        cmd.append("--pose_opt")               # refine feed-forward poses during training
    env = {**os.environ, "SPLAT_INIT_NPZ": str(init_npz)} if init_npz else None
    run(cmd, cwd=f"{GSPLAT_DIR}/examples", env=env)

    plys = sorted((result_dir / "ply").glob("*.ply"), key=lambda p: p.stat().st_mtime)
    if not plys:
        raise RuntimeError("Training finished without writing a .ply file.")
    stats_files = sorted((result_dir / "stats").glob("val_step*.json"), key=lambda p: p.stat().st_mtime)
    metrics = json.loads(stats_files[-1].read_text()) if stats_files else {}
    return plys[-1], metrics


# ---------------------------------------------------------------- entrypoint

@app.function(image=gpu_image, gpu="L40S", timeout=4 * 60 * 60, volumes={DATA_DIR: volume})
def process_scene(job_id: str, pose_method: str = "auto", steps: int | None = None,
                  evaluate: bool = False, recon: str = "train", preview: bool = True,
                  ct3d_views: int = 64) -> dict:
    if pose_method not in POSE_METHODS:
        raise ValueError(f"pose_method must be one of {POSE_METHODS}")
    if recon not in RECONS:
        raise ValueError(f"recon must be one of {RECONS}")

    volume.reload()
    job_dir = Path(DATA_DIR) / "jobs" / job_id
    video = next(job_dir.glob("input.*"), None)
    work = Path("/tmp/work") / job_id  # fast local disk for intermediates
    timings: dict[str, float] = {}
    report: dict = {"job_id": job_id, "pose_method": pose_method, "recon": recon}
    stage = "frames"
    t_stage = time.time()

    def begin(next_stage: str, **fields) -> None:
        nonlocal stage, t_stage
        timings[stage] = round(time.time() - t_stage, 1)
        stage, t_stage = next_stage, time.time()
        set_status(job_id, stage=stage, stage_label=STAGES[stage], timings=timings, **fields)

    try:
        if video is None:
            raise FileNotFoundError(f"No input video for job {job_id}")
        work.mkdir(parents=True, exist_ok=True)
        frames = work / "frames"

        set_status(job_id, status="running", stage=stage, stage_label=STAGES[stage])
        n = extract_frames(video, frames)
        print(f"Kept {n} frames", flush=True)
        if n < 20:
            raise RuntimeError(f"Only {n} usable frames; record a longer video.")

        # ---- poses (+ dense depth)
        begin("poses", frames=n)
        method = pose_method
        dataset = work / "dataset"
        if method in ("colmap", "colmap_da3", "auto"):
            try:
                dataset = solve_poses_colmap(work, frames, n)
                shutil.copytree(dataset / "sparse", work / "colmap_sparse")  # before DA3 replaces it
                if method == "auto":
                    method = "colmap_da3"
            except PoseError as exc:
                if method != "auto":
                    raise
                print(f"COLMAP failed ({exc}); falling back to DA3 poses", flush=True)
                method = "da3"
        report["used_method"] = method

        if method in ("da3", "colmap_da3"):
            begin("depth", used_method=method)
            conditioned = method == "colmap_da3"
            images_dir = dataset / "images" if conditioned else frames
            report["da3"] = run_da3(job_id, work, images_dir, dataset, conditioned)
        write_meta(dataset, job_dir / "meta.json")
        volume.commit()

        # ---- 3DCT preview / init (non-fatal: training continues without it)
        init_npz = None
        if preview or recon == "ct3d_init":
            begin("preview", used_method=method)
            # COLMAP sparse points match 3DCT's training inputs; DA3 points for pure DA3 poses
            sparse = work / "colmap_sparse" if (work / "colmap_sparse").exists() else dataset / "sparse"
            try:
                report["ct3d"], init_npz = run_ct3d(job_id, job_dir, work, dataset, sparse,
                                                    evaluate, ct3d_views)
                if init_npz:
                    set_status(job_id, preview_ready=True)
                else:
                    set_status(job_id, preview_error=report["ct3d"]["skipped"])
            except Exception as exc:
                traceback.print_exc()
                report["ct3d"] = {"error": str(exc)}
                set_status(job_id, preview_error=f"Preview failed: {exc}")

        # ---- train
        use_init = recon == "ct3d_init" and init_npz is not None
        if recon == "ct3d_init" and not use_init:
            print("3DCT init unavailable; training from points instead", flush=True)
        n_steps = steps or (CT3D_INIT_STEPS if use_init else TRAIN_STEPS)
        report |= {"used_recon": "ct3d_init" if use_init else "train", "steps": n_steps}
        begin("train", used_method=method)
        ply, metrics = train_gsplat(dataset, work / "train", n_steps,
                                    depth_loss=method != "colmap", pose_opt=method == "da3",
                                    evaluate=evaluate, init_npz=init_npz if use_init else None)
        report["metrics"] = metrics

        # ---- export
        begin("export")
        shutil.copy(ply, job_dir / "scene.ply")
        run(["splat-transform", "-w", str(job_dir / "scene.ply"), str(job_dir / "scene.sog")])
        timings[stage] = round(time.time() - t_stage, 1)
        report |= {"timings": timings, "sog_mb": round((job_dir / "scene.sog").stat().st_size / 1e6, 2)}
        (job_dir / "report.json").write_text(json.dumps(report, indent=2))
        volume.commit()
        set_status(job_id, status="done", stage="done", stage_label="Ready", timings=timings,
                   used_method=method, metrics=metrics)
        return report
    except Exception as exc:  # report every failure to the UI
        traceback.print_exc()
        msg = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            msg = f"{Path(exc.cmd[0]).name} failed (exit {exc.returncode}) during '{STAGES.get(stage, stage)}'"
        set_status(job_id, status="failed", error=msg, failed_stage=stage)
        volume.commit()
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
