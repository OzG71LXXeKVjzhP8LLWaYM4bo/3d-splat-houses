"""HTTP API (Modal + FastAPI). Deploy with `modal deploy backend/app.py`."""

import time
import uuid
from pathlib import Path

import modal

from common import DATA_DIR, app, jobs, volume, web_image
from pipeline import process_scene

ALLOWED_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
SCENE_FILES = {"scene.sog": "application/octet-stream", "scene.ply": "application/octet-stream",
               "preview.sog": "application/octet-stream",
               "meta.json": "application/json"}


@app.function(image=web_image, volumes={DATA_DIR: volume}, timeout=30 * 60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def api():
    from fastapi import FastAPI, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse

    web = FastAPI(title="Splat Houses")
    web.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @web.post("/jobs")
    async def create_job(video: UploadFile, name: str = ""):
        ext = Path(video.filename or "").suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"Unsupported file type '{ext}'. Use one of {sorted(ALLOWED_EXT)}")
        job_id = uuid.uuid4().hex[:12]
        job_dir = Path(DATA_DIR) / "jobs" / job_id
        job_dir.mkdir(parents=True)
        with open(job_dir / f"input{ext}", "wb") as f:
            while chunk := await video.read(8 * 1024 * 1024):
                f.write(chunk)
        volume.commit()
        jobs[job_id] = {"id": job_id, "name": name or video.filename, "status": "queued",
                        "stage": "queued", "stage_label": "Queued", "created_at": time.time(),
                        "updated_at": time.time()}
        process_scene.spawn(job_id)
        return {"id": job_id}

    @web.get("/jobs")
    def list_jobs():
        items = [v for _, v in jobs.items()]
        return sorted(items, key=lambda j: j.get("created_at", 0), reverse=True)[:50]

    @web.get("/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job

    @web.get("/scenes/{job_id}/{filename}")
    def get_scene_file(job_id: str, filename: str):
        if filename not in SCENE_FILES or not job_id.isalnum():
            raise HTTPException(404)
        path = Path(DATA_DIR) / "jobs" / job_id / filename
        if not path.exists():
            volume.reload()
        if not path.exists():
            raise HTTPException(404, "Scene not ready")
        return FileResponse(path, media_type=SCENE_FILES[filename],
                            headers={"Cache-Control": "public, max-age=86400"})

    return web


def _upload_job(src: Path, name: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with volume.batch_upload() as batch:
        batch.put_file(str(src), f"/jobs/{job_id}/input{src.suffix.lower()}")
    jobs[job_id] = {"id": job_id, "name": name or src.name, "status": "queued", "stage": "queued",
                    "stage_label": "Queued", "created_at": time.time(), "updated_at": time.time()}
    return job_id


@app.local_entrypoint()
def main(video: str, name: str = "", pose_method: str = "auto", recon: str = "train",
         preview: bool = True):
    """Run one job: `modal run app.py --video house.mp4 [--pose-method da3] [--recon ct3d_init]`."""
    job_id = _upload_job(Path(video), name)
    print(f"Job {job_id}: pose_method={pose_method} recon={recon} (this takes a while)...")
    report = process_scene.remote(job_id, pose_method=pose_method, recon=recon, preview=preview)
    print(report)
    print(f"Done. View at  viewer.html?id={job_id}")


@app.local_entrypoint()
def bench(video: str, methods: str = "colmap,colmap_da3,da3", recons: str = "train",
          steps: int = 0, out: str = "bench.csv"):
    """Compare pose methods x reconstructions on one video, in parallel, every 8th frame held out.

    `modal run app.py::bench --video house.mp4 --recons train,ct3d_init` -> bench.csv with
    PSNR/SSIM/LPIPS of the final splat and of the 3DCT preview, Gaussian count, .sog size and
    per-stage timings. `--steps 0` uses each recon's default (30k train, 10k ct3d_init).
    Note: for `da3` gsplat refines training poses but not held-out poses, which slightly
    penalises its scores (compare visually too).
    """
    import csv

    src = Path(video)
    grid = [(m, r) for m in methods.split(",") for r in recons.split(",")]
    runs = {g: _upload_job(src, f"bench:{src.stem}:{g[0]}:{g[1]}") for g in grid}
    calls = {g: process_scene.spawn(jid, pose_method=g[0], recon=g[1], steps=steps or None, evaluate=True)
             for g, jid in runs.items()}
    rows = []
    for (m, rc), call in calls.items():
        base = {"method": m, "recon": rc, "job_id": runs[(m, rc)]}
        try:
            r = call.get()
            met, t = r.get("metrics", {}), r.get("timings", {})
            ct = r.get("ct3d") or {}
            prev = (ct.get("metrics") or {}).get("preview", {})
            rows.append({**base, "psnr": met.get("psnr"), "ssim": met.get("ssim"), "lpips": met.get("lpips"),
                         "num_gs": met.get("num_GS"), "sog_mb": r.get("sog_mb"), "steps": r.get("steps"),
                         "used_method": r.get("used_method"), "used_recon": r.get("used_recon"),
                         "preview_psnr": prev.get("psnr"), "preview_ssim": prev.get("ssim"),
                         "preview_lpips": prev.get("lpips"), "ct3d_error": ct.get("error") or ct.get("skipped"),
                         "t_total": round(sum(t.values()), 1), **{f"t_{k}": v for k, v in t.items()}})
        except Exception as exc:
            rows.append({**base, "error": str(exc)})
        print(rows[-1], flush=True)
    first = ("method", "recon", "job_id", "psnr", "ssim", "lpips", "preview_psnr", "t_total")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (first.index(k) if k in first else 99, k))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}. View each result at viewer.html?id=<job_id> (add &variant=preview for 3DCT)")
