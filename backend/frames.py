"""Video -> sharp, evenly spaced frames for structure-from-motion."""

import shutil
import subprocess
from pathlib import Path


def extract_frames(video: Path, out_dir: Path, fps: float = 3.0, long_side: int = 1600,
                   target_frames: int = 250) -> int:
    """Extract frames with ffmpeg, then keep the sharpest frame in each window.

    Returns the number of frames kept in ``out_dir``.
    """
    import cv2

    raw_dir = out_dir.parent / "frames_raw"
    shutil.rmtree(raw_dir, ignore_errors=True)
    raw_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    scale = f"scale='if(gt(iw,ih),{long_side},-2)':'if(gt(iw,ih),-2,{long_side})'"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", f"fps={fps},{scale}", "-q:v", "2", str(raw_dir / "%05d.jpg")],
        check=True,
    )
    raw = sorted(raw_dir.glob("*.jpg"))
    if not raw:
        raise RuntimeError("No frames could be extracted from the video.")

    def sharpness(p: Path) -> float:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return float(cv2.Laplacian(img, cv2.CV_64F).var())

    # Split into target_frames windows and keep the sharpest of each: keeps
    # even coverage along the walk while dropping motion-blurred frames.
    window = max(1, len(raw) // target_frames)
    kept = 0
    for i in range(0, len(raw), window):
        best = max(raw[i:i + window], key=sharpness)
        shutil.copy(best, out_dir / f"{kept:05d}.jpg")
        kept += 1

    shutil.rmtree(raw_dir, ignore_errors=True)
    return kept
