"""Minimal COLMAP text-model reading/writing (numpy only, no COLMAP install needed).

Conventions follow COLMAP: R, t map world -> camera (OpenCV axes: x right, y down, z forward).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0."""
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def _data_lines(path: Path) -> list[str]:
    return [l for l in path.read_text().splitlines() if not l.startswith("#")]


def read_images_txt(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """images.txt -> [(name, R world->cam, t)], in file order."""
    lines = _data_lines(path)
    out = []
    for line in lines[::2]:  # every second line is the 2D point list (may be empty)
        p = line.split()
        if not p:
            continue
        R = quat_to_rot(*map(float, p[1:5]))
        t = np.array(list(map(float, p[5:8])))
        out.append((p[9], R, t))
    return out


def read_pinhole_camera_txt(path: Path) -> tuple[int, int, np.ndarray]:
    """First camera of cameras.txt (PINHOLE or SIMPLE_PINHOLE) -> (width, height, K)."""
    for line in _data_lines(path):
        p = line.split()
        if not p:
            continue
        model, w, h, params = p[1], int(p[2]), int(p[3]), list(map(float, p[4:]))
        if model == "PINHOLE":
            fx, fy, cx, cy = params
        elif model == "SIMPLE_PINHOLE":
            fx, cx, cy = params
            fy = fx
        else:
            raise ValueError(f"Expected an undistorted PINHOLE camera, got {model}")
        return w, h, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    raise ValueError(f"No camera in {path}")


def write_text_model(out_dir: Path, width: int, height: int, K: np.ndarray,
                     images: list[tuple[str, np.ndarray, np.ndarray]],
                     xyz: np.ndarray, rgb: np.ndarray, obs_image: np.ndarray, obs_xy: np.ndarray) -> None:
    """Write cameras/images/points3D.txt with one shared PINHOLE camera.

    images: [(name, R w2c, t)]; point i was observed once, in image index obs_image[i]
    at full-resolution pixel obs_xy[i]. Tracks let gsplat's --depth_loss supervise depth.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    (out_dir / "cameras.txt").write_text(f"1 PINHOLE {width} {height} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")

    order = np.argsort(obs_image, kind="stable")
    starts = np.searchsorted(obs_image[order], np.arange(len(images) + 1))
    point2d_idx = np.empty(len(xyz), dtype=np.int64)
    img_lines = []
    for i, (name, R, t) in enumerate(images):
        ids = order[starts[i]:starts[i + 1]]
        point2d_idx[ids] = np.arange(len(ids))
        q = rot_to_quat(R)
        img_lines.append(f"{i + 1} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} "
                         f"{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} 1 {name}")
        img_lines.append(" ".join(f"{obs_xy[j, 0]:.2f} {obs_xy[j, 1]:.2f} {j + 1}" for j in ids))
    (out_dir / "images.txt").write_text("\n".join(img_lines) + "\n")

    with open(out_dir / "points3D.txt", "w") as f:
        for j in range(len(xyz)):
            x, y, z = xyz[j]
            r, g, b = rgb[j]
            f.write(f"{j + 1} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} 0 {obs_image[j] + 1} {point2d_idx[j]}\n")
