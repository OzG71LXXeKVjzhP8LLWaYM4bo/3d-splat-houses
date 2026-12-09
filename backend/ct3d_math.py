"""Numpy-only geometry for 3D Consistency Tokens (3DCT): view selection, the repo's "camera"
scene normalization (and its inverse), and Gaussian conversion back to the COLMAP/DA3 world.

Mirrors `src/dataset/shims/normalize_shim.py` of github.com/stnamjef/3DConsistencyTokens
(mode "camera") so that 3DCT outputs can be mapped back into the frame `meta.json` uses.
"""

from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199

# gsplat's real SH band-1 basis is Y(d) = C1 * P @ d with d = (x, y, z):
# Y_1 = -C1*y, Y_2 = C1*z, Y_3 = -C1*x
_P1 = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=np.float64)


def select_views(n: int, max_views: int, evaluate: bool) -> tuple[list[int], list[int]]:
    """Context views evenly spread over the walk; targets = every 8th frame when evaluating
    (the same split as gsplat's --test_every 8)."""
    targets = [i for i in range(n) if evaluate and i % 8 == 0]
    pool = [i for i in range(n) if i not in set(targets)]
    if len(pool) > max_views:
        pick = np.linspace(0, len(pool) - 1, max_views).round().astype(int)
        pool = [pool[i] for i in sorted(set(pick.tolist()))]
    return pool, targets


def canonical_frame(c2w: np.ndarray) -> tuple[np.ndarray, float]:
    """(M, s) such that the 3DCT-normalized world is x_n = s * (M^-1 @ x).

    M (4x4) has columns [right, down, forward, mean position] of the context cameras
    (Gram-Schmidt), and s puts the farthest context camera at distance 1.
    """
    c2w = np.asarray(c2w, dtype=np.float64)
    position = c2w[:, :3, 3].mean(0)
    forward = c2w[:, :3, 2].mean(0)
    down = c2w[:, :3, 1].mean(0)
    forward /= np.linalg.norm(forward)
    down = down - down.dot(forward) * forward
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, down, forward, position
    if not np.isfinite(M).all() or abs(np.linalg.det(M[:3, :3]) - 1) > 1e-2:
        raise ValueError("Degenerate camera layout for 3DCT normalization")
    centers = (np.linalg.inv(M)[None] @ c2w)[:, :3, 3]
    s = 1.0 / np.linalg.norm(centers, axis=1).max()
    return M, float(s)


def normalize_c2w(c2w: np.ndarray, M: np.ndarray, s: float) -> np.ndarray:
    out = np.linalg.inv(M)[None] @ np.asarray(c2w, dtype=np.float64)
    out[:, :3, 3] *= s
    return out


def quat_from_rot(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> (w, x, y, z), w >= 0."""
    from colmap_io import rot_to_quat
    return rot_to_quat(R)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a ⊗ b for (..., 4) wxyz quaternions."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def rotate_sh_band1(sh1: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate band-1 SH coefficients (N, 3 coeffs, 3 channels) by world rotation R:
    colour(d) is preserved for d' = R d."""
    T = _P1 @ R @ _P1.T
    return np.einsum("ij,njc->nic", T, sh1)


def dc_opacity_logit(opacities: np.ndarray) -> np.ndarray:
    """3DCT's view-dependent opacity is an SH-evaluated logit; keep its direction-average (DC)."""
    if opacities.ndim == 1:
        return opacities
    return SH_C0 * opacities[:, 0, 0]


def to_world(means: np.ndarray, log_scales: np.ndarray, quats: np.ndarray, shs: np.ndarray,
             M: np.ndarray, s: float) -> dict[str, np.ndarray]:
    """Map Gaussians from the 3DCT-normalized frame back to the input world.

    Returns sh0 (N,1,3) and shN (N,3,3) with band 1 rotated. Band 2 is dropped (v1
    simplification), so the output is SH degree 1.
    """
    R = M[:3, :3]
    q = quats / np.linalg.norm(quats, axis=-1, keepdims=True)
    out = {
        "means": (means / s) @ R.T + M[:3, 3],
        "scales": log_scales - np.log(s),
        "quats": quat_mul(np.broadcast_to(quat_from_rot(R), q.shape), q),
        "sh0": shs[:, :1, :],
        "shN": rotate_sh_band1(shs[:, 1:4, :], R) if shs.shape[1] >= 4 else np.zeros((len(shs), 0, 3)),
    }
    return out
