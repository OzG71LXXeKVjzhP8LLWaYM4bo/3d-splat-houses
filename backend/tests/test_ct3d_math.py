import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colmap_io import quat_to_rot  # noqa: E402
from ct3d_math import (SH_C1, _P1, canonical_frame, dc_opacity_logit, normalize_c2w,  # noqa: E402
                       quat_mul, rotate_sh_band1, select_views, to_world)

rng = np.random.default_rng(0)


def random_rot():
    A = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    return A * np.sign(np.linalg.det(A))


def random_cams(n=20):
    c2w = np.tile(np.eye(4), (n, 1, 1))
    base = random_rot()
    for i in range(n):  # cameras roughly facing the same way, as along a walk
        small = np.linalg.qr(np.eye(3) + 0.2 * rng.normal(size=(3, 3)))[0]
        small *= np.sign(np.linalg.det(small))
        c2w[i, :3, :3] = base @ small
        c2w[i, :3, 3] = rng.normal(size=3) * 3 + 10
    return c2w


def shim_reference(c2w):
    """Direct numpy port of the repo's apply_normalize_shim(mode='camera')."""
    pos, fwd, down = c2w[:, :3, 3].mean(0), c2w[:, :3, 2].mean(0), c2w[:, :3, 1].mean(0)
    fwd = fwd / np.linalg.norm(fwd)
    down = down - down.dot(fwd) * fwd
    down /= np.linalg.norm(down)
    right = np.cross(down, fwd)
    P = np.eye(4)
    P[:3, :4] = np.stack([right, down, fwd, pos], 1)
    out = np.linalg.inv(P)[None] @ c2w
    out[:, :3, 3] *= 1 / np.linalg.norm(out[:, :3, 3], axis=1).max()
    return out


def test_normalization_matches_repo_shim():
    c2w = random_cams()
    M, s = canonical_frame(c2w)
    np.testing.assert_allclose(normalize_c2w(c2w, M, s), shim_reference(c2w), atol=1e-10)
    assert np.isclose(np.linalg.norm(normalize_c2w(c2w, M, s)[:, :3, 3], axis=1).max(), 1)


def test_to_world_inverts_normalization():
    c2w = random_cams()
    M, s = canonical_frame(c2w)
    x_world = rng.normal(size=(100, 3)) * 5
    x_norm = s * ((x_world - M[:3, 3]) @ M[:3, :3])  # x_n = s * M^-1 x
    out = to_world(x_norm, np.zeros((100, 3)), np.tile([1.0, 0, 0, 0], (100, 1)), np.zeros((100, 9, 3)), M, s)
    np.testing.assert_allclose(out["means"], x_world, atol=1e-9)


def test_covariance_transforms_with_world():
    c2w = random_cams()
    M, s = canonical_frame(c2w)
    q = rng.normal(size=(50, 4))
    log_s = rng.normal(size=(50, 3))
    out = to_world(np.zeros((50, 3)), log_s, q, np.zeros((50, 9, 3)), M, s)
    R = M[:3, :3]
    for i in range(50):
        Rn = quat_to_rot(*(q[i] / np.linalg.norm(q[i])))
        cov_n = Rn @ np.diag(np.exp(2 * log_s[i])) @ Rn.T
        expected = R @ cov_n @ R.T / s**2
        Rw = quat_to_rot(*out["quats"][i])
        got = Rw @ np.diag(np.exp(2 * out["scales"][i])) @ Rw.T
        np.testing.assert_allclose(got, expected, atol=1e-9)


def test_sh_band1_rotation_preserves_colour():
    R = random_rot()
    c = rng.normal(size=(10, 3, 3))
    c_rot = rotate_sh_band1(c, R)
    for _ in range(20):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        before = np.einsum("k,nkc->nc", SH_C1 * _P1 @ d, c)
        after = np.einsum("k,nkc->nc", SH_C1 * _P1 @ (R @ d), c_rot)
        np.testing.assert_allclose(after, before, atol=1e-10)


def test_quat_mul_matches_rotation_product():
    a, b = rng.normal(size=4), rng.normal(size=4)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    np.testing.assert_allclose(quat_to_rot(*quat_mul(a, b)), quat_to_rot(*a) @ quat_to_rot(*b), atol=1e-10)


def test_dc_opacity():
    op = rng.normal(size=(5, 9, 1))
    np.testing.assert_allclose(dc_opacity_logit(op), 0.28209479177387814 * op[:, 0, 0])
    flat = rng.normal(size=5)
    np.testing.assert_array_equal(dc_opacity_logit(flat), flat)


@pytest.mark.parametrize("n,max_views,evaluate", [(250, 64, False), (250, 64, True), (40, 64, True), (16, 64, False)])
def test_select_views(n, max_views, evaluate):
    ctx, tgt = select_views(n, max_views, evaluate)
    assert len(ctx) <= max_views and ctx == sorted(ctx)
    assert not set(ctx) & set(tgt)
    if evaluate:
        assert tgt == list(range(0, n, 8))
    else:
        assert tgt == []
    assert ctx[0] in (0, 1) and ctx[-1] in (n - 1, n - 2)  # spans the whole walk
