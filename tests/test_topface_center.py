# SPDX-License-Identifier: MulanPSL-2.0
"""斜视时顶面中心不能被轮廓高度的视差拉偏。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grasp_geometry.core.vision import topface  # noqa: E402


def _oblique_scene(theta_deg=43.0, height_m=0.047, half_a=0.055, half_b=0.026,
                   width=480, height=360, fx=380.0):
    """相机斜看一块平板，板上放一个已知尺寸和中心的方块，返回深度图与真值中心。"""
    K = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])
    D = np.zeros(5)
    theta = np.deg2rad(theta_deg)
    normal = np.array([np.sin(theta), 0.0, -np.cos(theta)])
    normal /= np.linalg.norm(normal)
    axis_v = np.array([0.0, 1.0, 0.0])
    axis_u = np.cross(axis_v, normal)
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(normal, axis_u)
    plane_point = np.array([0.0, 0.0, 0.55])
    plane_c = float(normal @ plane_point)
    base_center = plane_point + 0.02 * axis_u + 0.01 * axis_v
    top_center = base_center + height_m * normal
    top_c = plane_c + height_m

    xs, ys = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    rays = np.stack([(xs - K[0, 2]) / fx, (ys - K[1, 2]) / fx, np.ones_like(xs)], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        best_t = np.full(rays.shape[:2], np.inf)
        t_top = top_c / (rays @ normal)
        hit = t_top[..., None] * rays
        ok = ((t_top > 0)
              & (np.abs((hit - top_center) @ axis_u) <= half_a)
              & (np.abs((hit - top_center) @ axis_v) <= half_b))
        best_t = np.where(ok, np.minimum(best_t, t_top), best_t)
        for axis, half, other, other_half in ((axis_u, half_a, axis_v, half_b),
                                              (axis_v, half_b, axis_u, half_a)):
            for sign in (-1.0, 1.0):
                t_side = (sign * half + float(axis @ base_center)) / (rays @ axis)
                hit = t_side[..., None] * rays
                rel = hit - base_center
                ok = ((t_side > 0)
                      & (np.abs(rel @ other) <= other_half)
                      & ((rel @ normal) >= 0.0)
                      & ((rel @ normal) <= height_m))
                best_t = np.where(ok, np.minimum(best_t, t_side), best_t)
        t_plane = plane_c / (rays @ normal)
        best_t = np.where((t_plane > 0) & ~np.isfinite(best_t), t_plane, best_t)
    depth_mm = np.where(np.isfinite(best_t), np.round(best_t * 1000.0), 0).astype(np.uint16)

    corners = np.array([
        base_center + sa * half_a * axis_u + sb * half_b * axis_v + sh * normal
        for sa in (-1, 1) for sb in (-1, 1) for sh in (0.0, height_m)
    ])
    uv = corners @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    bbox = [float(uv[:, 0].min()), float(uv[:, 1].min()),
            float(uv[:, 0].max()), float(uv[:, 1].max()), 0.0]
    return K, D, depth_mm, bbox, top_center


class TopfaceObliqueCenterTest(unittest.TestCase):
    def test_oblique_top_center_not_pulled_by_silhouette_parallax(self) -> None:
        K, D, depth_mm, bbox, top_center = _oblique_scene()
        result = topface.estimate(depth_mm, K, D, bbox)
        self.assertTrue(result.get("ok"), result.get("why"))
        error = (np.asarray(result["top_point"]) - top_center) * 1000.0
        self.assertLess(float(np.linalg.norm(error[:2])), 12.0,
                        f"斜视顶面中心横向误差 {error.round(1).tolist()} mm")


if __name__ == "__main__":
    unittest.main()
