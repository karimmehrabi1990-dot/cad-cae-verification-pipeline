"""Stage 1: Representation-independent B-Rep auditing, adaptive thickness sampling, and concavity detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class CircleFitResult:
    is_circle: bool
    diameter: float
    center: Tuple[float, float, float]
    max_radial_error: float


@dataclass(frozen=True)
class PlaneFitResult:
    is_planar: bool
    normal: Tuple[float, float, float]
    origin: Tuple[float, float, float]
    max_plane_error: float


def fit_3d_circle_points(
    points_3d: Iterable[Tuple[float, float, float]],
    total_arc_length: float,
    plane_tol: float = 2e-2,
    radial_tol: float = 1e-2,
    max_angular_gap_rad: float = 0.45,
) -> CircleFitResult:
    """Verify whether sampled 3D wire points form an exact closed circle (analytic or B-spline)."""
    arr = np.asarray(list(points_3d), dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 12 or total_arc_length <= 1e-6:
        return CircleFitResult(False, 0.0, (0.0, 0.0, 0.0), float("inf"))

    mean = arr.mean(axis=0)
    centered = arr - mean
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    if len(s_vals) < 3 or s_vals[1] < 1e-4:
        return CircleFitResult(False, 0.0, (0.0, 0.0, 0.0), float("inf"))

    plane_err = float(np.max(np.abs(centered @ vt[2])))
    if plane_err > plane_tol:
        return CircleFitResult(False, 0.0, (0.0, 0.0, 0.0), plane_err)

    u_ax, v_ax = vt[0], vt[1]
    x2, y2 = centered @ u_ax, centered @ v_ax
    sol, _, _, _ = np.linalg.lstsq(np.column_stack([2.0 * x2, 2.0 * y2, np.ones(len(x2))]), x2 * x2 + y2 * y2, rcond=None)
    cx2, cy2, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c0 + cx2 * cx2 + cy2 * cy2
    if r2 <= 1e-12:
        return CircleFitResult(False, 0.0, (0.0, 0.0, 0.0), float("inf"))

    r_fit = math.sqrt(r2)
    r_err = float(np.max(np.abs(np.hypot(x2 - cx2, y2 - cy2) - r_fit)))
    if r_err > radial_tol:
        return CircleFitResult(False, 0.0, (0.0, 0.0, 0.0), r_err)

    expected_perim = 2.0 * math.pi * r_fit
    if abs(total_arc_length - expected_perim) > max(5e-2, 0.01 * expected_perim):
        return CircleFitResult(False, 0.0, (0.0, 0.0, 0.0), r_err)

    angles = np.sort(np.arctan2(y2 - cy2, x2 - cx2))
    gaps = np.diff(np.append(angles, angles[0] + 2.0 * math.pi))
    if float(np.max(gaps)) > max_angular_gap_rad:
        return CircleFitResult(False, 0.0, (0.0, 0.0, 0.0), r_err)

    center_3d = mean + cx2 * u_ax + cy2 * v_ax
    return CircleFitResult(True, 2.0 * r_fit, (float(center_3d[0]), float(center_3d[1]), float(center_3d[2])), r_err)


def fit_3d_plane_points(points_3d: Iterable[Tuple[float, float, float]], plane_tol: float = 1e-2) -> PlaneFitResult:
    """Detect geometrically planar faces independently of STEP surface encoding (analytic or B-spline)."""
    arr = np.asarray(list(points_3d), dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 3:
        return PlaneFitResult(False, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), float("inf"))
    mean = arr.mean(axis=0)
    ctr = arr - mean
    _, sv, vt = np.linalg.svd(ctr, full_matrices=False)
    if len(sv) < 3 or sv[1] < 1e-4:
        return PlaneFitResult(False, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), float("inf"))
    err = float(np.max(np.abs(ctr @ vt[2])))
    n = vt[2] / np.linalg.norm(vt[2])
    return PlaneFitResult(err <= plane_tol, (float(n[0]), float(n[1]), float(n[2])), (float(mean[0]), float(mean[1]), float(mean[2])), err)


def generate_triangle_thickness_probes(
    v0: Sequence[float], v1: Sequence[float], v2: Sequence[float], include_near_boundary: bool = True
) -> List[np.ndarray]:
    """Generate centroid plus near-boundary (0.88/0.06/0.06) barycentric probe points for tapered walls."""
    p0, p1, p2 = np.asarray(v0, dtype=float), np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
    probes = [(p0 + p1 + p2) / 3.0]
    if include_near_boundary:
        probes.append(0.88 * p0 + 0.06 * p1 + 0.06 * p2)
        probes.append(0.06 * p0 + 0.88 * p1 + 0.06 * p2)
        probes.append(0.06 * p0 + 0.06 * p1 + 0.88 * p2)
    return probes


def is_sharp_concave_edge_ring(inside_flags: Sequence[bool]) -> bool:
    """Detect concave solid dihedral sectors > 185 deg using a 36-point offset probe ring."""
    if len(inside_flags) != 36:
        raise ValueError(f"Expected 36 angular ring samples, got {len(inside_flags)}")
    return sum(bool(flag) for flag in inside_flags) >= 19


def dry_mass_kg(volume_mm3: float, density_kg_m3: float = 2700.0) -> float:
    return float(volume_mm3) * 1e-9 * float(density_kg_m3)
