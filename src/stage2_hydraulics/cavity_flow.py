"""Stage 2: Perforated divider hydraulic loss, 4-wall perimeter contact, and seam utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PerforatedPlateLoss:
    porosity: float
    approach_velocity_m_s: float
    loss_coefficient_k: float
    pressure_drop_kpa: float


def perforated_plate_pressure_drop(
    orifice_diameters_mm: Sequence[float],
    total_plate_area_mm2: float,
    volumetric_flow_m3_s: float,
    fluid_density_kg_m3: float = 1040.0,
) -> PerforatedPlateLoss:
    """Compute sharp-edged perforated baffle pressure drop via Idelchik-style correlation."""
    if total_plate_area_mm2 <= 0.0 or not orifice_diameters_mm:
        raise ValueError("Plate area must be positive and at least one orifice is required.")

    open_area_mm2 = sum(0.25 * math.pi * (d ** 2) for d in orifice_diameters_mm)
    phi = open_area_mm2 / total_plate_area_mm2
    if not (0.0 < phi < 1.0):
        raise ValueError(f"Porosity must lie in (0, 1); computed phi={phi:.4f}")

    v0 = volumetric_flow_m3_s / (total_plate_area_mm2 * 1e-6)
    k_loss = ((0.707 * ((1.0 - phi) ** 0.375) + (1.0 - phi)) ** 2) / (phi ** 2)
    dp_pa = k_loss * 0.5 * fluid_density_kg_m3 * (v0 ** 2)

    return PerforatedPlateLoss(
        porosity=phi,
        approach_velocity_m_s=v0,
        loss_coefficient_k=k_loss,
        pressure_drop_kpa=dp_pa / 1000.0,
    )


def divider_contacts_four_walls(
    divider_bounds: Tuple[float, float, float, float, float, float],
    cavity_verts_xyz: np.ndarray,
    wall_tol_mm: float = 2.5,
    slab_half_width_mm: float = 12.0,
) -> bool:
    """Verify a divider (including perimeter fillets) spans local cavity floor, roof, and both side walls."""
    g_xmin, g_xmax, g_ymin, g_ymax, g_zmin, g_zmax = divider_bounds
    verts = np.asarray(cavity_verts_xyz, dtype=float)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        return False
    slab = verts[(verts[:, 0] >= g_xmin - slab_half_width_mm) & (verts[:, 0] <= g_xmax + slab_half_width_mm)]
    if len(slab) < 8:
        slab = verts
    return bool(
        g_ymin <= float(slab[:, 1].min()) + wall_tol_mm
        and g_ymax >= float(slab[:, 1].max()) - wall_tol_mm
        and g_zmin <= float(slab[:, 2].min()) + wall_tol_mm
        and g_zmax >= float(slab[:, 2].max()) - wall_tol_mm
    )
