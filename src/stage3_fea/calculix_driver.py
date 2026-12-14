"""Stage 3: CalculiX C3D10 parser, 4-point Gauss Jacobian guard, 10-node stress mapping, and convergence guard."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ALPHA_IP = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
BETA_IP = (5.0 - math.sqrt(5.0)) / 20.0

BARY_IPS = (
    (ALPHA_IP, BETA_IP, BETA_IP, BETA_IP),
    (BETA_IP, ALPHA_IP, BETA_IP, BETA_IP),
    (BETA_IP, BETA_IP, ALPHA_IP, BETA_IP),
    (BETA_IP, BETA_IP, BETA_IP, ALPHA_IP),
)

TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?")


def c3d10_shape_functions(l0: float, l1: float, l2: float, l3: float) -> np.ndarray:
    """Return Abaqus/CalculiX C3D10 quadratic shape functions N0..N9."""
    return np.array([
        l0 * (2.0 * l0 - 1.0),
        l1 * (2.0 * l1 - 1.0),
        l2 * (2.0 * l2 - 1.0),
        l3 * (2.0 * l3 - 1.0),
        4.0 * l0 * l1,
        4.0 * l1 * l2,
        4.0 * l2 * l0,
        4.0 * l0 * l3,
        4.0 * l1 * l3,
        4.0 * l2 * l3,
    ], dtype=float)


def c3d10_shape_derivatives(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Return (3, 10) shape-function derivatives dN/d(xi, eta, zeta) for C3D10."""
    l0 = 1.0 - xi - eta - zeta
    l1, l2, l3 = xi, eta, zeta
    dl0 = np.array([4 * l0 - 1, 0, 0, 0, 4 * l1, 0, 4 * l2, 4 * l3, 0, 0], dtype=float)
    dl1 = np.array([0, 4 * l1 - 1, 0, 0, 4 * l0, 4 * l2, 0, 0, 4 * l3, 0], dtype=float)
    dl2 = np.array([0, 0, 4 * l2 - 1, 0, 0, 4 * l1, 4 * l0, 0, 0, 4 * l3], dtype=float)
    dl3 = np.array([0, 0, 0, 4 * l3 - 1, 0, 0, 0, 4 * l0, 4 * l1, 4 * l2], dtype=float)
    return np.vstack([dl1 - dl0, dl2 - dl0, dl3 - dl0])


def min_c3d10_gauss_jacobian(elem_coords_10x3: np.ndarray) -> float:
    """Evaluate minimum C3D10 Jacobian determinant across all 4 Gauss integration points."""
    coords = np.asarray(elem_coords_10x3, dtype=float)
    if coords.shape != (10, 3):
        raise ValueError(f"Expected (10, 3) element coordinates, got {coords.shape}")
    gauss_ref = (
        (BETA_IP, BETA_IP, BETA_IP),
        (ALPHA_IP, BETA_IP, BETA_IP),
        (BETA_IP, ALPHA_IP, BETA_IP),
        (BETA_IP, BETA_IP, ALPHA_IP),
    )
    return min(float(np.linalg.det(c3d10_shape_derivatives(*gp) @ coords)) for gp in gauss_ref)


def repair_inverted_c3d10_element(elem_coords_10x3: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Straighten midside nodes locally only if any of the 4 Gauss Jacobians violates positivity."""
    el = np.array(elem_coords_10x3, dtype=float, copy=True)
    det_lin = float(np.linalg.det(np.stack([el[1] - el[0], el[2] - el[0], el[3] - el[0]])))
    if det_lin <= 0.0:
        raise ValueError("Linear corner tetrahedron has nonpositive volume; fix corner winding first.")
    if min_c3d10_gauss_jacobian(el) > max(1e-9, 0.05 * det_lin):
        return el, False
    for m_off, (a, b) in enumerate(TET_EDGES):
        el[4 + m_off] = 0.5 * (el[a] + el[b])
    return el, True


def map_c3d10_gauss_points(elem_coords_10x3: np.ndarray) -> np.ndarray:
    """Map all 4 Gauss integration points of a curved C3D10 element into physical 3D space."""
    coords = np.asarray(elem_coords_10x3, dtype=float)
    return np.vstack([c3d10_shape_functions(*bary) @ coords for bary in BARY_IPS])


def parse_calculix_dat_outputs(dat_text: str) -> Tuple[float | None, Dict[int, List[Tuple[int, float]]]]:
    """Extract Mode 1 frequency (Hz) and unaveraged Gauss-point von Mises stresses from CalculiX .dat text."""
    mode1_hz = None
    elem_ip_vm: Dict[int, List[Tuple[int, float]]] = {}
    in_eig, in_stress = False, False

    for line in dat_text.splitlines():
        if "E I G E N V A L U E   O U T P U T" in line:
            in_eig, in_stress = True, False
            continue
        if in_eig:
            m = re.match(r"^\s*1\s+[-+0-9.E]+\s+[-+0-9.E]+\s+([-+0-9.E]+)", line)
            if m:
                mode1_hz = float(m.group(1))
                in_eig = False
            continue

        s = line.strip()
        if s.lower().startswith("stresses"):
            in_stress = True
            continue
        if in_stress:
            if not s or s.startswith("E I G E N") or s.startswith("d i s p"):
                if elem_ip_vm:
                    in_stress = False
                continue
            nums = _FLOAT_RE.findall(s)
            if len(nums) >= 8 and nums[0].isdigit() and nums[1].isdigit():
                eid, ipt = int(nums[0]), int(nums[1])
                sxx, syy, szz, sxy, sxz, syz = (float(nums[k].replace("D", "E")) for k in range(2, 8))
                vm = math.sqrt(
                    0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2 + 6.0 * (sxy ** 2 + sxz ** 2 + syz ** 2))
                )
                elem_ip_vm.setdefault(eid, []).append((ipt, vm))

    return mode1_hz, elem_ip_vm


def check_mesh_refinement_and_convergence(
    coarse: Dict[str, float],
    fine: Dict[str, float],
    limits: Dict[str, float],
    min_node_ratio: float = 1.05,
) -> Tuple[bool, str]:
    """Verify genuine mesh refinement and require further refinement if consecutive meshes cross any gate limit."""
    if fine["n_nodes"] < int(coarse["n_nodes"] * min_node_ratio):
        return False, f"Insufficient node refinement ({coarse['n_nodes']} -> {fine['n_nodes']})"
    if fine["clmax"] >= coarse["clmax"] - 1e-3:
        return False, f"Characteristic length did not decrease ({coarse['clmax']} -> {fine['clmax']})"

    if (coarse["max_vm_mpa"] <= limits["vm_max"]) != (fine["max_vm_mpa"] <= limits["vm_max"]):
        return False, "Stress verdict crossed threshold between meshes; further refinement required"
    if (coarse["max_disp_mm"] <= limits["disp_max"]) != (fine["max_disp_mm"] <= limits["disp_max"]):
        return False, "Displacement verdict crossed threshold between meshes; further refinement required"
    if (coarse["mode1_hz"] >= limits["freq_min"]) != (fine["mode1_hz"] >= limits["freq_min"]):
        return False, "Modal frequency verdict crossed threshold between meshes; further refinement required"

    vm_ok = abs(fine["max_vm_mpa"] - coarse["max_vm_mpa"]) <= max(8.0, 0.25 * fine["max_vm_mpa"])
    disp_ok = abs(fine["max_disp_mm"] - coarse["max_disp_mm"]) <= max(0.03, 0.18 * fine["max_disp_mm"])
    freq_ok = abs(fine["mode1_hz"] - coarse["mode1_hz"]) / max(fine["mode1_hz"], 1e-6) <= 0.08
    if vm_ok and disp_ok and freq_ok:
        return True, "Converged"
    return False, "Relative difference exceeded mesh-independence tolerance"


def build_calculix_deck(
    mesh_include: str,
    elset: str,
    clamped_nids: Sequence[int],
    dload_cards: Sequence[str],
    e_mpa: float = 68900.0,
    nu: float = 0.33,
    rho_t_mm3: float = 2.70e-9,
    use_iterative_static: bool = False,
) -> str:
    """Assemble a two-step CalculiX deck with explicit *FREQUENCY, SOLVER=SPOOLES modal override."""
    static_card = "*STATIC, SOLVER=ITERATIVE CHOLESKY" if use_iterative_static else "*STATIC"
    nset_lines: List[str] = ["*NSET, NSET=NCLAMP"]
    for i in range(0, len(clamped_nids), 12):
        nset_lines.append(", ".join(str(n) for n in clamped_nids[i : i + 12]))

    lines = [
        f"*INCLUDE, INPUT={mesh_include}",
        "*MATERIAL, NAME=AL6061T6",
        "*ELASTIC",
        f"{e_mpa:.1f}, {nu:.4f}",
        "*DENSITY",
        f"{rho_t_mm3:.6e}",
        f"*SOLID SECTION, ELSET={elset}, MATERIAL=AL6061T6",
        *nset_lines,
        "*BOUNDARY",
        "NCLAMP, 1, 3, 0.0",
        "** STEP 1: Static Pressure & Inertial Load",
        "*STEP",
        static_card,
        "*DLOAD",
        *dload_cards,
        "*NODE FILE",
        "U",
        f"*EL PRINT, ELSET={elset}",
        "S",
        "*END STEP",
        "** STEP 2: Dry Modal Analysis (explicit SPOOLES override)",
        "*STEP",
        "*FREQUENCY, SOLVER=SPOOLES",
        "5",
        "*BOUNDARY, OP=NEW",
        "NCLAMP, 1, 3, 0.0",
        "*NODE FILE",
        "U",
        "*END STEP",
    ]
    return "\n".join(lines) + "\n"
