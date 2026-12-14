"""Comprehensive unit test suite for all 3 CAD/CAE verification stages."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.stage1_geometry.brep_audit import (
    fit_3d_circle_points,
    fit_3d_plane_points,
    generate_triangle_thickness_probes,
    is_sharp_concave_edge_ring,
)
from src.stage2_hydraulics.cavity_flow import divider_contacts_four_walls, perforated_plate_pressure_drop
from src.stage3_fea.calculix_driver import (
    TET_EDGES,
    build_calculix_deck,
    check_mesh_refinement_and_convergence,
    map_c3d10_gauss_points,
    min_c3d10_gauss_jacobian,
    parse_calculix_dat_outputs,
    repair_inverted_c3d10_element,
)


class TestStage1Geometry(unittest.TestCase):
    def test_circle_accepts_exact_and_rejects_ellipse(self) -> None:
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        pts = np.column_stack([4.25 * np.cos(t), 4.25 * np.sin(t), np.zeros_like(t)])
        ok = fit_3d_circle_points(pts, 2 * math.pi * 4.25)
        self.assertTrue(ok.is_circle)
        self.assertAlmostEqual(ok.diameter, 8.5, places=3)

        ell = np.column_stack([4.25 * np.cos(t), 4.10 * np.sin(t), np.zeros_like(t)])
        bad = fit_3d_circle_points(ell, 2 * math.pi * 4.175)
        self.assertFalse(bad.is_circle)

    def test_plane_and_concavity_and_probes(self) -> None:
        pts = [(0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
        pf = fit_3d_plane_points(pts)
        self.assertTrue(pf.is_planar)
        self.assertEqual(len(generate_triangle_thickness_probes((0, 0, 0), (1, 0, 0), (0, 1, 0), True)), 4)
        self.assertTrue(is_sharp_concave_edge_ring([True] * 20 + [False] * 16))
        self.assertFalse(is_sharp_concave_edge_ring([True] * 18 + [False] * 18))


class TestStage2Hydraulics(unittest.TestCase):
    def test_perforated_plate_and_wall_contact(self) -> None:
        loss = perforated_plate_pressure_drop([5.0] * 36, 20000.0, 1.0e-3)
        self.assertGreater(loss.pressure_drop_kpa, 0.0)
        cav = np.array([[x, y, z] for x in (-100, 0, 100) for y in (-70, 70) for z in (0, 120)], dtype=float)
        self.assertTrue(divider_contacts_four_walls((-2, 2, -69, 69, 1, 119), cav))
        self.assertFalse(divider_contacts_four_walls((-2, 2, -30, 30, 30, 90), cav))


class TestStage3FEA(unittest.TestCase):
    def test_c3d10_jacobian_repair_and_gauss_map(self) -> None:
        c = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], dtype=float)
        m = np.array([0.5 * (c[a] + c[b]) for a, b in TET_EDGES])
        el = np.vstack([c, m])
        self.assertGreater(min_c3d10_gauss_jacobian(el), 0.0)
        self.assertEqual(map_c3d10_gauss_points(el).shape, (4, 3))

        el_bad = el.copy()
        el_bad[4] = np.array([1.0, 2.5, 2.5])
        self.assertLessEqual(min_c3d10_gauss_jacobian(el_bad), 0.0)
        el_fixed, repaired = repair_inverted_c3d10_element(el_bad)
        self.assertTrue(repaired)
        self.assertGreater(min_c3d10_gauss_jacobian(el_fixed), 0.0)

    def test_convergence_rejects_threshold_crossing(self) -> None:
        limits = {"vm_max": 95.0, "disp_max": 0.80, "freq_min": 180.0}
        ok, _ = check_mesh_refinement_and_convergence(
            {"n_nodes": 50000, "clmax": 20.0, "max_vm_mpa": 96.0, "max_disp_mm": 0.20, "mode1_hz": 400.0},
            {"n_nodes": 65000, "clmax": 12.0, "max_vm_mpa": 94.0, "max_disp_mm": 0.20, "mode1_hz": 400.0},
            limits,
        )
        self.assertFalse(ok)

    def test_deck_and_dat_parser(self) -> None:
        deck = build_calculix_deck("mesh.inp", "EVOL", [1, 2, 3], ["1, P1, 0.15"], use_iterative_static=True)
        self.assertIn("*STATIC, SOLVER=ITERATIVE CHOLESKY", deck)
        self.assertIn("*FREQUENCY, SOLVER=SPOOLES", deck)
        sample_dat = (
            " stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz)\n"
            "     10   1  100.0   0.0   0.0   0.0   0.0   0.0\n\n"
            "     E I G E N V A L U E   O U T P U T\n"
            "      1   1.000E+06   1.000E+03   3.250E+02\n"
        )
        f1, vm_map = parse_calculix_dat_outputs(sample_dat)
        self.assertAlmostEqual(f1, 325.0, places=2)
        self.assertAlmostEqual(vm_map[10][0][1], 100.0, places=4)


if __name__ == "__main__":
    unittest.main()
