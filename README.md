# Automated 3-Stage CAD/CAE Verification Pipeline

An open-source, modular Python engineering verification framework connecting **CadQuery (OpenCASCADE)**, **Gmsh**, and **CalculiX (`ccx`)** to evaluate 3D mechanical components from STEP geometry without manual GUI intervention.

Designed around three independent, testable stages:
1. **Stage 1 — Parametric B-Rep & Fabricability Audit (`src/stage1_geometry/`):** Solid validity, representation-independent 3D circle & planar B-spline recognition via SVD, adaptive multi-level ray-cast wall thickness with near-boundary probing, and 36-point angular ring concave-junction detection (`> 185°`).
2. **Stage 2 — Internal Fluid Cavity & Hydraulic Verification (`src/stage2_hydraulics/`):** Perforated-plate pressure-drop calculation, connectivity-first series flow separation, coplanar split-seam filtering, noncircular opening interior centroid probing, and fillet-aware 4-wall perimeter contact checks.
3. **Stage 3 — Quadratic `C3D10` Static & Modal CalculiX FEA (`src/stage3_fea/`):** `.inp` / `.dat` parsers, surface boundary extraction, exact 4-point Gauss Jacobian determinant verification with local midside repair, full 10-node quadratic shape-function Gauss-point stress filtering, two-step `*STATIC` + `*FREQUENCY, SOLVER=SPOOLES` deck generation, and genuine-refinement + limit-crossing convergence guards.

## Repository Structure

```text
cad-cae-verification-pipeline/
├── README.md
├── ARCHITECTURE.md
├── LICENSE
├── requirements.txt
├── examples/
│   └── parametric_manifold.py           # Original aluminum manifold housing (320x180x140 mm)
├── scripts/
│   └── run_pipeline.sh                  # Linux test & verification runner
├── src/
│   ├── stage1_geometry/
│   │   └── brep_audit.py                # SVD circle/plane fits, adaptive thickness, concavity ring
│   ├── stage2_hydraulics/
│   │   └── cavity_flow.py               # Perforated divider loss, 4-wall contact, seam checks
│   └── stage3_fea/
│       └── calculix_driver.py           # C3D10 parser, Jacobian guard, 10-node Gauss map, deck & .dat parser
└── tests/
    └── test_pipeline.py                 # Full unittest verification suite for Stages 1–3
```

## Quick Start (Linux)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the complete unit test suite across Stages 1, 2, and 3
python3 -m unittest discover -s tests -v

# Generate the original example manifold STEP geometry (requires cadquery)
python3 examples/parametric_manifold.py --out build/manifold_demo.step
```

## Author

**Sina (Karim) Mehrabi** — Mechanical & Aerospace Engineer | PhD Candidate in Fluid Mechanics (ETSIAE-UPM)  
ORCID: [0009-0000-2704-0465](https://orcid.org/0009-0000-2704-0465) · GitHub: [@karimmehrabi1990-dot](https://github.com/karimmehrabi1990-dot)
