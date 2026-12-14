# Technical Architecture & Verification Principles

## Stage 1: Representation-Independent B-Rep Auditing
* **3D Circle Fitting:** Handles rational B-spline/NURBS circular edges via SVD plane projection + least-squares circle fitting, enforcing tight radial deviation (`<= 0.01 mm`), perimeter closure, and maximum angular gap to reject polygons, ellipses, and open arcs.
* **Planar B-Spline Detection:** Evaluates face vertices via SVD to recognize geometrically flat surfaces even when exported as B-spline patches.
* **Near-Boundary Adaptive Thickness Sampling:** Samples both triangle centroids and near-vertex barycentric probes (`0.88 / 0.06 / 0.06`) across progressive refinement passes to catch thin tapered edges.
* **Sharp Concave Junction Detection:** Evaluates a 36-point offset ring (`10°` angular resolution) around sharp edges, flagging solid occupation `>= 19/36` (`> 185°`) so shallow reentrant junctions cannot slip past fillet requirements.

## Stage 2: Internal Hydraulic & Divider Topology
* **Connectivity-First Grouping:** Individual perforated panels that separate inlet from outlet are evaluated standalone before grouping non-separating panels across tight bend seams (`<= max(1.5, 1.25 * t)`).
* **Fillet-Aware 4-Wall Contact:** Verifies full-perimeter contact across floor, roof, and side walls including adjacent perimeter fillet faces so partial shrouds fail while heavily filleted dividers pass cleanly.

## Stage 3: Second-Order (`C3D10`) Static & Modal FEA
* **Curved Bore Preservation + Exact Jacobian Guard:** Retains curved midside nodes on cylindrical mounting bores while verifying $\det(J) > 0.05\,\det(J_{\text{lin}})$ at all four 4-point Gauss quadrature locations; only distorted elements are locally straightened while restraint node IDs are captured strictly from original coordinates.
* **Exact 10-Node Gauss-Point Filtering:** Maps every element integration point using all 10 quadratic shape functions $N_0 \dots N_9$ before applying local clamp exclusion zones.
* **Solver & Convergence Integrity:** Writes `*FREQUENCY, SOLVER=SPOOLES` explicitly in Step 2 (preventing solver inheritance from `*STATIC, SOLVER=ITERATIVE CHOLESKY`), requires genuine node growth (`>= 1.05x`) and smaller `clmax`, and forces additional refinement whenever consecutive meshes straddle any pass/fail limit.
