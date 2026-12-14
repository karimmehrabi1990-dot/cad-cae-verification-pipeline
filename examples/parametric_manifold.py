"""Original parametric CadQuery housing example (320 x 180 x 140 mm aluminum manifold with baffle)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_demo_manifold(out_path: Path) -> None:
    import cadquery as cq

    length, width, height, wall = 320.0, 180.0, 140.0, 4.0
    outer = cq.Workplane("XY").box(length, width, height, centered=(True, True, False))
    cavity = (
        cq.Workplane("XY")
        .workplane(offset=wall)
        .box(length - 2 * wall, width - 2 * wall, height - 2 * wall, centered=(True, True, False))
    )
    shell = outer.cut(cavity)

    # Internal perforated baffle at X = 0
    baffle = (
        cq.Workplane("YZ")
        .workplane(offset=-2.0)
        .center(0.0, 0.5 * height)
        .rect(width - 2 * wall + 1.0, height - 2 * wall + 1.0)
        .extrude(4.0)
    )
    for gy in (-50.0, -25.0, 0.0, 25.0, 50.0):
        for gz in (35.0, 70.0, 105.0):
            hole = cq.Workplane("YZ").workplane(offset=-3.0).center(gy, gz).circle(4.0).extrude(6.0)
            baffle = baffle.cut(hole)
    body = shell.union(baffle)

    # Two cylindrical fluid ports
    for x_off, z_c, ext in ((-0.5 * length - 20.0, 90.0, 24.0), (0.5 * length - 4.0, 50.0, 24.0)):
        boss = cq.Workplane("YZ").workplane(offset=x_off).center(0.0, z_c).circle(16.0).extrude(ext)
        bore = cq.Workplane("YZ").workplane(offset=x_off - 2.0).center(0.0, z_c).circle(10.0).extrude(ext + 8.0)
        body = body.union(boss).cut(bore)

    # Four Z=0 mounting lugs
    for sx in (-130.0, 130.0):
        for sy in (-105.0, 105.0):
            lug = cq.Workplane("XY").center(sx, sy).rect(32.0, 34.0).extrude(10.0)
            bolt = cq.Workplane("XY").center(sx, sy).circle(4.0).extrude(12.0)
            body = body.union(lug).cut(bolt)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(body, str(out_path))
    print(f"Exported original demo manifold STEP to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("build/manifold_demo.step"))
    args = parser.parse_args()
    build_demo_manifold(args.out)
