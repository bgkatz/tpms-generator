"""Diagnostic: run actual gyroid pipeline with all axes, check cross-axis overlap."""
import numpy as np
import sys


def main():
    from tpms.surfaces.registry import get_surface
    from tpms.fitting.patch_fit import build_surface_patches
    from tpms.export.step import write_step

    surface = get_surface("gyroid")
    period = surface.period
    domain = (0.0, period)

    # Test: all axes with dominant-axis filter
    print("=== Test: xyz, with gapfill ===")
    shape = build_surface_patches(
        surface, n_sample=30, n_scan=200,
        offset=0.0, domain=domain, tolerance=0.001,
        axes=('z', 'x', 'y'), max_rects=0, gap_fill=True,
    )
    write_step(shape, "test_xyz.step")
    print("  Wrote test_xyz.step\n")


if __name__ == "__main__":
    main()
