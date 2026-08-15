"""Regression test for fetchPly: verifies the vectorized field-extraction path produces
bit-identical output to the original per-field plydata['vertex']['fieldname'] loop.
Self-contained -- generates its own tiny synthetic PLY fixture, no real Waymo data needed.

Run: python3 test_fetch_ply.py
Exits 0 iff every check passes; non-zero otherwise.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scene.dataset_readers import fetchPly

N_POINTS = 6


def make_fixture_ply(path):
    """Writes a small binary PLY with the exact property layout fetchPly expects
    (x,y,z,nx,ny,nz,red,green,blue), with deterministic distinct-per-field values so a
    misplaced field mapping would show up as a value in the wrong slot. Returns the raw
    structured array used to write the file, so the test can independently know each
    field's values."""
    rng = np.random.default_rng(7)
    float_names = ["x", "y", "z", "nx", "ny", "nz"]
    dtype = [(n, "f4") for n in float_names] + [(n, "u1") for n in ("red", "green", "blue")]
    arr = np.empty(N_POINTS, dtype=dtype)
    for i, n in enumerate(float_names):
        arr[n] = (rng.normal(size=N_POINTS).astype(np.float32) + i)
    for i, n in enumerate(("red", "green", "blue")):
        arr[n] = rng.integers(0, 256, size=N_POINTS).astype(np.uint8) + i
    el = PlyElement.describe(arr, "vertex")
    PlyData([el], text=False).write(str(path))
    return arr


def oracle_fetch(arr):
    """The ORIGINAL per-field extraction algorithm fetchPly used before vectorization,
    kept here only as a correctness oracle for this regression test -- not maintained
    production code. Mirrors scene/dataset_readers.py's pre-change fetchPly body exactly,
    using the fixture's raw structured array in place of plydata['vertex']."""
    positions = np.vstack([arr["x"], arr["y"], arr["z"]]).T
    colors = np.vstack([arr["red"], arr["green"], arr["blue"]]).T / 255.0
    normals = np.vstack([arr["nx"], arr["ny"], arr["nz"]]).T
    return positions, colors, normals


def main():
    with tempfile.TemporaryDirectory() as tmp:
        fixture_path = Path(tmp) / "fixture.ply"
        arr = make_fixture_ply(fixture_path)

        expected_positions, expected_colors, expected_normals = oracle_fetch(arr)

        pcd = fetchPly(str(fixture_path))

        checks = [
            ("points", expected_positions, pcd.points),
            ("colors", expected_colors, pcd.colors),
            ("normals", expected_normals, pcd.normals),
        ]
        all_ok = True
        for name, exp, act in checks:
            ok = np.array_equal(exp, act)
            print(f"{name}: {'PASS' if ok else 'FAIL'} (shape exp={exp.shape} act={act.shape})")
            if not ok:
                all_ok = False

    print("\n=== ALL CHECKS PASSED ===" if all_ok else "\n=== FAILURES PRESENT ===")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
