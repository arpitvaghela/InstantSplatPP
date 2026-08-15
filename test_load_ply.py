"""Regression test for GaussianModel.load_ply: verifies the vectorized field-extraction
path in load_ply produces bit-identical output to the original per-property Python loop.
Self-contained -- generates its own tiny synthetic PLY fixture, no real Waymo data needed.

Run: python3 test_load_ply.py
Exits 0 iff every check passes; non-zero otherwise.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scene.gaussian_model import GaussianModel

MAX_SH_DEGREE = 3  # matches production checkpoints (45 f_rest_* properties)
N_POINTS = 6


def make_fixture_ply(path):
    """Writes a small binary PLY with the exact property layout GaussianModel.load_ply
    expects for max_sh_degree=3 (x,y,z,nx,ny,nz,f_dc_0-2,f_rest_0-44,opacity,scale_0-2,
    rot_0-3), with deterministic distinct-per-field values so a reshape/transpose bug
    would show up as a value landing in the wrong slot. Returns the raw structured array
    used to write the file, so the test can independently know each field's values."""
    rng = np.random.default_rng(42)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    n_rest = 3 * (MAX_SH_DEGREE + 1) ** 2 - 3
    names += [f"f_rest_{i}" for i in range(n_rest)]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]

    dtype = [(n, "f4") for n in names]
    arr = np.empty(N_POINTS, dtype=dtype)
    for i, n in enumerate(names):
        arr[n] = rng.normal(size=N_POINTS).astype(np.float32) + i
    el = PlyElement.describe(arr, "vertex")
    PlyData([el], text=False).write(str(path))
    return arr


def oracle_load(arr):
    """The ORIGINAL per-property extraction algorithm load_ply used before vectorization,
    kept here only as a correctness oracle for this regression test -- not maintained
    production code. Mirrors scene/gaussian_model.py's pre-change body exactly."""
    xyz = np.stack((arr["x"], arr["y"], arr["z"]), axis=1)
    opacities = arr["opacity"][..., np.newaxis]

    features_dc = np.zeros((xyz.shape[0], 3, 1))
    features_dc[:, 0, 0] = arr["f_dc_0"]
    features_dc[:, 1, 0] = arr["f_dc_1"]
    features_dc[:, 2, 0] = arr["f_dc_2"]

    extra_f_names = sorted([n for n in arr.dtype.names if n.startswith("f_rest_")],
                            key=lambda x: int(x.split('_')[-1]))
    assert len(extra_f_names) == 3 * (MAX_SH_DEGREE + 1) ** 2 - 3
    features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
    for idx, attr_name in enumerate(extra_f_names):
        features_extra[:, idx] = arr[attr_name]
    features_extra = features_extra.reshape((features_extra.shape[0], 3, (MAX_SH_DEGREE + 1) ** 2 - 1))

    scale_names = sorted([n for n in arr.dtype.names if n.startswith("scale_")],
                          key=lambda x: int(x.split('_')[-1]))
    scales = np.zeros((xyz.shape[0], len(scale_names)))
    for idx, attr_name in enumerate(scale_names):
        scales[:, idx] = arr[attr_name]

    rot_names = sorted([n for n in arr.dtype.names if n.startswith("rot")],
                        key=lambda x: int(x.split('_')[-1]))
    rots = np.zeros((xyz.shape[0], len(rot_names)))
    for idx, attr_name in enumerate(rot_names):
        rots[:, idx] = arr[attr_name]

    return (
        torch.tensor(xyz, dtype=torch.float, device="cuda"),
        torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous(),
        torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous(),
        torch.tensor(opacities, dtype=torch.float, device="cuda"),
        torch.tensor(scales, dtype=torch.float, device="cuda"),
        torch.tensor(rots, dtype=torch.float, device="cuda"),
    )


def main():
    with tempfile.TemporaryDirectory() as tmp:
        fixture_path = Path(tmp) / "fixture.ply"
        arr = make_fixture_ply(fixture_path)

        expected = oracle_load(arr)

        model = GaussianModel(MAX_SH_DEGREE)
        model.load_ply(str(fixture_path))
        actual = (model._xyz, model._features_dc, model._features_rest,
                  model._opacity, model._scaling, model._rotation)

        names = ["xyz", "features_dc", "features_rest", "opacity", "scaling", "rotation"]
        all_ok = True
        for name, exp, act in zip(names, expected, actual):
            ok = torch.equal(exp, act.detach())
            print(f"{name}: {'PASS' if ok else 'FAIL'} (shape exp={tuple(exp.shape)} act={tuple(act.shape)})")
            if not ok:
                all_ok = False

    print("\n=== ALL CHECKS PASSED ===" if all_ok else "\n=== FAILURES PRESENT ===")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
