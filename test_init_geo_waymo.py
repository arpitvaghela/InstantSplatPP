"""Regression test for the metric (GT-pose) Waymo init written by init_geo_waymo.py.

Run init_geo_waymo.py first, then point this at the same scene/frames. It reads the
SAVED COLMAP artifacts (no GPU / no MapAnything needed) and asserts the properties the
StreetGaussians-style init must hold:

  1. POSES are exactly the GT global-frame poses
        images.bin w2c == inv(ego_pose @ cam2ego @ OPENCV2DATASET)      (< 1e-6)
  2. INTRINSICS are the GT centered-pp PINHOLE model
        cameras.bin params == [fx, fy, W/2, H/2] with fx == gt_fx
  3. GEOMETRY is metric and correctly placed
        - li: LiDAR points reproduce the LiDAR cloud (NN ~ 0, it *is* the LiDAR)
        - ma/fu: MapAnything points register to LiDAR (median NN < NN_TOL_M).
          This is the check that catches the frame-mismatch bug (buggy placement
          floats the cloud several metres off -> median NN ~ 8 m).
  4. fu = li + (ma outside LiDAR voxels): fu strictly dedups ma (0 < dropped).

Example:
    LD_LIBRARY_PATH=<env>/lib:$LD_LIBRARY_PATH <env>/bin/python test_init_geo_waymo.py \
        --scene_dir /scratch/avaghel3/datasets/waymo/processed/validation/005 \
        --frames 000 100

Exits 0 iff every check passes for every (frame, variant); non-zero otherwise.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, qvec2rotmat
from plyfile import PlyData

from init_geo_waymo import (OPENCV2DATASET, load_ego_pose, load_cam2ego,
                            load_intrinsics_raw, centered_K, load_lidar_ego)

POSE_TOL = 1e-6      # quaternion round-trip tolerance on w2c
K_TOL = 1e-3         # focal / principal-point tolerance (px)
NN_TOL_M = 1.5       # median nearest-neighbour of MA points to LiDAR (metric placement)
NN_SAMPLE = 30000


def _load_sparse(sp):
    imgs = read_extrinsics_binary(str(sp / "images.bin"))
    cams = read_intrinsics_binary(str(sp / "cameras.bin"))
    ply = PlyData.read(str(sp / "points3D.ply"))["vertex"]
    pts = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(np.float64)
    return imgs, cams, pts


def check_variant(scene_dir, frame, variant, lidar_tree, lidar_glob, ego, rng):
    sp = scene_dir / "instantsplat_work" / frame / f"sparse_012{variant}" / "0"
    if not (sp / "images.bin").exists():
        return [f"[{variant}] MISSING {sp}"], False

    fails = []
    imgs, cams, pts = _load_sparse(sp)

    # 1. poses exactly GT
    max_pose_err = 0.0
    for img in imgs.values():
        cam_id = int(Path(img.name).stem.split("_")[-1])
        w2c = np.eye(4)
        w2c[:3, :3] = qvec2rotmat(img.qvec)
        w2c[:3, 3] = img.tvec
        w2c_gt = np.linalg.inv(ego @ load_cam2ego(scene_dir, cam_id) @ OPENCV2DATASET)
        max_pose_err = max(max_pose_err, np.abs(w2c - w2c_gt).max())
    if max_pose_err > POSE_TOL:
        fails.append(f"[{variant}] pose_err {max_pose_err:.2e} > {POSE_TOL:.0e}")

    # 2. intrinsics = GT centered pp (match each camera to its Waymo cam id via the image name)
    max_k_err = 0.0
    cam_by_id = {int(Path(img.name).stem.split("_")[-1]): cams[img.camera_id] for img in imgs.values()}
    for cam_id, cam in cam_by_id.items():
        K_raw, _ = load_intrinsics_raw(scene_dir, cam_id)
        W, H = cam.width, cam.height
        Kc = centered_K(K_raw, W, H)
        fx, fy, cx, cy = cam.params[:4]
        exp = [Kc[0, 0], Kc[1, 1], W / 2.0, H / 2.0]
        max_k_err = max(max_k_err, max(abs(a - b) for a, b in zip([fx, fy, cx, cy], exp)))
    if max_k_err > K_TOL:
        fails.append(f"[{variant}] K err {max_k_err:.3f}px > {K_TOL}")

    # 3. geometry metric + placed
    nn_med = None
    if variant in ("ma", "fu"):
        d_ego = np.linalg.norm(pts - ego[:3, 3], axis=1)
        near = pts[d_ego < 60.0]
        if len(near) > NN_SAMPLE:
            near = near[rng.choice(len(near), NN_SAMPLE, replace=False)]
        nn, _ = lidar_tree.query(near, k=1)
        nn_med = float(np.median(nn))
        if nn_med > NN_TOL_M:
            fails.append(f"[{variant}] MA-vs-LiDAR median NN {nn_med:.2f} m > {NN_TOL_M} m "
                         "(placement/frame bug?)")
    elif variant == "li":
        # li IS the lidar cloud (visible subset) -> must sit essentially on it
        sample = pts if len(pts) <= NN_SAMPLE else pts[rng.choice(len(pts), NN_SAMPLE, replace=False)]
        nn, _ = lidar_tree.query(sample, k=1)
        nn_med = float(np.median(nn))
        if nn_med > 0.05:
            fails.append(f"[{variant}] LiDAR points not on LiDAR cloud (median NN {nn_med:.3f} m)")

    detail = f"N={len(pts):>7} pose_err={max_pose_err:.1e} K_err={max_k_err:.2e}"
    if nn_med is not None:
        detail += f" NN={nn_med:.2f}m"
    return fails, detail, len(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["ma", "li", "fu"])
    args = ap.parse_args()

    scene_dir = Path(args.scene_dir)
    rng = np.random.default_rng(0)
    all_ok = True

    for frame in args.frames:
        ego = load_ego_pose(scene_dir, frame)
        lidar = load_lidar_ego(scene_dir, frame)
        if lidar is None:
            print(f"frame {frame}: NO LIDAR -> cannot validate placement"); all_ok = False; continue
        lidar_glob = lidar @ ego[:3, :3].T + ego[:3, 3]
        tree = cKDTree(lidar_glob)

        counts = {}
        for variant in args.variants:
            res = check_variant(scene_dir, frame, variant, tree, lidar_glob, ego, rng)
            if len(res) == 2:  # missing
                fails, _ = res
                print(f"frame {frame} {fails[0]}"); all_ok = False; continue
            fails, detail, n = res
            counts[variant] = n
            status = "PASS" if not fails else "FAIL"
            if fails:
                all_ok = False
            print(f"frame {frame} [{variant}] {status}  {detail}")
            for f in fails:
                print(f"    - {f}")

        # 4. fu dedups ma
        if {"li", "ma", "fu"} <= counts.keys():
            dropped = counts["li"] + counts["ma"] - counts["fu"]
            if dropped <= 0:
                print(f"frame {frame} [fu] FAIL  fu did not dedup ma "
                      f"(li={counts['li']} ma={counts['ma']} fu={counts['fu']}, dropped={dropped})")
                all_ok = False
            else:
                print(f"frame {frame} [fu] dedup OK  dropped {dropped} ma pts inside LiDAR voxels")

    print("\n=== ALL CHECKS PASSED ===" if all_ok else "\n=== FAILURES PRESENT ===")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
