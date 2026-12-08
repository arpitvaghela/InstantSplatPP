"""Visual sanity check for the metric Waymo init (no GPU / no MapAnything needed).

Reprojects the SAVED init point cloud (sparse_012<variant>/0/points3D.ply, global frame)
and the raw LiDAR back into each camera using the GT intrinsics/extrinsics, coloured by
z-depth. A correctly-placed init paints the same structures with the same depth colours as
the LiDAR panel; the pre-fix frame bug floats the cloud into the sky.

Per camera it writes a panel:
    [ RGB | RGB + LiDAR depth | RGB + init(<variant>) depth ]

Example:
    <env>/bin/python visualize_init_geo_waymo.py \
        --scene_dir /scratch/avaghel3/datasets/waymo/processed/validation/005 \
        --frame 000 --variant fu --out_dir /tmp/init_viz
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from plyfile import PlyData

from init_geo_waymo import (OPENCV2DATASET, UNDISTORTED_DIR, load_ego_pose, load_cam2ego,
                            load_intrinsics_raw, centered_K, load_lidar_ego,
                            undistort_frame_centered)

DMIN, DMAX = 2.0, 60.0


def depth_color(z):
    t = np.clip((z - DMIN) / (DMAX - DMIN), 0, 1)
    bgr = cv2.applyColorMap((t * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
    return bgr.reshape(-1, 3)[:, ::-1]  # -> RGB


def overlay(base_rgb, pts_glob, K, w2c, W, H, radius=2):
    img = base_rgb.copy()
    Xc = pts_glob @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    front = z > 0.5
    u = np.round(K[0, 0] * Xc[:, 0] / np.where(front, z, 1) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Xc[:, 1] / np.where(front, z, 1) + K[1, 2]).astype(int)
    inb = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    order = np.argsort(-z[inb])  # far first so near dots draw on top
    cols = depth_color(z[inb][order])
    for x, y, c in zip(u[inb][order], v[inb][order], cols):
        cv2.circle(img, (int(x), int(y)), radius, (int(c[0]), int(c[1]), int(c[2])), -1)
    return img


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(img, text, (12, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--variant", default="fu", choices=["ma", "li", "fu"])
    ap.add_argument("--cam_ids", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()

    scene_dir = Path(args.scene_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ego = load_ego_pose(scene_dir, args.frame)
    lidar = load_lidar_ego(scene_dir, args.frame)
    lidar_glob = None if lidar is None else lidar @ ego[:3, :3].T + ego[:3, 3]

    ply = PlyData.read(str(scene_dir / "instantsplat_work" / args.frame /
                           f"sparse_012{args.variant}" / "0" / "points3D.ply"))["vertex"]
    init_glob = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(np.float64)

    cam_info = undistort_frame_centered(scene_dir, args.frame, args.cam_ids,
                                        scene_dir / UNDISTORTED_DIR)

    for c in args.cam_ids:
        path, W, H, Kc = cam_info[c]
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        w2c = np.linalg.inv(ego @ load_cam2ego(scene_dir, c) @ OPENCV2DATASET)
        panels = [label(rgb, f"cam{c} RGB")]
        if lidar_glob is not None:
            panels.append(label(overlay(rgb, lidar_glob, Kc, w2c, W, H), "+ LiDAR depth (GT)"))
        panels.append(label(overlay(rgb, init_glob, Kc, w2c, W, H), f"+ init depth ({args.variant})"))
        panel = np.concatenate(panels, axis=1)
        panel = cv2.resize(panel, None, fx=args.scale, fy=args.scale)
        dst = out_dir / f"init_overlay_{args.frame}_cam{c}_{args.variant}.jpg"
        cv2.imwrite(str(dst), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        print("wrote", dst)


if __name__ == "__main__":
    main()
