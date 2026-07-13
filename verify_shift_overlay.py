"""Visual check that shift rendering is metric-consistent: overlay GT 3D boxes on the renders.

GT boxes (NTA-IoU label.pkl `world_corner`, global metric frame) are projected through the SAME
shifted camera used to render -- shift_align.build_shifted_w2c(scene, frame, cam, shift) + the
centered GT intrinsics. If the shift is correct, the projected wireframes land on the rendered
objects for every shift: as the camera moves vehicle-left the scene slides right and the boxes
track it. The `base` (zero) shift additionally overlays exactly on the training view.

Background image, in order of preference:
  * a shift render:   <output_root>/<split>/<scene>/instantsplat_iter<iter>_<combo>/<shift>/<frame>_<cam>.png
  * --on_gt:          the base undistorted RGB (images_undistorted_c/) -- validates the projection
                      before any model is trained (only meaningful for shift `base`).

The label.pkl is co-located in the scene dir (its ego2world matches the scene's ego_pose/; built
by NTAIou/script/prepare_labels.py from the same segment).

Validate the projection BEFORE any training (overlay GT boxes on the base undistorted RGB):
    <env>/bin/python verify_shift_overlay.py \
        --scene_dir /scratch/avaghel3/datasets/waymo/processed/validation/005 \
        --label_pkl /scratch/avaghel3/datasets/waymo/processed/validation/005/label.pkl \
        --frame 000 --cam 0 --shifts base left_3m right_3m --on_gt --out_dir /tmp/shift_overlay

After shift_render_waymo.py has produced renders (boxes should land on the rendered objects):
    <env>/bin/python verify_shift_overlay.py \
        --scene_dir /scratch/avaghel3/datasets/waymo/processed/validation/005 \
        --label_pkl /scratch/avaghel3/datasets/waymo/processed/validation/005/label.pkl \
        --frame 000 --cam 0 --combo 012 --iter 500 --shifts base left_1m left_3m \
        --output_root /scratch/avaghel3/datasets/waymo_output --out_dir /tmp/shift_overlay
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml

import shift_align as SA

# Inlined from init_geo_waymo (kept torch-free / CPU-only, like shift_align -- importing
# init_geo_waymo would pull in torch + os.chdir(ROOT) as import side effects). These MUST stay
# byte-for-byte equivalent to init_geo_waymo's versions so the overlay uses the exact same
# centered-pp intrinsics the renderer was built with.
UNDISTORTED_DIR = "images_undistorted_c"
ANYSPLAT_TARGET = 448  # AnySplat's 448 centre-crop size (must match shift_render_anysplat.TARGET)


def load_intrinsics_raw(scene_dir, cam_id):
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = np.loadtxt(os.path.join(scene_dir, "intrinsics", f"{cam_id}.txt"))
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
    return K, D


def centered_K(K_raw, width, height):
    Kc = K_raw.copy()
    Kc[0, 2] = width / 2.0
    Kc[1, 2] = height / 2.0
    return Kc


def anysplat_crop_K(Kc_native, W, H, target=ANYSPLAT_TARGET):
    """Centered-K after AnySplat's short-side resize -> centre-crop (pixel-unit, target x target).
    Byte-equivalent to shift_render_anysplat.crop_K. AnySplat reconstructs (and now renders) at THIS
    FOV, which is narrower than the native FOV by the aspect ratio -- projecting boxes with the native
    K would mismatch the render (DGGT_ANYSPLAT_ALIGNMENT_PILOT.md §8)."""
    if W > H:
        new_h, new_w = target, int(W * (target / H))
    else:
        new_w, new_h = target, int(H * (target / W))
    sx, sy = new_w / W, new_h / H
    left, top = (new_w - target) // 2, (new_h - target) // 2
    K = Kc_native.copy()
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = Kc_native[0, 2] * sx - left
    K[1, 2] = Kc_native[1, 2] * sy - top
    return K


def undistort_frame_centered(scene_dir, frame_id, cam_ids, out_dir):
    """Undistort with newCameraMatrix = centered-pp GT K into out_dir. Returns {cam:(path,W,H,Kc)}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for cam_id in cam_ids:
        src = Path(scene_dir) / "images" / f"{frame_id}_{cam_id}.jpg"
        dst = out_dir / f"{frame_id}_{cam_id}.jpg"
        K_raw, D = load_intrinsics_raw(scene_dir, cam_id)
        if not dst.exists():
            img = cv2.imread(str(src))
            if img is None:
                raise FileNotFoundError(src)
            h, w = img.shape[:2]
            Kc = centered_K(K_raw, w, h)
            cv2.imwrite(str(dst), cv2.undistort(img, K_raw, D, None, Kc))
        else:
            h, w = cv2.imread(str(dst)).shape[:2]
            Kc = centered_K(K_raw, w, h)
        out[cam_id] = (str(dst), w, h, Kc)
    return out


def cuboid_edges(corners8):
    """12 edges of a cuboid as index pairs, order-independent (works for any 8-corner convention).

    PCA the centered corners to recover the 3 box axes, express each corner in that local frame
    (its coords are ~(+-l/2, +-w/2, +-h/2)), and connect two corners iff their sign pattern differs
    in EXACTLY one axis -- the definition of a cuboid edge. (A nearest-3-neighbour heuristic is
    wrong for elongated boxes: a short-face diagonal can be shorter than the long edge, so it draws
    face diagonals instead of edges.)"""
    c = np.asarray(corners8, float)
    c = c - c.mean(axis=0)
    _, _, Vt = np.linalg.svd(c, full_matrices=False)
    signs = np.sign(c @ Vt.T)  # (8,3) each entry +-1 at a box vertex
    edges = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(signs[i] != signs[j]) == 1:
                edges.append((i, j))
    return edges


def load_shift(shift_config, name):
    with open(shift_config) as f:
        cfg = yaml.safe_load(f)
    for spec in cfg.get("fixed", []):
        if spec["name"] == name:
            return {k: float(spec.get(k, 0.0)) for k in
                    ("forward_m", "left_m", "up_m", "pitch_deg", "yaw_deg", "roll_deg")}
    raise KeyError(f"shift '{name}' not in {shift_config}")


def project(corners_world, w2c, K):
    """(N,8,3) world -> (N,8,2) pixels + (N,8) in-front flag."""
    N = corners_world.shape[0]
    pts = corners_world.reshape(-1, 3)
    Xc = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    front = z > 0.1
    u = K[0, 0] * Xc[:, 0] / np.where(front, z, 1) + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / np.where(front, z, 1) + K[1, 2]
    return np.stack([u, v], axis=1).reshape(N, 8, 2), front.reshape(N, 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--label_pkl", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--combo", default="012")
    ap.add_argument("--iter", type=int, default=500)
    ap.add_argument("--render_subdir", default=None,
                    help="Scene-relative render dir holding {shift}/{frame}_{cam}.png (e.g. anysplat_012, "
                         "dggt_012 for the feed-forward baselines). Default: instantsplat_iter{iter}_{combo}.")
    ap.add_argument("--shifts", nargs="+", default=["base", "left_1m", "left_3m", "right_3m"])
    ap.add_argument("--shift_config", default=str(Path(ROOT) / "shift_configs" / "default.yaml"))
    ap.add_argument("--output_root", default="/scratch/avaghel3/datasets/waymo_output")
    ap.add_argument("--intrinsics", choices=["native_centered", "anysplat_crop"], default="native_centered",
                    help="Projection intrinsic. native_centered: full-FOV centered GT K (InstantSplat/DGGT, "
                         "native-res renders). anysplat_crop: the 448-crop FOV AnySplat renders at (§8).")
    ap.add_argument("--on_gt", action="store_true", help="overlay on base undistorted RGB (no render needed)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    # Render dir + a filename tag that namespaces overlays per method/combo so multiple baselines
    # (or variants) written into one --out_dir don't overwrite each other. Default keeps the legacy
    # InstantSplat layout/behaviour.
    render_subdir = args.render_subdir or f"instantsplat_iter{args.iter}_{args.combo}"
    name_tag = args.render_subdir or f"it{args.iter}_{args.combo}"

    scene_dir = Path(args.scene_dir)
    split = scene_dir.parent.name
    scene_id = scene_dir.name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label = pickle.load(open(args.label_pkl, "rb"))
    fidx = int(args.frame)
    world_corner = np.asarray(label["world_corner"][fidx], dtype=np.float64)  # (N,8,3)

    K_raw, _ = load_intrinsics_raw(scene_dir, args.cam)
    # native size + centered K from the undistorted image
    cam_info = undistort_frame_centered(scene_dir, args.frame, [args.cam], scene_dir / UNDISTORTED_DIR)
    gt_path, W, H, K = cam_info[args.cam]

    for shift_name in args.shifts:
        shift = load_shift(args.shift_config, shift_name)
        w2c = SA.build_shifted_w2c(str(scene_dir), args.frame, args.cam, shift)

        if args.on_gt:
            bg = cv2.imread(gt_path)
        else:
            render = (Path(args.output_root) / split / scene_id /
                      render_subdir / shift_name / f"{args.frame}_{args.cam}.png")
            if not render.exists():
                print(f"[skip] {shift_name}: render not found ({render}); use --on_gt or run the shift-render script")
                continue
            bg = cv2.imread(str(render))
            if bg.shape[1] != W:  # render not at native res: rescale fx,fy AND re-centre cx,cy
                sx, sy = bg.shape[1] / float(W), bg.shape[0] / float(H)
                K_scaled = K_raw.copy()
                K_scaled[0, 0] *= sx
                K_scaled[1, 1] *= sy
                K = centered_K(K_scaled, bg.shape[1], bg.shape[0])
                W, H = bg.shape[1], bg.shape[0]

        img = bg.copy()
        if world_corner.shape[0] > 0:
            corners2d, front = project(world_corner, w2c, K)
            for box2d, fr, box3d in zip(corners2d, front, world_corner):
                if fr.sum() < 4:
                    continue
                for i, j in cuboid_edges(box3d):
                    p, q = box2d[i], box2d[j]
                    if fr[i] and fr[j]:
                        cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 255, 0), 2, cv2.LINE_AA)

        cv2.rectangle(img, (0, 0), (img.shape[1], 46), (0, 0, 0), -1)
        cv2.putText(img, f"{scene_id}/{args.frame} cam{args.cam} shift={shift_name} "
                         f"({'GT img' if args.on_gt else f'render it{args.iter}'})",
                    (12, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        dst = out_dir / f"boxoverlay_{name_tag}_{args.frame}_cam{args.cam}_{shift_name}.jpg"
        cv2.imwrite(str(dst), cv2.resize(img, None, fx=0.5, fy=0.5))
        print("wrote", dst)


if __name__ == "__main__":
    main()
