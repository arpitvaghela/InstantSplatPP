"""
Batched METRIC geometry initialization for processed Waymo scenes (StreetGaussians-style).

Unlike the original init_geo_waymo.py (which let MapAnything invent an arbitrary, non-metric
world frame and required post-hoc alignment for camera-shift rendering), this version anchors
every (frame, combo) reconstruction to GROUND-TRUTH metric poses:

  * POSES are the GT Waymo poses in the GLOBAL world frame:
        w2c = inv(ego_pose @ cam2ego @ OPENCV2DATASET)
    written verbatim into sparse_*/{0,1}. Nothing pose-related is estimated. Training must run
    WITHOUT --optim_pose so shift rendering stays exactly metric (shift = cam2ego[1,3] += d).

  * INTRINSICS are the GT calibration. Images are undistorted with a CENTERED principal point
    (newCameraMatrix = [fx, fy, W/2, H/2] -- GT cx/cy are up to ~30 px off-center and the
    FoV-based renderer assumes a centered pp) into `images_undistorted_c/`. cameras.bin/txt
    carry [fx, fy, W/2, H/2], which is now the TRUE model of those images.

  * POINTS come in three variants per combo, written to sparse_{combo}{variant}/0 for the
    scene-005 pilot A/B (a --plain single-variant mode drops the suffix for the fleet run):
      - "ma": MapAnything conditioned on GT poses + intrinsics (+ metric flag). The model
        contributes GEOMETRY ONLY -- its echoed poses/focals are discarded in favor of GT.
        Because MapAnything re-centers its world frame on view 0 (discarding the absolute
        input pose), points are taken PER VIEW in the camera frame (`pts3d_cam`, metric) and
        lifted to ego by the GT extrinsics `cam2ego @ OPENCV2DATASET`, then ego->global by
        ego_pose. (Placing the world-frame `pts3d` with ego_pose instead misregisters the
        cloud by several metres -- see masked_ma_points_ego.)
      - "li": raw LiDAR (lidar/{frame}.bin, ego-frame metric points) colored by projection
        into the combo cameras -- the pure StreetGaussians init.
      - "fu": li + the ma points falling OUTSIDE LiDAR-occupied 0.5 m voxels (dense fill for
        far field / above LiDAR reach).
    Every variant dir also gets confidence.npy / confidence_dsp.npy (train.py loads
    confidence_dsp.npy unconditionally; LiDAR points get a constant high confidence).

Run inside the dedicated InstantSplat conda env, e.g.:

    module load cuda-12.1.1-gcc-12.1.0 gcc-11.2.0-gcc-11.2.0 mamba/latest
    source activate /data/yyang305/avaghel3/driving_recon/envs/instantsplat
    python init_geo_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/validation \
        --scene_ids 005
"""
import contextlib
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from plyfile import PlyData, PlyElement
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

from utils.sfm_utils import compute_co_vis_masks, save_extrinsic, save_intrinsics

DEFAULT_MAPANYTHING_CKPT = "facebook/map-anything"

# Carries a direction vector from OpenCV camera-local axes (x-right, y-down, z-forward) into
# Waymo FLU camera-local axes (x-forward, y-left, z-up); right-multiplying a FLU cam2ego by this
# yields an OpenCV-convention cam2ego (same convention as StreetGaussians' `opencv2camera`).
OPENCV2DATASET = np.array([
    [0.0, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])

VARIANTS = ("ma", "li", "fu")
LIDAR_CONFIDENCE = 10.0   # sigmoid(10) ~= 1 -> minimum per-point lr modifier (trusted points)
LIDAR_VOXEL_M = 0.5       # "fu": drop ma points inside LiDAR-occupied voxels of this size
UNDISTORTED_DIR = "images_undistorted_c"  # centered-pp undistortion (NOT the old images_undistorted)


@contextlib.contextmanager
def suppress_output():
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


def parse_index_list(s):
    return sorted(set(int(x) for x in s.split(",") if x.strip() != ""))


def discover_frame_ids(scene_dir, cam_ids):
    images_dir = Path(scene_dir) / "images"
    frame_ids = None
    for cam_id in cam_ids:
        found = {p.stem.split("_")[0] for p in images_dir.glob(f"*_{cam_id}.jpg")}
        frame_ids = found if frame_ids is None else (frame_ids & found)
    return sorted(frame_ids)


def discover_scene_ids(data_root):
    return sorted(p.name for p in Path(data_root).iterdir() if p.is_dir() and (p / "images").is_dir())


# ---------------------------------------------------------------------------
# GT loaders (Waymo processed-scene layout)
# ---------------------------------------------------------------------------

def load_ego_pose(scene_dir, frame_id):
    return np.loadtxt(os.path.join(scene_dir, "ego_pose", f"{frame_id}.txt")).reshape(4, 4)


def load_cam2ego(scene_dir, cam_id):
    """cam -> ego (4x4, FLU camera-local axes)."""
    return np.loadtxt(os.path.join(scene_dir, "extrinsics", f"{cam_id}.txt")).reshape(4, 4)


def load_intrinsics_raw(scene_dir, cam_id):
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = np.loadtxt(os.path.join(scene_dir, "intrinsics", f"{cam_id}.txt"))
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
    return K, D


def centered_K(K_raw, width, height):
    """GT focal lengths with the principal point moved to the image center (the pinhole model
    the FoV-based renderer actually implements)."""
    Kc = K_raw.copy()
    Kc[0, 2] = width / 2.0
    Kc[1, 2] = height / 2.0
    return Kc


def gt_w2c_global(scene_dir, frame_id, cam_id):
    """GT world->cam (OpenCV convention) in the metric Waymo GLOBAL frame."""
    c2w = load_ego_pose(scene_dir, frame_id) @ load_cam2ego(scene_dir, cam_id) @ OPENCV2DATASET
    return np.linalg.inv(c2w)


# ---------------------------------------------------------------------------
# Undistortion (centered principal point) + LiDAR
# ---------------------------------------------------------------------------

def undistort_frame_centered(scene_dir, frame_id, cam_ids, out_dir):
    """Undistort this frame's images with newCameraMatrix = centered-pp GT K into out_dir.
    Returns {cam_id: (path, W, H, Kc)}."""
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


def load_lidar_ego(scene_dir, frame_id):
    """(M,3) metric ego-frame LiDAR points from lidar/{frame}.bin (float32 rows:
    origins 3, points 3, flows 3, flow_class 1, ground_labels 1, intensities 1,
    elongations 1, laser_ids 1 -- 14 total, matching waymo_sourceloader.py).
    Returns None if the file is absent."""
    path = os.path.join(scene_dir, "lidar", f"{frame_id}.bin")
    if not os.path.exists(path):
        return None
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % 14 != 0:
        return None
    return raw.reshape(-1, 14)[:, 3:6].astype(np.float64)


def project_lidar_to_cams(pts_ego, cam_ids, cam_info, cam2ego_by_cam):
    """Per-camera visibility + sampled color for ego-frame LiDAR points.
    Returns vis (M, S) bool and rgb (M, S, 3) uint8, ordered like cam_ids."""
    M = pts_ego.shape[0]
    S = len(cam_ids)
    vis = np.zeros((M, S), dtype=bool)
    rgb = np.zeros((M, S, 3), dtype=np.uint8)
    pts_h = np.concatenate([pts_ego, np.ones((M, 1))], axis=1)
    for s, cam_id in enumerate(cam_ids):
        path, W, H, Kc = cam_info[cam_id]
        w2c = np.linalg.inv(cam2ego_by_cam[cam_id] @ OPENCV2DATASET)
        Xc = (w2c @ pts_h.T).T[:, :3]
        z = Xc[:, 2]
        front = z > 0.5
        u = np.round(Kc[0, 0] * Xc[:, 0] / np.where(front, z, 1.0) + Kc[0, 2]).astype(np.int64)
        v = np.round(Kc[1, 1] * Xc[:, 1] / np.where(front, z, 1.0) + Kc[1, 2]).astype(np.int64)
        inb = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if inb.sum() == 0:
            continue
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        vis[:, s] = inb
        rgb[inb, s] = img[v[inb], u[inb]]
    return vis, rgb


# ---------------------------------------------------------------------------
# Combos
# ---------------------------------------------------------------------------

def leave_one_out_combos(cam_ids):
    """Full set + every (n-1)-sized subset, e.g. [0,1,2] -> [(0,1,2), (0,1), (0,2), (1,2)]."""
    combos = [tuple(cam_ids)]
    for excluded in cam_ids:
        combos.append(tuple(c for c in cam_ids if c != excluded))
    return combos


def combo_tag(combo):
    return "".join(str(c) for c in combo)


# ---------------------------------------------------------------------------
# Dataset: one item per (scene, frame) -- undistortion, GT, LiDAR, MapAnything views
# ---------------------------------------------------------------------------

class WaymoInitGeoDataset(Dataset):
    """Returns None on any per-frame failure so collate can drop just that frame."""

    def __init__(self, jobs, cam_ids, console):
        self.jobs = jobs
        self.cam_ids = cam_ids
        self.console = console

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, idx):
        scene_id, scene_dir, frame_id = self.jobs[idx]
        work_dir = Path(scene_dir) / "instantsplat_work" / frame_id
        undist_dir = Path(scene_dir) / UNDISTORTED_DIR
        try:
            with suppress_output():
                work_dir.mkdir(parents=True, exist_ok=True)
                cam_info = undistort_frame_centered(scene_dir, frame_id, self.cam_ids, undist_dir)

                # (re)point the COLMAP-convention images symlink at the centered-pp folder
                symlink = work_dir / "images"
                target = os.path.relpath(undist_dir, work_dir)
                if symlink.is_symlink():
                    if os.readlink(symlink) != target:
                        symlink.unlink()
                        os.symlink(target, symlink)
                elif not symlink.exists():
                    os.symlink(target, symlink)

                ego_pose = load_ego_pose(scene_dir, frame_id)
                cam2ego_by_cam = {c: load_cam2ego(scene_dir, c) for c in self.cam_ids}

                # MapAnything views conditioned in the per-frame EGO frame (metric, small coords)
                from mapanything.utils.image import preprocess_inputs
                raw_views = []
                for cam_id in self.cam_ids:
                    path, W, H, Kc = cam_info[cam_id]
                    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
                    c2w_ego_cv = (cam2ego_by_cam[cam_id] @ OPENCV2DATASET).astype(np.float32)
                    raw_views.append({
                        "img": img,
                        "intrinsics": Kc.astype(np.float32),
                        "camera_poses": c2w_ego_cv,
                    })
                views = preprocess_inputs(raw_views)

                pts_lidar = load_lidar_ego(scene_dir, frame_id)
                if pts_lidar is not None:
                    lidar_vis, lidar_rgb = project_lidar_to_cams(
                        pts_lidar, self.cam_ids, cam_info, cam2ego_by_cam)
                else:
                    lidar_vis = lidar_rgb = None

                _, W0, H0, _ = cam_info[self.cam_ids[0]]
                gt = {
                    "ego_pose": ego_pose,
                    "cam2ego": cam2ego_by_cam,
                    "K": {c: cam_info[c][3] for c in self.cam_ids},
                    "native_wh": (W0, H0),
                }
        except Exception as e:
            self.console.log(f"[red]dataset item FAILED[/red] scene {scene_id} frame {frame_id}: {e}")
            return None
        return {
            "scene_id": scene_id, "frame_id": frame_id, "work_dir": work_dir,
            "views": views, "gt": gt,
            "lidar_pts": pts_lidar, "lidar_vis": lidar_vis, "lidar_rgb": lidar_rgb,
        }


def collate_frames(batch):
    return [item for item in batch if item is not None]


# ---------------------------------------------------------------------------
# Batched conditioned inference
# ---------------------------------------------------------------------------

def run_batch_inference(model, batch, device):
    """One GT-conditioned MapAnything forward pass over cam_ids for every frame in `batch`."""
    from init_geo import ModelOutputAdapter

    num_views = len(batch[0]["views"])
    batched_views = []
    for j in range(num_views):
        stacked = dict(batch[0]["views"][j])
        for key in ("img", "intrinsics", "camera_poses"):
            stacked[key] = torch.cat([item["views"][j][key] for item in batch], dim=0).to(device)
        batched_views.append(stacked)

    with suppress_output(), torch.no_grad():
        preds = model.infer(
            batched_views, memory_efficient_inference=False, use_amp=True, amp_dtype="bf16",
            apply_mask=True, mask_edges=True, apply_confidence_mask=False, confidence_percentile=10,
        )

    results = []
    for b in range(len(batch)):
        single_preds = [
            {k: (v[b:b + 1] if torch.is_tensor(v) else v) for k, v in view_pred.items()}
            for view_pred in preds
        ]
        results.append(ModelOutputAdapter.mapanything_adapter(single_preds, None))
    return results


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def store_ply_fast(path, xyz, rgb):
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    elements = np.empty(xyz.shape[0], dtype=dtype)
    elements['x'], elements['y'], elements['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    elements['nx'] = elements['ny'] = elements['nz'] = 0.0
    elements['red'], elements['green'], elements['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    PlyData([PlyElement.describe(elements, 'vertex')]).write(path)


def write_points_dir(sparse0_path, pts, rgb_uint8, confs, note):
    """points3D.ply + the confidence files train.py's per-point optimizer expects."""
    confs = np.asarray(confs, dtype=np.float32).reshape(-1, 1)
    np.save(sparse0_path / 'confidence.npy', confs)
    np.save(sparse0_path / 'confidence_dsp.npy', confs)
    store_ply_fast(sparse0_path / 'points3D.ply', pts.astype(np.float32), rgb_uint8)
    with open(sparse0_path.parent / 'pts_num.txt', 'a') as f:
        f.write(f"{note}: {pts.shape[0]} points\n")


def save_intrinsics_gt(sparse_path, K_list, width, height, save_focals):
    """GT per-camera PINHOLE at native resolution with centered pp: params [fx, fy, W/2, H/2].
    (Reuses save_intrinsics with scale factor 1; fx == fy in the Waymo calibration.)"""
    focals = np.array([K[0, 0] for K in K_list], dtype=np.float64)
    save_intrinsics(sparse_path, focals, (width, height), (1, height, width, 3), save_focals=save_focals)


def masked_ma_points_ego(result, combo, recon_pos, overlapping_masks, cam2ego_by_cam):
    """Co-visibility-masked MapAnything points of one combo, mapped into the metric EGO
    frame via GT poses.

    MapAnything re-centers its world frame on view 0 and discards the absolute input
    pose, so its world-frame `pts3d` cannot be placed with the ego pose (that was the
    ~8.6 m misregistration bug). Instead we take each view's CAMERA-frame points
    (`pts3d_cam`, metric, OpenCV axes) and lift them to ego with the GT extrinsics
    `cam2ego @ OPENCV2DATASET` -- i.e. MapAnything supplies geometry only, GT supplies
    placement (mirrors how the GT poses, not the echoed ones, are written to COLMAP)."""
    if "pts3d_cam" not in result:
        raise KeyError("adapter output missing 'pts3d_cam' (needed for GT placement)")
    pts3d_cam = result["pts3d_cam"][recon_pos]   # (n, H, W, 3), OpenCV camera frame, metric
    imgs = result["imgs"][recon_pos]
    confs = result["confs"][recon_pos]
    n = len(recon_pos)
    masks = overlapping_masks.reshape(n, -1)
    pts_l, col_l, conf_l = [], [], []
    for k, cam in enumerate(combo):
        m = masks[k]
        pc = pts3d_cam[k].reshape(-1, 3)[m]
        c2e = cam2ego_by_cam[cam] @ OPENCV2DATASET
        pts_l.append(pc @ c2e[:3, :3].T + c2e[:3, 3])
        col_l.append(imgs[k].reshape(-1, 3)[m])
        conf_l.append(confs[k].reshape(-1)[m])
    pts = np.concatenate(pts_l).astype(np.float64)
    col = (np.concatenate(col_l) * 255.0).clip(0, 255).astype(np.uint8)
    conf = np.concatenate(conf_l).astype(np.float32)
    return pts, col, conf


def ego_to_global(pts_ego, ego_pose):
    return pts_ego @ ego_pose[:3, :3].T + ego_pose[:3, 3]


def write_combo_output(result, gt, lidar, work_dir, cam_ids, combo, variants, plain, image_suffix=".jpg"):
    """Write sparse_{combo}{variant}/{0,1} for one frame+combo: GT poses/intrinsics everywhere,
    per-variant point clouds (ma / li / fu)."""
    tag = combo_tag(combo)
    frame_id = Path(work_dir).name
    pos_of = {cam: i for i, cam in enumerate(cam_ids)}
    recon_pos = [pos_of[c] for c in combo]
    target_only = [c for c in cam_ids if c not in combo]

    ego_pose = gt["ego_pose"]
    W, H = gt["native_wh"]
    image_files = {c: str(work_dir / "images" / f"{frame_id}_{c}.jpg") for c in cam_ids}
    w2c_by_cam = {c: np.linalg.inv(ego_pose @ gt["cam2ego"][c] @ OPENCV2DATASET) for c in cam_ids}

    # --- MapAnything combo re-filtering (co-visibility in the EGO frame, model resolution) ---
    confs_recon = result["confs"][recon_pos]
    sorted_conf_indices = np.argsort(confs_recon.mean(axis=(1, 2)))[::-1]
    depth_thre = 0.01
    with suppress_output():
        overlapping_masks = compute_co_vis_masks(
            sorted_conf_indices, result["depthmaps"][recon_pos], result["pts3d"][recon_pos],
            result["intrinsics"][recon_pos], result["extrinsics_w2c"][recon_pos],
            result["imgs"][recon_pos].shape, depth_threshold=depth_thre,
        )
        overlapping_masks = ~overlapping_masks
    ma_pts_ego, ma_rgb, ma_conf = masked_ma_points_ego(
        result, combo, recon_pos, overlapping_masks, gt["cam2ego"])

    # --- LiDAR points visible from this combo's cameras (first visible cam wins the color) ---
    li_pts_ego = li_rgb = None
    if lidar["pts"] is not None:
        vis = lidar["vis"][:, recon_pos]
        sel = vis.any(axis=1)
        if sel.sum() > 0:
            first = np.argmax(vis[sel], axis=1)          # index WITHIN the combo subset
            cols = np.asarray(recon_pos)[first]          # -> column in the full cam_ids-ordered rgb
            li_pts_ego = lidar["pts"][sel]
            li_rgb = lidar["rgb"][sel][np.arange(first.size), cols]

    for variant in variants:
        suffix = "" if plain else variant
        save_path = work_dir / f"sparse_{tag}{suffix}"
        sparse_0 = save_path / "0"
        sparse_1 = save_path / "1"
        sparse_0.mkdir(parents=True, exist_ok=True)
        sparse_1.mkdir(parents=True, exist_ok=True)

        with suppress_output():
            save_extrinsic(sparse_0, [w2c_by_cam[c] for c in combo],
                           [image_files[c] for c in combo], image_suffix)
            save_intrinsics_gt(sparse_0, [gt["K"][c] for c in combo], W, H, save_focals=True)
            if target_only:
                save_extrinsic(sparse_1, [w2c_by_cam[c] for c in target_only],
                               [image_files[c] for c in target_only], image_suffix)
                save_intrinsics_gt(sparse_1, [gt["K"][c] for c in target_only], W, H, save_focals=False)

        if variant == "ma":
            pts, rgb, conf = ma_pts_ego, ma_rgb, ma_conf
        elif variant == "li":
            if li_pts_ego is None:
                raise RuntimeError(f"no LiDAR for frame {frame_id} (variant li)")
            pts, rgb = li_pts_ego, li_rgb
            conf = np.full(pts.shape[0], LIDAR_CONFIDENCE, dtype=np.float32)
        elif variant == "fu":
            if li_pts_ego is None:
                raise RuntimeError(f"no LiDAR for frame {frame_id} (variant fu)")
            keep = ~voxel_occupied(ma_pts_ego, li_pts_ego, LIDAR_VOXEL_M)
            pts = np.concatenate([li_pts_ego, ma_pts_ego[keep]])
            rgb = np.concatenate([li_rgb, ma_rgb[keep]])
            conf = np.concatenate([np.full(li_pts_ego.shape[0], LIDAR_CONFIDENCE, dtype=np.float32),
                                   ma_conf[keep]])
        else:
            raise ValueError(f"unknown variant {variant}")

        write_points_dir(sparse_0, ego_to_global(pts, ego_pose), rgb, conf,
                         note=f"{variant} frame {frame_id} combo {tag}")


def voxel_occupied(query_pts, ref_pts, voxel_m, half_extent_m=256.0):
    """Boolean mask: which query points (ego frame) fall into voxels occupied by ref points.
    Points outside +-half_extent_m are reported unoccupied (LiDAR never reaches there)."""
    def keys(pts, in_range):
        n = int(2 * half_extent_m / voxel_m)  # cells per axis
        v = np.floor(pts[in_range] / voxel_m).astype(np.int64) + n // 2
        return (v[:, 0] * n + v[:, 1]) * n + v[:, 2]

    lim = half_extent_m - voxel_m
    q_in = np.all(np.abs(query_pts) < lim, axis=1)
    r_in = np.all(np.abs(ref_pts) < lim, axis=1)
    out = np.zeros(query_pts.shape[0], dtype=bool)
    if q_in.any() and r_in.any():
        out[q_in] = np.isin(keys(query_pts, q_in), np.unique(keys(ref_pts, r_in)))
    return out


# ---------------------------------------------------------------------------
# Timing (unchanged from the original pipeline)
# ---------------------------------------------------------------------------

class TimingLog:
    FIELDS = ["timestamp", "event", "batch_idx", "scene_id", "frame_id", "frames_in_batch", "duration_s", "queue_wait_s"]

    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDS)
        self.writer.writeheader()
        self.totals = {}

    def log(self, event, duration_s, **fields):
        row = {"timestamp": round(time.time(), 3), "event": event, "duration_s": round(duration_s, 4)}
        row.update(fields)
        self.writer.writerow(row)
        self.file.flush()
        n, total = self.totals.get(event, (0, 0.0))
        self.totals[event] = (n + 1, total + duration_s)

    def summary_lines(self):
        return [f"{event}: n={n} total={total:.1f}s avg={1000 * total / n:.1f}ms"
                for event, (n, total) in self.totals.items()]

    def close(self):
        self.file.close()


class NullTimingLog:
    def log(self, event, duration_s, **fields):
        pass

    def summary_lines(self):
        return []

    def close(self):
        pass


def write_frame_combos(result, gt, lidar, work_dir_str, cam_ids, combos, variants, plain):
    """Writer worker: all combos x variants for one frame."""
    start = time.perf_counter()
    work_dir = Path(work_dir_str)
    for combo in combos:
        write_combo_output(result, gt, lidar, work_dir, cam_ids, combo, variants, plain)
    return time.perf_counter() - start


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Metric (GT-pose) MapAnything/LiDAR init_geo for processed Waymo scenes.")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Path to a split dir containing scene subfolders, e.g. .../waymo/processed/validation")
    parser.add_argument("--scene_ids", type=str, nargs="+", default=None)
    parser.add_argument("--cam_ids", type=parse_index_list, default="0,1,2")
    parser.add_argument("--variants", type=str, nargs="+", default=["ma"], choices=list(VARIANTS),
                        help="Point-init variants to write (pilot A/B). Dirs are sparse_{combo}{variant}.")
    parser.add_argument("--plain", action="store_true",
                        help="Write the single requested variant WITHOUT a dir suffix (fleet mode, "
                             "e.g. --variants fu --plain -> sparse_012)")
    parser.add_argument("--ckpt_path", type=str, default=DEFAULT_MAPANYTHING_CKPT)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=8, help="Frames per MapAnything forward pass")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--writer_workers", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--log_file", type=str, default=None)
    parser.add_argument("--frame_ids", type=str, nargs="+", default=None)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()

    if args.plain and len(args.variants) != 1:
        parser.error("--plain requires exactly one --variants entry")

    console = Console()
    scene_ids = args.scene_ids if args.scene_ids is not None else discover_scene_ids(args.data_root)

    jobs = []
    for scene_id in scene_ids:
        scene_dir = os.path.join(args.data_root, scene_id)
        if args.frame_ids is not None:
            frame_ids = args.frame_ids
        else:
            all_frame_ids = discover_frame_ids(scene_dir, args.cam_ids)
            start = args.start if args.start is not None else 0
            end = args.end if args.end is not None else len(all_frame_ids)
            frame_ids = all_frame_ids[start:end:args.step]
        for frame_id in frame_ids:
            jobs.append((scene_id, scene_dir, frame_id))

    combos = leave_one_out_combos(args.cam_ids)

    if args.debug:
        log_path = args.log_file or os.path.join(args.data_root, "init_geo_waymo_timing.csv")
        timing = TimingLog(log_path)
        console.log(f"[debug] Logging per-stage timing to {log_path}")
    else:
        timing = NullTimingLog()

    console.log(f"Loading MapAnything model on {args.device}...")
    with suppress_output():
        import init_geo
        model = init_geo.load_one_model("mapanything", args.ckpt_path, args.device)

    dataset = WaymoInitGeoDataset(jobs, args.cam_ids, console)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_frames,
    )

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        console=console,
    )

    max_pending = args.writer_workers * 2

    with progress, ProcessPoolExecutor(max_workers=args.writer_workers) as writer_pool:
        task = progress.add_task("init_geo (metric)", total=len(jobs))
        completed = 0
        pending = []
        batch_idx = 0

        def drain_one():
            nonlocal completed
            future, submit_time, scene_id, frame_id, b_idx = pending.pop(0)
            queue_wait_s = time.perf_counter() - submit_time
            try:
                write_s = future.result()
            except Exception as e:
                console.log(f"[red]write FAILED[/red] scene {scene_id} frame {frame_id}: {e}")
                write_s = 0.0
            timing.log("write", write_s, batch_idx=b_idx, scene_id=scene_id, frame_id=frame_id,
                       queue_wait_s=round(queue_wait_s, 4))
            completed += 1
            progress.update(task, completed=completed)

        data_iter = iter(loader)
        while True:
            t0 = time.perf_counter()
            try:
                batch = next(data_iter)
            except StopIteration:
                break
            timing.log("data_wait", time.perf_counter() - t0, batch_idx=batch_idx, frames_in_batch=len(batch))

            if not batch:
                batch_idx += 1
                continue
            desc = f"init_geo (scene {batch[-1]['scene_id']} frame {batch[-1]['frame_id']})"
            progress.update(task, description=desc)

            t0 = time.perf_counter()
            try:
                results = run_batch_inference(model, batch, args.device)
            except Exception as e:
                console.log(f"[red]init_geo FAILED[/red] batch of {len(batch)} frames: {e}")
                timing.log("inference_failed", time.perf_counter() - t0, batch_idx=batch_idx, frames_in_batch=len(batch))
                completed += len(batch)
                progress.update(task, completed=completed)
                batch_idx += 1
                continue
            timing.log("inference", time.perf_counter() - t0, batch_idx=batch_idx, frames_in_batch=len(batch))

            for item, result in zip(batch, results):
                lidar = {"pts": item["lidar_pts"], "vis": item["lidar_vis"], "rgb": item["lidar_rgb"]}
                future = writer_pool.submit(
                    write_frame_combos, result, item["gt"], lidar, str(item["work_dir"]),
                    args.cam_ids, combos, args.variants, args.plain,
                )
                pending.append((future, time.perf_counter(), item["scene_id"], item["frame_id"], batch_idx))
                if len(pending) >= max_pending:
                    drain_one()
            batch_idx += 1

        while pending:
            drain_one()

    timing.close()
    if args.debug:
        console.log(f"Timing summary ({log_path}):")
        for line in timing.summary_lines():
            console.log(f"  {line}")


if __name__ == "__main__":
    main()
