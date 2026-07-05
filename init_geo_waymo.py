"""
Batched init_geo (MapAnything) geometry initialization for processed Waymo scenes.

For each frame_id in a scene, undistorts the fixed `cam_ids` camera views (default
front / front-left / front-right), runs ONE MapAnything forward pass over all of them,
and derives COLMAP-format geometry (poses + point cloud) for every "recon" camera
combo: the full `cam_ids` set plus every leave-one-out subset. Since MapAnything
already infers poses/points for every camera in `cam_ids` in that single pass, no
extra model calls are needed per combo -- each combo just re-filters the same shared
result (confidence-based downsampling, co-visibility masks) via `_finish_init_geo`,
matching what `process_waymo.py`'s Phase 1 already does for a single recon/target pair.

Loads the Waymo frames through a torch Dataset + DataLoader so undistortion and
image loading (CPU-bound) happen in parallel worker processes, while the model
(loaded once) stays busy running batched inference in the main process. Progress
is reported with a rich progress bar.

Undistorted images are written once per (scene, frame, cam) into a shared,
scene-level `images_undistorted/` folder (not duplicated per frame or per combo).
Each frame's `instantsplat_work/<frame_id>/` directory gets a relative symlink
`images -> ../../images_undistorted` so the COLMAP convention of
`<source_path>/images/<name>` keeps resolving correctly for whatever consumes the
output afterwards (e.g. process_waymo.py's Phase 2 train+render step).

Run inside the dedicated InstantSplat conda env, e.g.:

    module load cuda-12.1.1-gcc-12.1.0 gcc-11.2.0-gcc-11.2.0 mamba/latest
    source activate /data/yyang305/avaghel3/driving_recon/envs/instantsplat
    python init_geo_waymo.py --data_root /scratch/avaghel3/datasets/waymo/processed/training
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

from dust3r.utils.device import to_numpy
from utils.sfm_utils import load_images, compute_co_vis_masks, save_extrinsic, save_intrinsics

DEFAULT_MAPANYTHING_CKPT = "facebook/map-anything"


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


def load_waymo_intrinsics(scene_dir, cam_id):
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = np.loadtxt(os.path.join(scene_dir, "intrinsics", f"{cam_id}.txt"))
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
    return K, D


def undistort_frame(scene_dir, frame_id, cam_ids, images_undistorted_dir):
    """Undistort this frame's cam_ids images into the scene-level shared images_undistorted/ dir."""
    images_undistorted_dir.mkdir(parents=True, exist_ok=True)
    out_files = []
    for cam_id in cam_ids:
        dst = images_undistorted_dir / f"{frame_id}_{cam_id}.jpg"
        if not dst.exists():
            src = Path(scene_dir) / "images" / f"{frame_id}_{cam_id}.jpg"
            img = cv2.imread(str(src))
            if img is None:
                raise FileNotFoundError(src)
            K, D = load_waymo_intrinsics(scene_dir, cam_id)
            undistorted = cv2.undistort(img, K, D, None, K)
            cv2.imwrite(str(dst), undistorted)
        out_files.append(str(dst))
    return out_files


def leave_one_out_combos(cam_ids):
    """Full set + every (n-1)-sized subset, e.g. [0,1,2] -> [(0,1,2), (0,1), (0,2), (1,2)]."""
    combos = [tuple(cam_ids)]
    for excluded in cam_ids:
        combos.append(tuple(c for c in cam_ids if c != excluded))
    return combos


def combo_tag(combo):
    return "".join(str(c) for c in combo)


class WaymoInitGeoDataset(Dataset):
    """One item per (scene, frame): undistorts + loads that frame's cam_ids images.

    Returns None on any per-frame failure (missing/corrupt image) so the collate_fn
    can drop just that frame instead of losing the whole batch.
    """

    def __init__(self, jobs, cam_ids, console):
        self.jobs = jobs
        self.cam_ids = cam_ids
        self.console = console

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, idx):
        scene_id, scene_dir, frame_id = self.jobs[idx]
        work_dir = Path(scene_dir) / "instantsplat_work" / frame_id
        images_undistorted_dir = Path(scene_dir) / "images_undistorted"
        try:
            with suppress_output():
                work_dir.mkdir(parents=True, exist_ok=True)
                image_files = undistort_frame(scene_dir, frame_id, self.cam_ids, images_undistorted_dir)
                symlink = work_dir / "images"
                if not symlink.exists():
                    os.symlink(os.path.relpath(images_undistorted_dir, work_dir), symlink)
                from mapanything.utils.image import load_images as mapanything_load_images
                views = mapanything_load_images(image_files, verbose=False)
                _, org_imgs_shape = load_images(image_files, size=512, verbose=False)
        except Exception as e:
            self.console.log(f"[red]dataset item FAILED[/red] scene {scene_id} frame {frame_id}: {e}")
            return None
        return {
            "scene_id": scene_id, "frame_id": frame_id, "work_dir": work_dir,
            "views": views, "org_imgs_shape": org_imgs_shape,
        }


def collate_frames(batch):
    return [item for item in batch if item is not None]


def run_batch_inference(model, batch, device):
    """One MapAnything forward pass over cam_ids for every frame in `batch`."""
    from init_geo import ModelOutputAdapter

    num_views = len(batch[0]["views"])
    batched_views = []
    for j in range(num_views):
        stacked = dict(batch[0]["views"][j])
        stacked["img"] = torch.cat([item["views"][j]["img"] for item in batch], dim=0).to(device)
        stacked["true_shape"] = np.concatenate([item["views"][j]["true_shape"] for item in batch], axis=0)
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


def store_ply_fast(path, xyz, rgb):
    """Same output as utils.sfm_utils.storePly, without the pure-Python
    `list(map(tuple, attributes))` row conversion -- assigns structured-array
    columns directly instead, which is the dominant cost for large point clouds."""
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    elements = np.empty(xyz.shape[0], dtype=dtype)
    elements['x'], elements['y'], elements['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    elements['nx'] = elements['ny'] = elements['nz'] = 0.0
    elements['red'], elements['green'], elements['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    PlyData([PlyElement.describe(elements, 'vertex')]).write(path)


def save_points3D_fast(sparse_path, imgs, pts3d, confs, masks, save_txt_path, depth_threshold, max_pts_num=150 * 10**10):
    """Same behavior as utils.sfm_utils.save_points3D(use_masks=True, save_all_pts=False),
    just calling store_ply_fast instead of the slow storePly."""
    imgs = to_numpy(imgs)
    pts3d = to_numpy(pts3d)
    confs = to_numpy(confs)
    np.save(sparse_path / 'confidence.npy', confs)

    masks = to_numpy(masks)
    pts = np.concatenate([p[m] for p, m in zip(pts3d, masks)])
    col = np.concatenate([p[m] for p, m in zip(imgs, masks)])
    confs = np.concatenate([p[m] for p, m in zip(confs, masks.reshape(masks.shape[0], -1))])

    pts = pts.reshape(-1, 3)
    col = col.reshape(-1, 3) * 255.
    confs = confs.reshape(-1, 1)

    co_mask_dsp_pts_num = pts.shape[0]
    conf_dsp_pts_num = None
    if pts.shape[0] > max_pts_num:
        confs_norm = (confs - np.min(confs)) / (np.max(confs) - np.min(confs)) + 1
        weights = confs_norm.reshape(-1) / np.sum(confs_norm)
        indices = np.random.choice(pts.shape[0], max_pts_num, replace=False, p=weights)
        pts, col, confs = pts[indices], col[indices], confs[indices]
        conf_dsp_pts_num = pts.shape[0]
    np.save(sparse_path / 'confidence_dsp.npy', confs)

    store_ply_fast(sparse_path / 'points3D.ply', pts, col)

    vanilla_pts_num = pts3d.reshape(-1, 3).shape[0]
    save_txt_path = Path(save_txt_path)
    with open(save_txt_path / 'pts_num.txt', 'a') as f:
        f.write(f"Depth threshold: {depth_threshold}\n")
        f.write(f"Vanilla points num: {vanilla_pts_num}\n")
        f.write(f"Co_Mask DSP points num: {co_mask_dsp_pts_num}\n")
        f.write(f"Co_Mask DSP ratio: {co_mask_dsp_pts_num / vanilla_pts_num}\n")
        if conf_dsp_pts_num is not None:
            f.write(f"Conf_Mask DSP points num: {conf_dsp_pts_num}\n")
            f.write(f"Conf_Mask DSP ratio: {conf_dsp_pts_num / vanilla_pts_num}\n")
        f.write("\n")

    return pts.shape[0]


def write_combo_output(result, org_imgs_shape, work_dir, cam_ids, combo, image_suffix=".jpg"):
    """Re-filter one frame's shared inference result for a single recon combo and write
    COLMAP-format sparse_{combo}/{0,1} files (0 = recon geometry, 1 = held-out target poses)."""
    tag = combo_tag(combo)
    n_views = len(combo)
    save_path = work_dir / f"sparse_{tag}"
    sparse_0_path = save_path / "0"
    sparse_1_path = save_path / "1"
    sparse_0_path.mkdir(parents=True, exist_ok=True)
    sparse_1_path.mkdir(parents=True, exist_ok=True)

    pos_of = {cam: i for i, cam in enumerate(cam_ids)}
    image_files = [str(work_dir / "images" / f"{Path(work_dir).name}_{cam}.jpg") for cam in cam_ids]

    extrinsics_w2c = result["extrinsics_w2c"]
    intrinsics = result["intrinsics"]
    focals = result["focals"]
    imgs = result["imgs"]
    pts3d = result["pts3d"]
    depthmaps = result["depthmaps"]
    confs = result["confs"]

    recon_pos = [pos_of[c] for c in combo]
    confs_recon = confs[recon_pos]
    avg_conf_scores = confs_recon.mean(axis=(1, 2))
    sorted_conf_indices = np.argsort(avg_conf_scores)[::-1]

    depth_thre = 0.01
    with suppress_output():
        overlapping_masks = compute_co_vis_masks(
            sorted_conf_indices, depthmaps[recon_pos], pts3d[recon_pos],
            intrinsics[recon_pos], extrinsics_w2c[recon_pos], imgs[recon_pos].shape,
            depth_threshold=depth_thre,
        )
        overlapping_masks = ~overlapping_masks

        recon_image_files = [image_files[pos_of[c]] for c in combo]
        recon_focals = np.repeat(focals[recon_pos][0], n_views)
        save_extrinsic(sparse_0_path, extrinsics_w2c[recon_pos], recon_image_files, image_suffix)
        save_intrinsics(sparse_0_path, recon_focals, org_imgs_shape, imgs.shape, save_focals=True)
        save_points3D_fast(
            sparse_0_path, imgs[recon_pos], pts3d[recon_pos], confs_recon.reshape(n_views, -1),
            overlapping_masks, save_txt_path=str(save_path), depth_threshold=depth_thre,
        )

        target_only = [c for c in cam_ids if c not in combo]
        if target_only:
            target_pos = [pos_of[c] for c in target_only]
            target_image_files = [image_files[pos_of[c]] for c in target_only]
            target_focals = np.repeat(focals[recon_pos][0], len(target_only))
            save_extrinsic(sparse_1_path, extrinsics_w2c[target_pos], target_image_files, image_suffix)
            save_intrinsics(sparse_1_path, target_focals, org_imgs_shape, imgs.shape, save_focals=False)


class TimingLog:
    """CSV log of per-stage wall time (data_wait / inference / write) to find the bottleneck.

    One row per event. `write` rows also carry `queue_wait_s`: how long that frame's write
    job sat in the pending queue before being drained -- a large queue_wait means the writer
    pool can't keep up with the GPU+dataloader, i.e. writing is the bottleneck.
    """

    FIELDS = ["timestamp", "event", "batch_idx", "scene_id", "frame_id", "frames_in_batch", "duration_s", "queue_wait_s"]

    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDS)
        self.writer.writeheader()
        self.totals = {}  # event -> [count, sum_duration_s]

    def log(self, event, duration_s, **fields):
        row = {"timestamp": round(time.time(), 3), "event": event, "duration_s": round(duration_s, 4)}
        row.update(fields)
        self.writer.writerow(row)
        self.file.flush()
        n, total = self.totals.get(event, (0, 0.0))
        self.totals[event] = (n + 1, total + duration_s)

    def summary_lines(self):
        lines = []
        for event, (n, total) in self.totals.items():
            lines.append(f"{event}: n={n} total={total:.1f}s avg={1000 * total / n:.1f}ms")
        return lines

    def close(self):
        self.file.close()


class NullTimingLog:
    """No-op stand-in for TimingLog when --debug is not set, so the main loop doesn't
    need to branch on args.debug at every log() call site."""

    def log(self, event, duration_s, **fields):
        pass

    def summary_lines(self):
        return []

    def close(self):
        pass


def write_frame_combos(result, org_imgs_shape, work_dir_str, cam_ids, combos):
    """Runs in a writer worker process: all 4 combos for one frame, off the GPU loop.

    Returns the wall time actually spent writing (measured inside the worker), so the
    main process can log it without conflating it with time spent queued behind others.
    """
    start = time.perf_counter()
    work_dir = Path(work_dir_str)
    for combo in combos:
        write_combo_output(result, org_imgs_shape, work_dir, cam_ids, combo)
    return time.perf_counter() - start


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Batched MapAnything init_geo for processed Waymo scenes.")
    parser.add_argument("--data_root", type=str, required=True,
                         help="Path to a split dir containing scene subfolders, e.g. .../waymo/processed/training")
    parser.add_argument("--scene_ids", type=str, nargs="+", default=None,
                         help="Restrict to specific scene ids (e.g. 000 001); defaults to every scene under data_root")
    parser.add_argument("--cam_ids", type=parse_index_list, default="0,1,2",
                         help="Comma-separated camera indices forming the full set; init_geo runs leave-one-out "
                              "combos plus the full set for every frame, e.g. 0,1,2 -> {0,1,2},{0,1},{0,2},{1,2}")
    parser.add_argument("--ckpt_path", type=str, default=DEFAULT_MAPANYTHING_CKPT)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=8, help="Frames per MapAnything forward pass")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers for undistort + image loading")
    parser.add_argument("--writer_workers", type=int, default=4,
                         help="Background processes writing sparse_* COLMAP output, overlapped with GPU inference")
    parser.add_argument("--debug", action="store_true",
                         help="Enable timing diagnostics: per-stage CSV log (data_wait/inference/write) + summary")
    parser.add_argument("--log_file", type=str, default=None,
                         help="CSV timing log path (data_wait/inference/write durations); only used with --debug; "
                              "defaults to <data_root>/init_geo_waymo_timing.csv")
    parser.add_argument("--frame_ids", type=str, nargs="+", default=None,
                         help="Explicit list of frame ids (e.g. 000 005 010); defaults to every frame in each scene")
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()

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

    # Writing sparse_* COLMAP output per frame is pure CPU/disk work (compute_co_vis_masks +
    # several file writes, x4 combos). Running it in background worker processes lets the GPU
    # start the next batch's inference immediately instead of waiting on it.
    max_pending = args.writer_workers * 2

    with progress, ProcessPoolExecutor(max_workers=args.writer_workers) as writer_pool:
        task = progress.add_task("init_geo", total=len(jobs))
        completed = 0
        pending = []  # list of (future, submit_time, scene_id, frame_id, batch_idx)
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
                future = writer_pool.submit(
                    write_frame_combos, result, item["org_imgs_shape"], str(item["work_dir"]), args.cam_ids, combos,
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
