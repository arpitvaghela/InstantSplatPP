"""
Fixed camera-shift rendering for already-trained InstantSplat models on processed Waymo scenes.

For every (scene, frame, combo) it loads the trained Gaussian model and, for each fixed shift in
the YAML shift config (shift_configs/default.yaml, `fixed` list) and each camera in the combo,
renders that camera from a shifted pose. Because init_geo_waymo.py built the model on exact GT
metric poses and training froze them (no --optim_pose), the shifted pose is pure GT arithmetic --
shift_align.build_shifted_w2c(scene, frame, cam, shift): translate cam2ego in the Waymo vehicle
FLU frame, then compose with the GT ego pose. No alignment / scale / depth / MapAnything at render
time.

Requires init_geo_waymo.py's sparse_{combo}/0 output AND a trained model_{combo} (point_cloud +
pose) left on disk by train_and_render_waymo.py --keep_intermediates. Missing inputs for a given
(frame, combo, iteration) are skipped with a warning.

Output (directory layout is the index -- no manifest):

    <output_root>/<split>/<scene_id>/instantsplat_iter{iter}_{combo}/{shift_name}/{frame_id}_{cam}.png

where <split> = basename(--data_root) (training | validation) and {shift_name} is the fixed
shift's `name` (e.g. left_1m), a SUBDIR under the per-iteration/combo dir (see shift_out_dir). Parallelism mirrors train_and_render_waymo.py: a spawn Process
pool (workers_per_gpu per GPU) pulling (scene, frame, combo) jobs from a shared queue, with a
rich progress bar and crash-requeue. Workers do NOT load MapAnything, so workers_per_gpu can be
higher than in training.

    module load cuda-12.1.1-gcc-12.1.0 gcc-11.2.0-gcc-11.2.0 mamba/latest
    source activate /data/yyang305/avaghel3/driving_recon/envs/instantsplat
    python shift_render_waymo.py \\
        --data_root /scratch/avaghel3/datasets/waymo/processed/validation \\
        --iterations 50 500 --gpus 0 1
"""
import argparse
import multiprocessing as mp
import os
import queue as queue_module
import sys
from pathlib import Path

import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

# Deliberately NO torch / scene imports at module scope -- worker processes import this whole
# module before worker_main runs its os.environ["CUDA_VISIBLE_DEVICES"] override. Keep every
# torch-adjacent import function-local so the per-worker GPU pin always takes effect first.
# (Same discipline as train_and_render_waymo.py.) shift_align itself is torch-free now.

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

DEFAULT_ITERATIONS = [50, 500]
DEFAULT_OUTPUT_ROOT = "/scratch/avaghel3/datasets/waymo_output"


# --------------------------------------------------------------------------------------
# Small helpers (duplicated from init_geo_waymo.py to keep its open3d/dust3r imports out of
# worker processes -- same reason train_and_render_waymo.py duplicates them)
# --------------------------------------------------------------------------------------

def parse_index_list(s):
    return sorted(set(int(x) for x in s.split(",") if x.strip() != ""))


def combo_tag(combo, variant=""):
    """Path tag: combo digits + optional init variant suffix (ma/li/fu), selecting
    sparse_<combo><variant>/model_<combo><variant>. Empty variant == plain fleet layout.
    (--combos filtering matches on the bare combo digits, not the variant.)"""
    return "".join(str(c) for c in combo) + variant


def leave_one_out_combos(cam_ids):
    combos = [tuple(cam_ids)]
    # for excluded in cam_ids:
        # combos.append(tuple(c for c in cam_ids if c != excluded))
    return combos


def load_fixed_shifts(path):
    """The `fixed` list from the YAML shift config (the `random` block is ignored)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    shifts = []
    for spec in cfg.get("fixed", []):
        shifts.append({
            "name": spec["name"],
            "forward_m": float(spec.get("forward_m", 0.0)),
            "left_m": float(spec.get("left_m", 0.0)),
            "up_m": float(spec.get("up_m", 0.0)),
            "pitch_deg": float(spec.get("pitch_deg", 0.0)),
            "yaw_deg": float(spec.get("yaw_deg", 0.0)),
            "roll_deg": float(spec.get("roll_deg", 0.0)),
        })
    return shifts


# --------------------------------------------------------------------------------------
# Output layout
# --------------------------------------------------------------------------------------

def shift_out_dir(output_root, split, scene_id, iteration, tag, shift_name):
    return Path(output_root) / split / scene_id / f"instantsplat_iter{iteration}_{tag}"/f"{shift_name}"


def iter_outputs_exist(output_root, split, scene_id, iteration, tag, frame_id, cam_ids, shifts):
    """True iff every (shift, cam) png for this (frame, combo, iteration) is already on disk."""
    for shift in shifts:
        d = shift_out_dir(output_root, split, scene_id, iteration, tag, shift["name"])
        for cam in cam_ids:
            if not (d / f"{frame_id}_{cam}.png").exists():
                return False
    return True


# --------------------------------------------------------------------------------------
# Model loading + rendering (torch-touching; imported inside the worker)
# --------------------------------------------------------------------------------------

def load_trained_scene(source_path, model_path, tag, iteration):
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams
    from scene import Scene, GaussianModel

    parser = ArgumentParser()
    lp = ModelParams(parser, sentinel=False)
    pp = PipelineParams(parser)
    # ModelParams infers type=int for --n_views, so a variant tag like "012fu" raises SystemExit.
    # Pass the numeric-only part (digits) to argparse, then force the full tag back below.
    combo_digits = "".join(c for c in tag if c.isdigit()) or "0"
    args = parser.parse_args(["-s", str(source_path), "-m", str(model_path), "-r", "1", "--n_views", combo_digits])
    args.n_views = tag  # argparse int-coerced "012" -> 12; force the string combo tag back

    from shift_align import suppress_output
    gaussians = GaussianModel(lp.extract(args).sh_degree)
    with suppress_output():
        scene = Scene(lp.extract(args), gaussians, load_iteration=iteration, shuffle=False)
    return scene, gaussians, pp.extract(args)


def find_view_for_cam(train_cams, cam_id):
    for view in train_cams:
        if view.image_name.split("_")[-1] == str(cam_id):
            return view
    return None


# --------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------

def missing_inputs(scene_dir, frame_id, combo, iteration, variant=""):
    """Return a reason string if any required input for this (frame, combo, iteration) is absent,
    else None. sparse_0 is init_geo output; point_cloud + pose are the trained model."""
    tag = combo_tag(combo, variant)
    work_dir = Path(scene_dir) / "instantsplat_work" / frame_id
    sparse0 = work_dir / f"sparse_{tag}" / "0"
    for f in ("images.bin", "cameras.bin", "points3D.ply"):
        if not (sparse0 / f).exists():
            return f"missing sparse_{tag}/0/{f}"
    model_path = work_dir / f"model_{tag}"
    if not (model_path / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply").exists():
        return f"missing model_{tag}/point_cloud/iteration_{iteration}"
    if not (model_path / "pose" / f"ours_{iteration}" / "pose_optimized.npy").exists():
        return f"missing model_{tag}/pose/ours_{iteration}/pose_optimized.npy"
    return None


def worker_main(worker_id, gpu_id, job_queue, status_queue, iterations, shifts, output_root, split, overwrite, variant=""):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  # must precede any torch (CUDA) import
    import numpy as np
    import torch
    import imageio
    import shift_align as SA
    from gaussian_renderer import render
    from utils.pose_utils import get_tensor_from_camera

    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

    while True:
        job = job_queue.get()
        if job is None:
            break
        scene_id, scene_dir, frame_id, combo, cam_ids = job
        tag = combo_tag(combo, variant)
        recon_cams = list(combo)  # render every camera in the combo
        work_dir = Path(scene_dir) / "instantsplat_work" / frame_id
        model_path = work_dir / f"model_{tag}"
        sparse0 = work_dir / f"sparse_{tag}" / "0"
        try:
            # iterations whose inputs exist and (unless overwrite) aren't already fully rendered
            todo_iters = []
            for it in iterations:
                reason = missing_inputs(scene_dir, frame_id, combo, it, variant)
                if reason is not None:
                    status_queue.put((worker_id, "skip", scene_id, frame_id, tag, f"iter{it}: {reason}"))
                    continue
                if not overwrite and iter_outputs_exist(output_root, split, scene_id, it, tag, frame_id, recon_cams, shifts):
                    status_queue.put((worker_id, "advance", scene_id, frame_id, tag, ""))
                    continue
                todo_iters.append(it)

            if not todo_iters:
                status_queue.put((worker_id, "done", scene_id, frame_id, tag, ""))
                continue

            # No alignment: poses are metric GT (frozen in training), so each shifted pose is
            # exact arithmetic on the GT mount -- SA.build_shifted_w2c(scene, frame, cam, shift).
            # It needs no sparse_0/model pose and is independent of iteration.
            for it in todo_iters:
                status_queue.put((worker_id, "status", scene_id, frame_id, tag, f"render@{it}"))
                scene, gaussians, pipeline = load_trained_scene(work_dir, model_path, tag, it)
                train_cams = scene.getTrainCameras()

                with torch.no_grad():
                    for shift in shifts:
                        out_dir = shift_out_dir(output_root, split, scene_id, it, tag, shift["name"])
                        out_dir.mkdir(parents=True, exist_ok=True)
                        for cam in recon_cams:
                            view = find_view_for_cam(train_cams, cam)
                            if view is None:
                                continue
                            w2c_new = SA.build_shifted_w2c(str(scene_dir), frame_id, cam, shift)
                            pose_tensor = get_tensor_from_camera(torch.from_numpy(w2c_new).float().cuda())
                            out = render(view, gaussians, pipeline, bg, camera_pose=pose_tensor)["render"]
                            img = (out.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                            imageio.imwrite(out_dir / f"{frame_id}_{cam}.png", img)

                del scene, gaussians
                torch.cuda.empty_cache()
                status_queue.put((worker_id, "advance", scene_id, frame_id, tag, ""))

            status_queue.put((worker_id, "done", scene_id, frame_id, tag, ""))
        except Exception as e:
            status_queue.put((worker_id, "failed", scene_id, frame_id, tag, str(e)))
        finally:
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    import torch
    from init_geo_waymo import discover_scene_ids, discover_frame_ids

    parser = argparse.ArgumentParser(description="Fixed camera-shift rendering for trained Waymo InstantSplat models.")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Split dir with scene subfolders trained via --keep_intermediates, e.g. .../processed/validation")
    parser.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT,
                        help=f"Root for shift renders; <split>=basename(data_root) is appended (default {DEFAULT_OUTPUT_ROOT})")
    parser.add_argument("--shift_config", type=str, default=os.path.join(ROOT, "shift_configs/default.yaml"))
    parser.add_argument("--iterations", type=int, nargs="+", default=DEFAULT_ITERATIONS,
                        help="Trained checkpoint iterations to shift-render (each -> its own output dir)")
    parser.add_argument("--scene_ids", type=str, nargs="+", default=None)
    parser.add_argument("--cam_ids", type=parse_index_list, default="0,1,2")
    parser.add_argument("--variant", type=str, default="",
                        help="init_geo variant suffix to render (ma|li|fu -> sparse_<combo><variant> / "
                             "model_<combo><variant>, output under instantsplat_iter<it>_<combo><variant>). "
                             "Must match the --variant used for train_and_render_waymo.py. Empty = plain layout.")
    parser.add_argument("--combos", type=str, nargs="+", default=None,
                        help="Combo tags to render, e.g. 012 01; defaults to all leave-one-out combos")
    parser.add_argument("--frame_ids", type=str, nargs="+", default=None)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-render even if a (frame, combo, iteration)'s outputs already exist")
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--workers_per_gpu", type=int, default=4)
    parser.add_argument("--gpus", type=int, nargs="+", default=None,
                        help="GPU ids for render workers; defaults to all visible CUDA devices")
    args = parser.parse_args()

    console = Console()
    split = os.path.basename(os.path.normpath(args.data_root))
    shifts = load_fixed_shifts(args.shift_config)
    if not shifts:
        console.log(f"[red]no `fixed` shifts in {args.shift_config}[/red]")
        return
    console.log(f"{len(shifts)} fixed shifts: {', '.join(s['name'] for s in shifts)}")

    scene_ids = args.scene_ids if args.scene_ids is not None else discover_scene_ids(args.data_root)
    all_combos = leave_one_out_combos(args.cam_ids)
    if args.combos is not None:
        wanted = set(args.combos)
        all_combos = [c for c in all_combos if combo_tag(c) in wanted]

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
            for combo in all_combos:
                jobs.append((scene_id, scene_dir, frame_id, combo, tuple(args.cam_ids)))

    console.log(f"{len(jobs)} (scene, frame, combo) jobs x {len(args.iterations)} iterations to shift-render "
                f"-> {args.output_root}/{split}")
    if not jobs:
        return

    gpu_ids = args.gpus if args.gpus is not None else (list(range(torch.cuda.device_count())) or [0])
    num_workers = args.num_workers or (len(gpu_ids) * args.workers_per_gpu)

    def worker_label(worker_id, status):
        return f"Worker {worker_id} (GPU {gpu_ids[worker_id % len(gpu_ids)]}): {status}"

    ctx = mp.get_context("spawn")
    job_queue = ctx.Queue()
    status_queue = ctx.Queue()

    def spawn_worker(worker_id):
        p = ctx.Process(
            target=worker_main,
            args=(worker_id, gpu_ids[worker_id % len(gpu_ids)], job_queue, status_queue,
                  list(args.iterations), shifts, args.output_root, split, args.overwrite, args.variant),
            daemon=True,
        )
        p.start()
        return p

    workers = [spawn_worker(i) for i in range(num_workers)]
    for job in jobs:
        job_queue.put(job)

    MAX_JOB_RETRIES = 2
    job_lookup = {(j[0], j[2], combo_tag(j[3], args.variant)): j for j in jobs}
    in_flight = {i: None for i in range(num_workers)}
    retry_counts = {}

    STEPS_PER_JOB = len(args.iterations)  # main task advances once per rendered iteration
    job_step_count = {}

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        console=console,
    )

    with progress:
        main_task = progress.add_task("shift-render", total=len(jobs) * STEPS_PER_JOB)
        worker_tasks = [progress.add_task(worker_label(i, "idle"), total=1, completed=0) for i in range(num_workers)]

        completed_count = 0
        while completed_count < len(jobs):
            for worker_id, p in enumerate(workers):
                key = in_flight.get(worker_id)
                if key is not None and not p.is_alive():
                    retry_counts[key] = retry_counts.get(key, 0) + 1
                    in_flight[worker_id] = None
                    workers[worker_id] = spawn_worker(worker_id)
                    if retry_counts[key] <= MAX_JOB_RETRIES:
                        console.log(f"[red]worker crashed[/red] worker {worker_id} on scene {key[0]} frame {key[1]} "
                                    f"combo {key[2]} -- requeuing (attempt {retry_counts[key] + 1}/{MAX_JOB_RETRIES + 1})")
                        job_queue.put(job_lookup[key])
                    else:
                        console.log(f"[red]giving up[/red] scene {key[0]} frame {key[1]} combo {key[2]} crashed "
                                    f"{MAX_JOB_RETRIES + 1} times")
                        completed_count += 1
                        progress.advance(main_task, max(0, STEPS_PER_JOB - job_step_count.pop(key, 0)))
                    progress.update(worker_tasks[worker_id], description=worker_label(worker_id, "restarted"))

            try:
                worker_id, kind, scene_id, frame_id, tag, detail = status_queue.get(timeout=0.2)
            except queue_module.Empty:
                continue
            key = (scene_id, frame_id, tag)
            if kind == "status":
                in_flight[worker_id] = key
                progress.update(worker_tasks[worker_id],
                                description=worker_label(worker_id, f"scene {scene_id} frame {frame_id} combo {tag} - {detail}"))
            elif kind == "skip":
                console.log(f"[yellow]skip[/yellow] scene {scene_id} frame {frame_id} combo {tag}: {detail}")
                job_step_count[key] = job_step_count.get(key, 0) + 1
                progress.advance(main_task, 1)
            elif kind == "advance":
                job_step_count[key] = job_step_count.get(key, 0) + 1
                progress.advance(main_task, 1)
            elif kind in ("done", "failed"):
                in_flight[worker_id] = None
                progress.update(worker_tasks[worker_id], description=worker_label(worker_id, "idle"))
                completed_count += 1
                if kind == "failed":
                    progress.advance(main_task, max(0, STEPS_PER_JOB - job_step_count.pop(key, 0)))
                    console.log(f"[red]FAILED[/red] scene {scene_id} frame {frame_id} combo {tag}: {detail}")
                else:
                    job_step_count.pop(key, None)

        for _ in workers:
            job_queue.put(None)
        for p in workers:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()

    console.log(f"Done. Shift renders under {args.output_root}/{split}")


if __name__ == "__main__":
    main()
