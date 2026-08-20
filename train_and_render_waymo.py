"""
Per-(frame, combo) InstantSplat training + checkpoint rendering for processed Waymo scenes.

Assumes init_geo_waymo.py has already produced instantsplat_work/<frame_id>/sparse_{combo}/{0,1}
COLMAP output for every frame and every leave-one-out camera combo (see leave_one_out_combos in
init_geo_waymo.py) -- this script only runs the train+render phase, no MapAnything calls happen
here. Replaces process_waymo.py: that script's Phase 1 (init_geo) is now done once up front by
init_geo_waymo.py and shared across all 4 combos of a frame, instead of re-run per combo.

For every (scene, frame, combo):
  - Trains one Gaussian model to iterations=max(--checkpoints), reusing train.py's training()
    directly (in-process, matching process_waymo.py's run_training) with `n_views` overridden
    to the string combo tag (e.g. "012") after argparse, since ParamGroup infers `type=int` from
    the default and would otherwise coerce "012" -> 12 -- every downstream path in dataset_readers
    / train.py / render.py only ever does f"sparse_{args.n_views}", so the string tag round-trips
    unmodified as long as this override survives every re-parse (train, render, and the cfg_args
    merge in build_render_args all clobber it back to int and must each be re-forced).
  - At every checkpoint, renders every camera in --cam_ids: the combo's own reconstruction views
    (plain re-render, matching training views) plus any held-out view(s) (test-time pose-optimized
    against GT via render.py's --eval path, optim_test_pose_iter steps), and aggregates all of them
    into <scene_dir>/images_rendered/cam_{combo}_iter_{iter}/<frame_id>_<cam>.png, mirroring
    the <frame_id>_<cam> naming already used by <scene_dir>/images/.

Multi-GPU parallelism mirrors process_waymo.py's Phase 2: a ctx.Process pool (workers_per_gpu
workers per GPU, GPU ids as a CLI arg) pulls (scene, frame, combo) jobs from a shared queue.

Run inside the dedicated InstantSplat conda env, e.g.:

    module load cuda-12.1.1-gcc-12.1.0 gcc-11.2.0-gcc-11.2.0 mamba/latest
    source activate /data/yyang305/avaghel3/driving_recon/envs/instantsplat
    CUDA_VISIBLE_DEVICES=1 python train_and_render_waymo.py \\
        --data_root /scratch/avaghel3/datasets/waymo/processed/training --gpus 0
"""
import argparse
import contextlib
import csv
import gc
import multiprocessing as mp
import os
import queue as queue_module
import shutil
import sys
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

# Deliberately NOT importing torch (or init_geo_waymo, which pulls in open3d/dust3r) at module
# scope: worker processes are spawned with target=worker_main, which means Python must import
# this whole module (running every top-level statement) before worker_main's body -- and hence
# its `os.environ["CUDA_VISIBLE_DEVICES"] = ...` override -- ever executes. If torch or any
# CUDA-touching library were imported here, the CUDA driver could latch onto the *inherited*
# CUDA_VISIBLE_DEVICES (e.g. "0,1") before the per-worker override takes effect, silently
# pinning every worker to the same physical GPU regardless of --gpus. Keep every torch-adjacent
# import function-local so the override always runs first in each worker process.

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

DEFAULT_CHECKPOINTS = [50, 100, 200, 500, 1000]


def parse_index_list(s):
    return sorted(set(int(x) for x in s.split(",") if x.strip() != ""))


def combo_tag(combo, variant=""):
    """Path tag for a combo, optionally with an init variant suffix (ma/li/fu). The tag is used
    verbatim as the sparse_<tag>/model_<tag> dir suffix and as train.py's --n_views, so appending
    the variant selects sparse_012fu/model_012fu etc. Empty variant == the plain fleet layout."""
    return "".join(str(c) for c in combo) + variant


def leave_one_out_combos(cam_ids):
    """Full set + every (n-1)-sized subset, e.g. [0,1,2] -> [(0,1,2), (0,1), (0,2), (1,2)].
    Duplicated from init_geo_waymo.py (rather than imported) to keep that module's heavy
    open3d/dust3r import chain out of worker processes -- see note above."""
    combos = [tuple(cam_ids)]
    for excluded in cam_ids:
        combos.append(tuple(c for c in cam_ids if c != excluded))
    return combos


@contextlib.contextmanager
def suppress_output():
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def build_train_args(source_path, model_path, combo, checkpoints, variant=""):
    from arguments import ModelParams, OptimizationParams, PipelineParams

    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--disable_viewer", action="store_true", default=True)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    tag = combo_tag(combo, variant)
    iterations = max(checkpoints)
    argv = [
        # Pass the numeric-only combo to argparse: ModelParams infers type=int for --n_views,
        # so a variant tag like "012fu" raises SystemExit (uncatchable in the worker). The plain
        # digits ("012") coerce to an int fine and are overwritten by the tag on the next line.
        "-s", str(source_path), "-m", str(model_path), "-r", "1",
        "--n_views", combo_tag(combo), "--iterations", str(iterations),
        "--pp_optimizer",
        # NOTE: NO --optim_pose. init_geo_waymo.py writes exact GT global-frame poses into
        # sparse_<combo>/0; freezing them (opt.optim_pose=False -> gaussians.P.requires_grad_(False)
        # in train.py) keeps the reconstruction metric-by-construction, so shift rendering is exact
        # arithmetic (cam2ego[1,3] += d) rather than an estimated transform. See shift_align.py.
    ]
    args = parser.parse_args(argv)
    args.n_views = tag  # argparse int-coerced "012" -> 12; force the string combo tag back
    args.save_iterations = sorted(checkpoints)
    return lp, op, pp, args


def run_training(source_path, model_path, combo, checkpoints, variant=""):
    import train as train_script
    train_script.TENSORBOARD_FOUND = False
    lp, op, pp, args = build_train_args(source_path, model_path, combo, checkpoints, variant)
    train_script.training(
        lp.extract(args), op.extract(args), pp.extract(args),
        args.test_iterations, args.save_iterations, args.checkpoint_iterations,
        args.start_checkpoint, args.debug_from,
    )


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------

def build_render_args(source_path, model_path, combo, iteration, eval_mode, optim_test_pose_iter, variant=""):
    from arguments import ModelParams, PipelineParams

    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=False)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iterations", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--optim_test_pose_iter", default=500, type=int)
    parser.add_argument("--infer_video", action="store_true")
    parser.add_argument("--test_fps", action="store_true")

    tag = combo_tag(combo, variant)
    argv = [
        # numeric-only combo for argparse (int-typed --n_views); tag forced back below.
        "-s", str(source_path), "-m", str(model_path), "-r", "1",
        "--n_views", combo_tag(combo), "--iterations", str(iteration),
        "--optim_test_pose_iter", str(optim_test_pose_iter),
    ]
    if eval_mode:
        argv.append("--eval")
    args_cmdline = parser.parse_args(argv)
    args_cmdline.n_views = tag

    cfgfile_string = "Namespace()"
    cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
    if os.path.exists(cfgfilepath):
        with open(cfgfilepath) as f:
            cfgfile_string = f.read()
    merged = vars(eval(cfgfile_string)).copy()
    for k, v in vars(args_cmdline).items():
        if v is not None:
            merged[k] = v
    args = Namespace(**merged)
    args.n_views = tag  # the cfg_args merge above can clobber this back to an int; force again
    return model, pipeline, args


def run_rendering(source_path, model_path, combo, iteration, target_only, optim_test_pose_iter, variant=""):
    import render as render_script

    model, pipeline, args = build_render_args(source_path, model_path, combo, iteration, False, optim_test_pose_iter, variant)
    render_script.args = args  # render_set_optimize reads this module-level global directly
    render_script.render_sets(model.extract(args), args.iterations, pipeline.extract(args), False, False, args)

    if target_only:
        model2, pipeline2, args2 = build_render_args(source_path, model_path, combo, iteration, True, optim_test_pose_iter, variant)
        render_script.args = args2
        render_script.render_sets(model2.extract(args2), args2.iterations, pipeline2.extract(args2), False, False, args2)


def collect_renders(model_path, iteration, frame_id, combo, target_only, out_dir):
    """recon-view renders are written positionally (render.py's Scene(..., shuffle=False) keeps
    train cams in the same order write_combo_output wrote them in: `combo` order) -- matches
    process_waymo.py's collect_renders exactly, generalized to an arbitrary combo tuple."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_renders = Path(model_path) / "train" / f"ours_{iteration}" / "renders"
    for idx, cam in enumerate(combo):
        src = train_renders / f"{idx:05d}.png"
        shutil.copy(str(src), str(out_dir / f"{frame_id}_{cam}.png"))

    if target_only:
        test_renders = Path(model_path) / "test" / f"ours_{iteration}" / "renders"
        for cam in target_only:
            src = test_renders / f"{frame_id}_{cam}.png"
            shutil.copy(str(src), str(out_dir / f"{frame_id}_{cam}.png"))


def render_out_dir(scene_dir, combo, iteration, variant=""):
    tag = combo_tag(combo, variant)
    return Path(scene_dir) / "images_rendered" / f"cam_{tag}_iter_{iteration}"


def checkpoint_output_exists(scene_dir, combo, iteration, frame_id, cam_ids, variant=""):
    out_dir = render_out_dir(scene_dir, combo, iteration, variant)
    return all((out_dir / f"{frame_id}_{cam}.png").exists() for cam in cam_ids)


# --------------------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------------------

class TimingLog:
    """CSV log of per-job train/render wall time, to find the bottleneck across the 60k-job run."""

    FIELDS = ["timestamp", "event", "scene_id", "frame_id", "combo", "duration_s"]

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
        return [f"{event}: n={n} total={total:.1f}s avg={total / n:.2f}s" for event, (n, total) in self.totals.items()]

    def close(self):
        self.file.close()


class NullTimingLog:
    def log(self, event, duration_s, **fields):
        pass

    def summary_lines(self):
        return []

    def close(self):
        pass


# --------------------------------------------------------------------------------------
# Worker pool
# --------------------------------------------------------------------------------------

def worker_main(worker_id, gpu_id, job_queue, status_queue, checkpoints, optim_test_pose_iter, variant="", clean_up=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  # must happen before torch (or anything CUDA-touching) is imported
    import torch
    with suppress_output():
        while True:
            job = job_queue.get()
            if job is None:
                break
            scene_id, scene_dir, frame_id, combo, cam_ids = job
            tag = combo_tag(combo, variant)
            work_dir = Path(scene_dir) / "instantsplat_work" / frame_id
            model_path = work_dir / f"model_{tag}"
            target_only = [c for c in cam_ids if c not in combo]
            try:
                status_queue.put((worker_id, "status", scene_id, frame_id, tag, "training", 0.0))
                t0 = time.perf_counter()
                run_training(work_dir, model_path, combo, checkpoints, variant)
                status_queue.put((worker_id, "timing", scene_id, frame_id, tag, "train", time.perf_counter() - t0))

                for it in sorted(checkpoints):
                    status_queue.put((worker_id, "status", scene_id, frame_id, tag, f"render@{it}", 0.0))
                    t0 = time.perf_counter()
                    run_rendering(work_dir, model_path, combo, it, target_only, optim_test_pose_iter, variant)
                    out_dir = render_out_dir(scene_dir, combo, it, variant)
                    collect_renders(model_path, it, frame_id, combo, target_only, out_dir)
                    status_queue.put((worker_id, "timing", scene_id, frame_id, tag, f"render_{it}", time.perf_counter() - t0))

                if clean_up:
                    # init_geo_waymo.py's sparse_<tag>/{0,1} (points3D.ply, confidence, COLMAP
                    # cameras/images) is only needed as train.py's input; once training + every
                    # checkpoint render above succeeded, model_<tag> is self-sufficient.
                    shutil.rmtree(work_dir / f"sparse_{tag}", ignore_errors=True)

                status_queue.put((worker_id, "done", scene_id, frame_id, tag, "", 0.0))
            except Exception as e:
                status_queue.put((worker_id, "failed", scene_id, frame_id, tag, str(e), 0.0))
            finally:
                # model_path (checkpoints, point clouds, pose files) is always kept on disk so
                # shift_render_waymo.py can run against it later.
                gc.collect()
                torch.cuda.empty_cache()


def main():
    import torch
    from init_geo_waymo import discover_scene_ids, discover_frame_ids

    parser = argparse.ArgumentParser(description="Per-(frame, combo) InstantSplat train+render over processed Waymo scenes.")
    parser.add_argument("--data_root", type=str, required=True,
                         help="Path to a split dir containing scene subfolders, e.g. .../waymo/processed/training")
    parser.add_argument("--scene_ids", type=str, nargs="+", default=None,
                         help="Restrict to specific scene ids (e.g. 000 001); defaults to every scene under data_root")
    parser.add_argument("--cam_ids", type=parse_index_list, default="0,1,2",
                         help="Comma-separated camera indices forming the full set; must match what "
                              "init_geo_waymo.py was run with (same leave-one-out combos are trained)")
    parser.add_argument("--variant", type=str, default="",
                         help="init_geo variant suffix to train (ma|li|fu -> sparse_<combo><variant> / "
                              "model_<combo><variant>). Empty (default) = plain sparse_<combo> (fleet layout).")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=DEFAULT_CHECKPOINTS,
                         help="Training iterations to checkpoint + render at")
    parser.add_argument("--optim_test_pose_iter", type=int, default=100, # default 500
                         help="Test-time pose-optimization steps for held-out camera(s) before rendering them")
    parser.add_argument("--frame_ids", type=str, nargs="+", default=None,
                         help="Explicit list of frame ids (e.g. 000 005 010); defaults to every frame in each scene")
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true",
                         help="Reprocess (frame, combo) jobs even if their final-checkpoint renders already exist")
    parser.add_argument("--clean_up", action="store_true",
                         help="Delete each job's init_geo_waymo.py output (sparse_<tag>/{0,1}: point "
                              "clouds + COLMAP cameras) once its training + all checkpoint renders "
                              "succeed, to free scratch space. model_<tag> is kept.")
    parser.add_argument("--num_workers", type=int, default=None,
                         help="Total concurrent train+render workers; defaults to workers_per_gpu * len(gpus)")
    parser.add_argument("--workers_per_gpu", type=int, default=2)
    parser.add_argument("--gpus", type=int, nargs="+", default=None,
                         help="GPU ids to run train+render workers on; defaults to all visible CUDA devices")
    parser.add_argument("--debug", action="store_true", help="Enable per-job timing CSV log + summary")
    parser.add_argument("--log_file", type=str, default=None,
                         help="CSV timing log path; only used with --debug; defaults to "
                              "<data_root>/train_and_render_waymo_timing.csv")
    args = parser.parse_args()

    console = Console()

    scene_ids = args.scene_ids if args.scene_ids is not None else discover_scene_ids(args.data_root)
    combos = leave_one_out_combos(args.cam_ids)

    jobs_plan = []  # (scene_id, scene_dir, frame_id, combo)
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
            for combo in combos:
                jobs_plan.append((scene_id, scene_dir, frame_id, combo))

    final_iter = max(args.checkpoints)
    ready_jobs = []
    skipped = 0
    for scene_id, scene_dir, frame_id, combo in jobs_plan:
        work_dir = Path(scene_dir) / "instantsplat_work" / frame_id / f"sparse_{combo_tag(combo, args.variant)}"
        if not work_dir.exists():
            console.log(f"[yellow]skip[/yellow] scene {scene_id} frame {frame_id} combo {combo_tag(combo, args.variant)}: "
                        f"{work_dir} missing (run init_geo_waymo.py first)")
            continue
        if not args.overwrite and checkpoint_output_exists(scene_dir, combo, final_iter, frame_id, args.cam_ids, args.variant):
            skipped += 1
            continue
        ready_jobs.append((scene_id, scene_dir, frame_id, combo, args.cam_ids))

    console.log(f"{len(jobs_plan)} planned jobs, {skipped} already done (skipped), {len(ready_jobs)} to run")

    if args.debug:
        log_path = args.log_file or os.path.join(args.data_root, "train_and_render_waymo_timing.csv")
        timing = TimingLog(log_path)
        console.log(f"[debug] Logging per-job timing to {log_path}")
    else:
        timing = NullTimingLog()

    if not ready_jobs:
        timing.close()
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
                  args.checkpoints, args.optim_test_pose_iter, args.variant, args.clean_up),
            daemon=True,
        )
        p.start()
        return p

    workers = [spawn_worker(i) for i in range(num_workers)]
    for job in ready_jobs:
        job_queue.put(job)

    # A worker can be killed outright (CUDA OOM / segfault) instead of raising a catchable
    # Python exception -- in that case it never posts "done"/"failed", so completed_count
    # would stall forever and the run would hang. job_lookup + in_flight let us notice a dead
    # worker, requeue whatever job it was on (up to MAX_JOB_RETRIES), and replace the worker so
    # the rest of the pool keeps making progress instead of silently losing capacity job by job.
    MAX_JOB_RETRIES = 2
    job_lookup = {(job[0], job[2], combo_tag(job[3], args.variant)): job for job in ready_jobs}
    in_flight = {i: None for i in range(num_workers)}
    retry_counts = {}

    # rich's TimeRemainingColumn estimates speed from completions inside the last
    # speed_estimate_period (default 30s). A whole job (train + all checkpoint renders) takes
    # minutes, and similar-duration jobs on similar-count workers tend to finish in near-lockstep
    # bursts -- so a 30s window usually contains either one burst (speed spikes) or nothing at all
    # (speed goes stale/None), giving a wildly unstable ETA. Advancing main_task per train/render
    # *event* instead of per finished job makes updates ~(1 + len(checkpoints))x more frequent
    # and roughly evenly spaced across workers, which is what rich's windowed-average estimator
    # actually needs to converge to a stable rate.
    STEPS_PER_JOB = 1 + len(args.checkpoints)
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
        main_task = progress.add_task("train+render", total=len(ready_jobs) * STEPS_PER_JOB)
        worker_tasks = [progress.add_task(worker_label(i, "idle"), total=1, completed=0) for i in range(num_workers)]

        completed_count = 0
        while completed_count < len(ready_jobs):
            for worker_id, p in enumerate(workers):
                key = in_flight.get(worker_id)
                if key is not None and not p.is_alive():
                    retry_counts[key] = retry_counts.get(key, 0) + 1
                    in_flight[worker_id] = None
                    workers[worker_id] = spawn_worker(worker_id)
                    if retry_counts[key] <= MAX_JOB_RETRIES:
                        console.log(f"[red]worker crashed[/red] worker {worker_id} (GPU {gpu_ids[worker_id % len(gpu_ids)]}) "
                                    f"on scene {key[0]} frame {key[1]} combo {key[2]} -- requeuing "
                                    f"(attempt {retry_counts[key] + 1}/{MAX_JOB_RETRIES + 1})")
                        job_queue.put(job_lookup[key])
                    else:
                        console.log(f"[red]giving up[/red] scene {key[0]} frame {key[1]} combo {key[2]} "
                                    f"crashed its worker {MAX_JOB_RETRIES + 1} times")
                        completed_count += 1
                        missed_steps = STEPS_PER_JOB - job_step_count.pop(key, 0)
                        progress.advance(main_task, max(0, missed_steps))
                    progress.update(worker_tasks[worker_id], description=worker_label(worker_id, "restarted"))

            try:
                worker_id, kind, scene_id, frame_id, tag, detail, duration_s = status_queue.get(timeout=0.2)
            except queue_module.Empty:
                continue
            if kind == "status":
                in_flight[worker_id] = (scene_id, frame_id, tag)
                progress.update(worker_tasks[worker_id], description=worker_label(worker_id, f"scene {scene_id} frame {frame_id} combo {tag} - {detail}"))
            elif kind == "timing":
                timing.log(detail, duration_s, scene_id=scene_id, frame_id=frame_id, combo=tag)
                job_step_count[(scene_id, frame_id, tag)] = job_step_count.get((scene_id, frame_id, tag), 0) + 1
                progress.advance(main_task, 1)
            elif kind in ("done", "failed"):
                in_flight[worker_id] = None
                progress.update(worker_tasks[worker_id], description=worker_label(worker_id, "idle"))
                completed_count += 1
                if kind == "failed":
                    missed_steps = STEPS_PER_JOB - job_step_count.pop((scene_id, frame_id, tag), 0)
                    progress.advance(main_task, max(0, missed_steps))
                    console.log(f"[red]FAILED[/red] scene {scene_id} frame {frame_id} combo {tag}: {detail}")
                else:
                    job_step_count.pop((scene_id, frame_id, tag), None)

        for _ in workers:
            job_queue.put(None)
        for p in workers:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()

    timing.close()
    if args.debug:
        console.log(f"Timing summary ({log_path}):")
        for line in timing.summary_lines():
            console.log(f"  {line}")


if __name__ == "__main__":
    main()
