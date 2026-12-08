# InstantSplat Waymo Shift-Render — Data & Dataset Specification

Reference for downstream evaluation (FID, no-reference quality, **NTAIoU**). Describes (A) the
shift-render **output** produced by `shift_render_waymo.py`, and (B) the **Waymo processed dataset**
those renders come from. NTAIoU must be adapted to read layout (A).

Produced by: `shift_render_waymo.py` (+ `shift_align.py`). Validation of the shift poses:
`test_shift_math.py` (numeric: zero-shift == GT, metric offsets exact) and
`verify_shift_overlay.py` (visual: GT 3D boxes projected through the shifted pose land on the
rendered objects).

**Metric by construction.** `init_geo_waymo.py` builds every reconstruction directly in the Waymo
GLOBAL metric frame from exact GT poses (`w2c = inv(ego_pose @ cam2ego @ OPENCV2DATASET)`) and
training freezes them (`train_and_render_waymo.py` runs WITHOUT `--optim_pose`). So a camera shift
is pure GT arithmetic — no scale, rotation, depth, or MapAnything is estimated at render time, and
the old post-hoc alignment (`shift_align.compute_alignment` / `verify_shift_align.py`) is gone.

---

## A. Shift-render OUTPUT specification

### A.1 Directory layout

```
<output_root>/<split>/<scene_id>/instantsplat_iter<iter>_<combo>/<shift_name>/<frame_id>_<cam>.png
```

Example:
```
/scratch/avaghel3/datasets/waymo_output/validation/005/instantsplat_iter500_012/left_3m/000_0.png
```

`shift_name` is a **subdir** (see `shift_render_waymo.shift_out_dir`), not a filename suffix.

### A.2 Path field definitions

| Field          | Type / format                | Meaning |
|----------------|------------------------------|---------|
| `output_root`  | path (default `/scratch/avaghel3/datasets/waymo_output`) | Root of all shift renders. CLI `--output_root`. |
| `split`        | `training` \| `validation`   | `basename(--data_root)`. |
| `scene_id`     | 3-digit zero-padded (`000`, `005`, …) | Waymo scene. |
| `iter`         | int (`50`, `500`, …)         | Trained checkpoint iteration the render used (`--iterations`). One output dir per iteration. |
| `combo`        | digit string (`012`, `01`, `02`, `12`, …) | Camera indices used to TRAIN the Gaussian model (`model_<combo>`). Each digit is a camera index. |
| `shift_name`   | string (`base`, `left_1m`, `forward_3m`, …) | `name` of a fixed shift from the YAML shift config. |
| `frame_id`     | 3-digit zero-padded (`000` … `198`) | Temporal frame within the scene. |
| `cam`          | single digit (`0`,`1`,`2`)   | Camera index **within the combo** (see §B.2). One image per combo camera. |

**One image per (scene, frame, combo, iter, shift, camera).** A given `…/<shift_name>/` directory
holds `<frame_id>_<cam>.png` for every rendered `(frame_id, cam)` — cameras are exactly the members
of `<combo>` (combo `02` → files `…_0.png`, `…_2.png`; combo `012` → `_0/_1/_2`).

### A.3 Image properties

| Property     | Value |
|--------------|-------|
| Format       | PNG, 8-bit RGB (`uint8`, 3 channels) |
| Resolution   | Native camera resolution, **1920×1280** for cams 0/1/2 (W×H). Stored H×W×3. |
| Background   | Black `(0,0,0)` where no Gaussians project. |
| Content      | The combo camera rendered from its GT (frozen) pose **translated/rotated by the shift** (§A.5). |

### A.4 Fixed shift set (`shift_configs/default.yaml`, `fixed` list)

13 shifts by default; each becomes one `shift_name`. Only the `fixed` block is read; `random` is
ignored (`enabled: false`). The set is the **NTA-IoU (ReconDreamer)** lateral integers — left 1–5 m,
right 1–3 m, scored on **cam 0** — plus forward/backward ±1/±3 m for our own novel-view checks, plus
a zero `base` render (identical to the training view; the reference for the box overlay / sanity).

| `shift_name`  | Waymo-frame offset  |
|---------------|---------------------|
| `base`        | none (== GT view)   |
| `left_1m` … `left_5m`   | +1.0 … +5.0 m left  |
| `right_1m` … `right_3m` | −1.0 … −3.0 m left (= right) |
| `forward_1m`, `forward_3m`   | +1.0 / +3.0 m forward |
| `backward_1m`, `backward_3m` | −1.0 / −3.0 m forward |

Each config entry supports `forward_m`, `left_m`, `up_m` (translation, m) and `pitch_deg`,
`yaw_deg`, `roll_deg` (rotation, about the FLU axes) in the **Waymo vehicle FLU frame**. The
defaults are translation-only.

### A.5 Shift semantics

For each combo camera `c`, the render pose is `shift_align.build_shifted_w2c(scene_dir, frame_id,
cam, shift)`:

```
cam2ego' = GT cam2ego (FLU) with  R ← dR(roll,pitch,yaw) · R   and
                                  t += (forward_m, left_m, up_m)      # FLU, meters
w2c      = inv( ego_pose · cam2ego' · OPENCV2DATASET )
```

`+left_m` moves the camera toward vehicle-left, `+forward_m` toward vehicle-forward (NTA-IoU
convention). A **zero / `base` shift reproduces the exact GT training pose bit-for-bit**, so the
Gaussians (which live in the same GLOBAL metric frame) render from the trained viewpoint. **No
`pose_optimized.npy`, alignment, scale, depth, or MapAnything is consulted at render time** — the
trained model only supplies the Gaussians; the pose is recomputed from GT arithmetic.

Verified: `verify_shift_overlay.py` projects `label.pkl` `world_corner` (global metric boxes)
through the same `build_shifted_w2c` + centered GT `K`; at `base` the wireframes wrap the vehicles
exactly, and under `left_Nm` they slide right by the correct parallax.

---

## B. Waymo PROCESSED dataset specification

Root: `/scratch/avaghel3/datasets/waymo/processed/<split>/<scene_id>/`
(`<split>` = `training` | `validation`). The validation pilot scene `005` is
`segment-10359308928573410754_720_000_740_000_with_camera_labels`, 199 frames (`000`…`198`).

### B.1 Scene directory contents

| Subdir / file            | Contents |
|--------------------------|----------|
| `images/`                | `<frame>_<cam>.jpg` — native distorted RGB (cams 0/1/2: 1920×1280). |
| `images_4/`              | Quarter-resolution `images/`. |
| `images_undistorted_c/`  | `<frame>_<cam>.jpg` — undistorted with a **centered principal point** (`newCameraMatrix = [fx, fy, W/2, H/2]`). This is the reconstruction/training input and the model the renderer assumes. (Legacy `images_undistorted/`, off-center pp, is NOT used by the metric pipeline.) |
| `label.pkl`              | NTA-IoU GT per frame: `world_corner[f]` = (N,8,3) box corners in the **global metric** frame, `calibs[f]` = {`intrinsic`, `ego2world`, `cam2ego` (OpenCV-converted = `extrinsics @ OPENCV2DATASET`), `height`, `width`}, plus `corners` (2D), `names`, `hdmap`, `offsets`, `segment`, `scene_id`. Built by `NTAIou/script/prepare_labels.py` from the SAME segment as the scene data (verified: its `ego2world` matches `ego_pose/`). |
| `intrinsics/`            | `<cam>.txt` — 9 numbers: `fx fy cx cy k1 k2 p1 p2 k3` (pinhole + radial/tangential distortion). |
| `extrinsics/`            | `<cam>.txt` — 4×4 **cam→ego** (FLU local axes: x-forward, y-left, z-up). |
| `ego_pose/`              | `<frame>.txt` — 4×4 **ego→world** (meters, global Waymo coords). |
| `depth_flows_4/`         | `<frame>_<cam>.npy` — float32 `(320,480,4)` (quarter-res). **Channel 0 = metric depth (m)**; channels 1–3 unused (0). ~10% pixels valid (rest 0). Upsample nearest to native. |
| `sky_masks/`             | `<frame>_<cam>.png` — grayscale; `>0.5` = sky. Native resolution. |
| `ground_label_4/`        | Quarter-res ground labels. |
| `custom_masks/`, `dynamic_masks/`, `fine_dynamic_masks/` | Semantic / motion masks. |
| `lidar/`                 | `<frame>.bin` — float32 rows of 10 (origins 3, points 3, flows 3, flow_class 1); ego-frame metric points. Init "li"/"fu" variants. |
| `instantsplat_work/`     | Per-frame reconstruction working dir (§B.3). |

### B.2 Camera model

5 cameras (indices 0–4); **combos use the front 3 (0,1,2)**:

| idx | Waymo role   | ego translation (m), ~[x_fwd, y_left, z_up] | native W×H |
|-----|--------------|---------------------------------------------|------------|
| 0   | FRONT        | [1.54, −0.02, 2.12]                          | 1920×1280 |
| 1   | FRONT_LEFT   | [1.50, +0.10, 2.12]                          | 1920×1280 |
| 2   | FRONT_RIGHT  | [1.49, −0.10, 2.12]                          | 1920×1280 |
| 3   | SIDE_LEFT    | [1.43, +0.12, 2.12]                          | 1920×886  |
| 4   | SIDE_RIGHT   | [1.43, −0.12, 2.12]                          | 1920×886  |

**Key rig fact:** cams 0/1/2 are a roof-pod cluster — only **0.09–0.19 m apart** but rotated
44–89° relative to each other. This is why scale is anchored to GT/LiDAR metric geometry rather
than any camera-baseline estimate (the old estimator failed here; §C).

### B.3 `instantsplat_work/<frame_id>/` layout

```
images -> ../../images_undistorted_c          (symlink; COLMAP <source>/images/ convention)
sparse_<combo><variant>/0/                    init_geo_waymo.py output (metric geometry)
  cameras.bin/.txt        PINHOLE intrinsics at ORG resolution: params = fx fy cx cy (cx,cy = W/2,H/2)
  images.bin/.txt         GT world->cam (OpenCV) in the GLOBAL metric frame, keyed by name "<frame>_<cam>.jpg"
  points3D.ply            reconstructed 3D points in the GLOBAL metric frame (METERS)
  confidence.npy, confidence_dsp.npy, non_scaled_focals.npy
model_<combo><variant>/                       trained Gaussian model (only if --keep_intermediates)
  point_cloud/iteration_<iter>/point_cloud.ply
  pose/ours_<iter>/pose_optimized.npy         float32 (N_combo, 4, 4) world->cam == GT (poses frozen)
  pose/ours_<iter>/pose_org.npy
  cameras.json, cfg_args, input.ply, train/, train_time.txt
pts_num.txt
```

`<variant>` ∈ {`ma`, `li`, `fu`} for the scene-005 A/B pilot (MapAnything-GT / raw-LiDAR /
LiDAR+MapAnything-fill; see `init_geo_waymo.py`); the `--plain` fleet mode drops the suffix
(`sparse_<combo>/0`, `model_<combo>/`). The leave-one-out sub-combos are currently disabled —
only the full front-3 combo (`012`) is produced. `pose_optimized.npy` equals the GT pose because
training freezes poses; `shift_render_waymo.py` uses it only as a training-completion sentinel, not
as the render pose.

---

## C. Coordinate frames (metric by construction — no alignment)

- **Waymo world = reconstruction world.** Both are the single GLOBAL metric frame (meters):
  `ego_pose` (ego→world) composed with `extrinsics` (cam→ego, FLU) and `OPENCV2DATASET`. There is
  no separate "reconstruction world" and no scale/rotation to estimate — `sparse_*/0/images.bin`,
  `points3D.ply`, and `pose_optimized.npy` are all already in this frame.
- **Shift** = translate/rotate GT `cam2ego` in the vehicle FLU frame, then recompose (§A.5).
- **Historical note.** The former `shift_align.compute_alignment` estimated a per-camera rotation
  `R_c` + a reproject-depth scale `a` to map shifts through MapAnything's arbitrary per-scene frame.
  On this rig that drifted by metres (the "forward" axis actually moved vehicle-left) because the 3
  cameras are ~0.1 m apart (§B.2). The GT-pose rework removed it entirely; `verify_shift_align.py`
  is deleted.

## D. Operational notes

- Shift-rendering **requires retained `model_<combo>`** (point_cloud + pose). `train_and_render_waymo.py`
  **deletes** these unless run with `--keep_intermediates`.
- Env: `/data/yyang305/avaghel3/driving_recon/envs/instantsplat/bin/python`, with
  `LD_LIBRARY_PATH=<env>/lib:$LD_LIBRARY_PATH` (else `simple_knn` fails on `GLIBCXX_3.4.29`).
  `shift_align.py` / `verify_shift_overlay.py` are torch-free (numpy/cv2 only) and run in any env.
